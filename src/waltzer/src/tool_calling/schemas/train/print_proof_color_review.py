"""Review measured color proofs separately from production PDF checks."""

from functools import partial
from hashlib import sha256

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


PROFILES = ("PSO Coated v3", "GRACoL 2013", "FOGRA52")


def _sheet(job):
    serial, color, bleed, profile, stock, trim, run = sha256(job.encode()).digest()[:7]
    target = PROFILES[profile % len(PROFILES)]
    return {
        "proof": f"CP-{serial:02X}{run:02X}-{job[3:]}",
        "delta_e00": round(0.7 + color % 48 / 10, 1),
        "limit": (2.0, 2.5, 3.0)[stock % 3],
        "bleed_mm": (0, 1, 3, 4, 5)[bleed % 5],
        "min_bleed_mm": (3, 4)[trim % 2],
        "icc": target if (profile // 3) % 4 else PROFILES[(profile + 1) % 3],
        "required_icc": target,
    }


def _pdf(job):
    sheet = _sheet(job)
    return {
        key: sheet[key] for key in ("bleed_mm", "min_bleed_mm", "icc", "required_icc")
    }


def _approve(proof):
    return {"proof": proof, "status": "approved for color only"}


def _repeat(proof, profile):
    return {"request": f"RP-{proof[3:]}", "profile": profile, "status": "queued"}


def _correct(proof, item):
    return {"ticket": f"PC-{proof[3:]}", "item": item, "status": "correction logged"}


def _route(sheet):
    if sheet["bleed_mm"] < sheet["min_bleed_mm"]:
        return 1
    if sheet["icc"] != sheet["required_icc"]:
        return 2
    return 3 if sheet["delta_e00"] > sheet["limit"] else 0


def _cases(rng, count, *, route=None):
    for _ in range(count):
        while True:
            job = f"PJ-{rng.randrange(100000, 999999)}"
            sheet = _sheet(job)
            if route is None or _route(sheet) == route:
                yield {"job": job, "proof": sheet["proof"]}
                break


JOB = Parameter(("job", "job_ref"))
PROOF = Parameter(("proof", "proof_ref"))
PROFILE = Parameter(("profile", "target_icc"))
ITEM = Parameter(("item", "correction"))

REVIEW = User(
    (
        "Triage the proof for {job}: log a PDF correction for short bleed, then wrong ICC. If both pass, approve within the color limit or order a repeat in the required profile.",
        "Review {job}. Log the first PDF failure (bleed before ICC). If the PDF passes, approve within the color limit or repeat in the required ICC.",
        "For {job}, log short bleed or, if bleed passes, wrong ICC. With a clean PDF, approve at or below the color limit; otherwise order a repeat in the required profile.",
    )
)
READ = Call("proof_sheet", job="{job}", save_as="sheet")

SCHEMA = Schema(
    id="print_proof_color_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "proof_sheet",
            ("read_proof_sheet", "get_color_measurements"),
            (
                "Read proof reference, measured delta E00, color limit, and PDF checks.",
                "Fetch the current proof packet with ICC, bleed and color tolerances.",
            ),
            (JOB,),
        ),
        Tool(
            "pdf_check",
            ("inspect_production_pdf", "read_pdf_checks"),
            (
                "Read only the PDF bleed and ICC checks for a print job.",
                "Look up actual and required bleed and output profile, without color measurements.",
            ),
            (JOB,),
        ),
        Tool(
            "approve",
            ("approve_color_proof", "record_color_signoff"),
            (
                "Record color approval for a specific proof; does not release the print run.",
                "Sign off the named proof for color only.",
            ),
            (PROOF,),
        ),
        Tool(
            "repeat",
            ("request_repeat_proof", "queue_color_reproof"),
            (
                "Order another proof from this proof reference in the requested ICC profile.",
                "Queue a repeat color proof in a named output profile.",
            ),
            (PROOF, PROFILE),
        ),
        Tool(
            "correct",
            ("log_pdf_correction", "open_prepress_correction"),
            (
                "Log a correction against a proof; item is bleed or ICC profile. Does not edit the PDF.",
                "Open a production PDF issue for bleed or ICC profile; leave the artwork untouched.",
            ),
            (PROOF, ITEM),
        ),
    ),
    tasks=(
        Task(
            "review_01",
            (
                (
                    REVIEW,
                    READ,
                    Call("approve", proof="{sheet.proof}"),
                    Assistant(
                        (
                            "{result.proof} is approved for color: ΔE00 {sheet.delta_e00} is within {sheet.limit}, and the PDF passed bleed and ICC. The run hasn't been released.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=0),
        ),
        Task(
            "review_02",
            (
                (
                    REVIEW,
                    READ,
                    Call("correct", proof="{sheet.proof}", item="bleed"),
                    Assistant(
                        (
                            "Logged {result.ticket} for bleed: {sheet.bleed_mm} mm on the PDF, {sheet.min_bleed_mm} mm required. No proof approval or repeat yet.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=1),
        ),
        Task(
            "review_03",
            (
                (
                    REVIEW,
                    READ,
                    Call("correct", proof="{sheet.proof}", item="ICC profile"),
                    Assistant(
                        (
                            "Logged {result.ticket}: the PDF uses {sheet.icc}, not {sheet.required_icc}. I left the proof pending.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=2),
        ),
        Task(
            "review_04",
            (
                (
                    REVIEW,
                    READ,
                    Call(
                        "repeat", proof="{sheet.proof}", profile="{sheet.required_icc}"
                    ),
                    Assistant(
                        (
                            "Queued {result.request} in {result.profile}. Bleed and ICC passed, but ΔE00 {sheet.delta_e00} exceeds {sheet.limit}.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=3),
        ),
        Task(
            "pdf_handoff",
            (
                (
                    User(
                        (
                            "I'm handing {job} to prepress. Just pull the PDF's bleed and ICC requirements and actuals; don't review or sign off the proof.",
                            "For {job}, only check the production PDF's actual vs required bleed and ICC. Leave proof {proof} alone.",
                            "No action on the color proof for {job}. What bleed and ICC does the production PDF have, and what did the shop ask for?",
                        )
                    ),
                    Call("pdf_check", job="{job}"),
                    Assistant(
                        (
                            "Bleed: {result.bleed_mm} mm actual, minimum {result.min_bleed_mm} mm. ICC: {result.icc} actual, {result.required_icc} required. No proof action taken.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "signoff_question",
            (
                (
                    User(
                        (
                            "Is {proof} still the current proof for {job}? Show me its color reading and limit before I decide whether to sign.",
                            "Check whether {proof} is the current proof for {job} and show its measured color against the limit. No approval yet.",
                            "Before I authorize approval for {job}, confirm the current proof is {proof} and pull the color reading and limit.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "The current proof is {sheet.proof}, ΔE00 {sheet.delta_e00} against a limit of {sheet.limit}. I haven't signed it off.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "authorized_signoff",
            (
                (
                    User(
                        (
                            "The client cleared {proof} for {job}. Record color approval for that proof only; don't release the run.",
                            "Please sign off {proof} on {job} for color. I've already reviewed the readings; this isn't a production release.",
                            "On {job}, record our color approval for {proof}. Keep the print run on hold.",
                        )
                    ),
                    Call("approve", proof="{proof}"),
                    Assistant(
                        (
                            "{result.proof} is {result.status}. I didn't release the print run.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=0),
        ),
    ),
)

SIMULATIONS = {
    "proof_sheet": (direct_case, _sheet),
    "pdf_check": (direct_case, _pdf),
    "approve": (direct_case, _approve),
    "repeat": (direct_case, _repeat),
    "correct": (direct_case, _correct),
}
