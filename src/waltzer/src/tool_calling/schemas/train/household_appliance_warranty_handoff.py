from datetime import date, timedelta
from hashlib import blake2s
from random import Random
from re import fullmatch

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


_MODELS = {"kettle": 365, "washer": 730, "freezer": 730, "dehumidifier": 365}
_CAUSES = ("motor fault", "spill damage", "seal wear", "unknown")


def _purchase(unit):
    rng = Random(unit)
    return rng.choice(tuple(_MODELS)), date(2023, 1, 1) + timedelta(
        days=rng.randrange(620)
    )


def cases(rng, count):
    for _ in range(count):
        unit = f"WA-{rng.randrange(10000, 100000)}"
        model, sold = _purchase(unit)
        age = _MODELS[model] + rng.choice((-31, -9, -1, 0, 1, 12, 53))
        yield {
            "unit": unit,
            "failed": (sold + timedelta(days=age)).isoformat(),
            "cause": rng.choice(_CAUSES),
        }


def receipt(unit):
    model, sold = _purchase(unit)
    return {"model": model, "sold": sold.isoformat()}


def registration(unit):
    _, sold = _purchase(unit)
    delay = Random(f"registration:{unit}").choice((0, 0, 1, 7, 23, 60))
    return {"listed": (sold + timedelta(days=delay)).isoformat()}


def eligibility(model, sold, failed, cause):
    days = _MODELS[model]
    expires = date.fromisoformat(sold) + timedelta(days=days)
    if date.fromisoformat(failed) >= expires:
        finding = "outside the term"
    elif cause in {"spill damage", "seal wear"}:
        finding = f"excluded: {cause}"
    elif cause == "unknown":
        finding = "needs diagnosis before coverage can be determined"
    else:
        finding = "within term; reported fault is eligible"
    return {
        "ends": expires.isoformat(),
        "finding": finding,
        "rule": f"{days} days from receipt; excludes spills and wear",
    }


def _draft_record(unit, failed, cause):
    if (
        not fullmatch(r"WA-[1-9][0-9]{4}", unit)
        or date.fromisoformat(failed).isoformat() != failed
    ):
        raise ValueError("Invalid appliance or failure date")
    cause_index = _CAUSES.index(cause)
    proof = receipt(unit)
    sold = proof["sold"]
    listed = registration(unit)["listed"]
    finding = eligibility(proof["model"], sold, failed, cause)["finding"]
    dates = f"Receipt {sold}; registration {listed}"
    if sold != listed:
        dates += " (use receipt for coverage)"
    note = f"{unit}: {dates}. Failure on {failed}; reported cause: {cause}. Assessment: {finding}."
    # Encode the case inputs and bind the reference to the exact note text.
    digest = blake2s(note.encode(), digest_size=6).hexdigest()
    draft_id = f"WD-{unit[3:]}-{failed}-{cause_index}-{digest}"
    return {"draft_id": draft_id, "note": note}, (sold, listed)


def draft(unit, sold, listed, failed, cause):
    try:
        record, evidence = _draft_record(unit, failed, cause)
    except ValueError:
        return {"error": "Invalid appliance or failure facts; no draft created."}
    if evidence != (sold, listed):
        return {
            "error": "Purchase dates do not match the source records; no draft created."
        }
    return record


def reviewed_cases(rng, count):
    for case in cases(rng, count):
        record, _ = _draft_record(**case)
        yield {"draft_id": record["draft_id"]}


def submit(draft_id):
    parts = fullmatch(
        r"WD-([1-9][0-9]{4})-([0-9]{4}-[0-9]{2}-[0-9]{2})-([0-9])-[0-9a-f]{12}",
        draft_id,
    )
    if parts and (cause_index := int(parts[3])) < len(_CAUSES):
        try:
            record, _ = _draft_record(f"WA-{parts[1]}", parts[2], _CAUSES[cause_index])
        except ValueError:
            pass
        else:
            if record["draft_id"] == draft_id:
                return {
                    "outcome": f"{draft_id} filed as reviewed in the sample claim log; filing does not approve coverage.",
                    "filed_note": record["note"],
                }
    return {
        "outcome": "No reviewed warranty draft matches that reference; nothing was filed."
    }


_READ_RECEIPT = Call("receipt", save_as="proof", unit="{unit}")
_READ_REG = Call("registration", save_as="registry", unit="{unit}")
_REVIEW = (
    _READ_RECEIPT,
    _READ_REG,
    Call(
        "eligibility",
        save_as="review",
        model="{proof.model}",
        sold="{proof.sold}",
        failed="{failed}",
        cause="{cause}",
    ),
)

SCHEMA = Schema(
    id="household_appliance_warranty_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "receipt",
            ("read_appliance_receipt", "lookup_sales_proof"),
            (
                "Read model and sale date from the merchant receipt.",
                "Find the appliance's proof of purchase.",
            ),
            (Parameter(("unit", "appliance_id")),),
        ),
        Tool(
            "registration",
            ("read_warranty_registration", "lookup_registered_date"),
            (
                "Read the purchase date entered on registration.",
                "Look up the owner's registered sale date.",
            ),
            (Parameter(("unit", "asset_id")),),
        ),
        Tool(
            "eligibility",
            ("assess_warranty", "check_warranty_terms"),
            (
                "Apply model terms to receipt date, failure date and cause.",
                "Evaluate coverage from documented sale and failure facts.",
            ),
            (
                Parameter(("model", "appliance_type")),
                Parameter(("sold", "receipt_date")),
                Parameter(("failed", "failure_date")),
                Parameter(("cause", "fault_cause")),
            ),
        ),
        Tool(
            "draft",
            ("draft_warranty_handoff", "prepare_unsent_claim"),
            (
                "Assess coverage and draft an unsent note from both purchase records and the failure facts.",
                "Use warranty terms and incident details to write an unsent draft and return its reference.",
            ),
            (
                Parameter(("unit", "appliance_id")),
                Parameter(("sold", "receipt_date")),
                Parameter(("listed", "registered_date")),
                Parameter(("failed", "failure_date")),
                Parameter(("cause", "fault_cause")),
            ),
        ),
        Tool(
            "submit",
            ("file_reviewed_claim", "submit_warranty_draft"),
            (
                "Log a reviewed draft as filed; requires explicit consent.",
                "Submit the specified approved claim draft in the sample log.",
            ),
            (Parameter(("draft_id", "claim_draft")),),
        ),
    ),
    tasks=(
        Task(
            "merchant_record",
            (
                (
                    User(
                        (
                            "What purchase date is on the receipt for {unit}?",
                            "I need the merchant date for {unit}, not what I typed into registration.",
                            "Pull proof of purchase for appliance {unit}; no coverage assessment.",
                        )
                    ),
                    _READ_RECEIPT,
                    Assistant(
                        (
                            "The {proof.model} receipt gives {proof.sold} as the sale date.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "registration_record",
            (
                (
                    User(
                        (
                            "Which purchase date did I enter when registering {unit}?",
                            "Look up the sale date listed on {unit}'s warranty registration, not the receipt.",
                            "I need the date stored in the registration record for appliance {unit}.",
                        )
                    ),
                    _READ_REG,
                    Assistant(("The registration lists {registry.listed}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "coverage_review",
            (
                (
                    User(
                        (
                            "{unit} failed on {failed}: {cause}. Compare receipt and registration dates and check coverage.",
                            "Can you review the warranty on {unit}? Failure: {failed}, {cause}. Check both date records.",
                            "For {unit}, reconcile the two purchase dates and assess the {cause} reported on {failed}.",
                        )
                    ),
                    *_REVIEW,
                    Assistant(
                        (
                            "Receipt: {proof.sold}; registration: {registry.listed}. The receipt controls. "
                            "Coverage ends before {review.ends}: {review.finding}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "handoff",
            (
                (
                    User(
                        (
                            "Draft but don't file a handoff for {unit}: {cause} on {failed}. Include both dates and coverage.",
                            "{unit} had {cause} on {failed}. Check the two purchase records and terms; write an unsent claim note.",
                            "Write me a warranty draft for {unit}, no submission. Include the date records and assessment of {cause} on {failed}.",
                        )
                    ),
                    _READ_RECEIPT,
                    _READ_REG,
                    Call(
                        "draft",
                        unit="{unit}",
                        sold="{proof.sold}",
                        listed="{registry.listed}",
                        failed="{failed}",
                        cause="{cause}",
                    ),
                    Assistant(("Unsent draft {result.draft_id}: {result.note}",)),
                ),
            ),
            cases,
        ),
        Task(
            "initial_intake",
            (
                (
                    User(
                        (
                            "Can you help with {unit}'s warranty? Start by finding my receipt; I haven't decided about filing.",
                            "I may need a claim on {unit}. What does the proof of purchase say? I'll decide later.",
                            "Get the purchase record for {unit} so I can decide what to do about the warranty.",
                        )
                    ),
                    _READ_RECEIPT,
                    Assistant(
                        (
                            "I found the {proof.model} receipt dated {proof.sold}. Nothing was filed. "
                            "What's the failure date and what went wrong?",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "reviewed_handoff",
            (
                (
                    User(
                        (
                            "I've reviewed warranty draft {draft_id}. Please submit it as written.",
                            "I approve filing claim draft {draft_id} now; use the reviewed text unchanged.",
                            "Go ahead and file the reviewed appliance claim {draft_id}.",
                        )
                    ),
                    Call("submit", draft_id="{draft_id}"),
                    Assistant(("{result.outcome}",)),
                ),
            ),
            reviewed_cases,
        ),
    ),
)

SIMULATIONS = {
    "receipt": (direct_case, receipt),
    "registration": (direct_case, registration),
    "eligibility": (direct_case, eligibility),
    "draft": (direct_case, draft),
    "submit": (direct_case, submit),
}
