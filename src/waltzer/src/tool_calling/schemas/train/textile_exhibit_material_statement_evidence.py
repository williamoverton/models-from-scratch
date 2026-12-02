"""Preserve qualifiers when staging textile material statements."""

from functools import partial
from random import Random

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


_FIBRES = ("wool", "hemp", "silk", "linen", "cotton", "ramie")
_LEVELS = ("inconclusive", "probable", "confirmed")


def _supports(object_ref, fibre, level, observation):
    seen_object, seen_fibre, seen_level = observation
    return (
        object_ref == seen_object
        and fibre == seen_fibre
        and _LEVELS.index(seen_level) >= _LEVELS.index(level)
    )


def _describe(observation):
    obj, fibre, level = observation
    return f"{obj}: {fibre} ({level})"


def _wording(fibre, level):
    return f"Possibly {fibre}" if level == "probable" else fibre.capitalize()


def _fixtures():
    rng = Random(92411)
    refs = iter(rng.sample(range(0x10000, 0x100000), 220 * 2 * 4 * 2 * 6))
    current, proposals, screens, lab, receipts, cases = {}, {}, {}, {}, {}, []
    for claim_level in _LEVELS[1:]:
        for issue in (None, "strength", "fibre", "object"):
            for verified in (True, False):
                for _ in range(220):
                    obj, neighbour, proposal, sample, spare, receipt = (
                        f"{next(refs):05X}" for _ in range(6)
                    )
                    fibre, different = rng.sample(_FIBRES, 2)
                    baseline = rng.choice(_FIBRES)
                    current[obj] = rng.choice(
                        (
                            "Fibre not identified",
                            f"Possibly {baseline}",
                            baseline.capitalize(),
                        )
                    )
                    proposals[proposal] = fibre, claim_level
                    strong_enough = rng.choice(_LEVELS[_LEVELS.index(claim_level) :])
                    weaker = rng.choice(_LEVELS[: _LEVELS.index(claim_level)])
                    screens[obj, proposal] = (
                        (
                            neighbour if issue == "object" else obj,
                            different if issue == "fibre" else fibre,
                            weaker if issue == "strength" else strong_enough,
                        ),
                        sample,
                    )
                    lab_issue = (
                        rng.choice(("strength", "fibre", "object"))
                        if not verified
                        else None
                    )
                    lab[sample] = (
                        spare if lab_issue == "object" else obj,
                        different if lab_issue == "fibre" else fibre,
                        rng.choice(_LEVELS[: _LEVELS.index(claim_level)])
                        if lab_issue == "strength"
                        else rng.choice(_LEVELS[_LEVELS.index(claim_level) :]),
                    )
                    receipts[obj, proposal] = receipt
                    cases.append(
                        (
                            dict(object_ref=obj, proposal=proposal),
                            issue is None,
                            verified,
                        )
                    )
    return current, proposals, screens, lab, receipts, cases


_CURRENT, _PROPOSALS, _SCREENS, _LAB, _RECEIPTS, _CASES = _fixtures()


def _current(object_ref):
    return {"wording": _CURRENT[object_ref]}


def _proposal(proposal):
    return {"wording": _wording(*_PROPOSALS[proposal])}


def _preview(object_ref, proposal):
    fibre, level = _PROPOSALS[proposal]
    screen = _SCREENS.get((object_ref, proposal))
    if screen is None:
        return {
            "wording": _wording(fibre, level),
            "memo": "no screening memo indexed for this object and proposal",
            "supports": False,
        }
    observation, sample = screen
    eligible = _supports(object_ref, fibre, level, observation)
    return {
        "wording": _wording(fibre, level),
        "memo": _describe(observation),
        "supports": eligible,
        **({"sample": sample} if eligible else {}),
    }


def _signed_lab(sample):
    return {"finding": _describe(_LAB[sample])}


def _stage(object_ref, proposal, sample):
    fibre, level = _PROPOSALS[proposal]
    screen = _SCREENS.get((object_ref, proposal))
    if screen is None:
        return {
            "status": "refused",
            "reason": "no screening memo indexed for this object and proposal",
        }
    observation, linked = screen
    if sample != linked or not all(
        _supports(object_ref, fibre, level, item)
        for item in (observation, _LAB[sample])
    ):
        return {"status": "refused"}
    return {"receipt": _RECEIPTS[object_ref, proposal]}


def _cases(rng, count, *, eligible=None, verified=None):
    return rng.sample(
        [
            fields
            for fields, supports, lab_ok in _CASES
            if (eligible is None or supports == eligible)
            and (verified is None or lab_ok == verified)
        ],
        count,
    )


def _task(task_id, request, reply, *calls, **criteria):
    return Task(
        task_id, ((request, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_OBJECT = Parameter(("object_ref", "accession"))
_PROPOSAL = Parameter(("proposal", "statement_ref"))
_SAMPLE = Parameter(("sample", "lab_entry"))
_PREVIEW = Call(
    "preview", save_as="screen", object_ref="{object_ref}", proposal="{proposal}"
)
_LAB_READ = Call("lab", save_as="signed", sample="{screen.sample}")
_LOOK = User(
    (
        "Preview statement {proposal} for {object_ref} using the evidence memo only. No edits.",
        "Check whether the screening memo supports the proposed wording {proposal} on {object_ref}. Don't stage it.",
        "For {object_ref}, does the memo alone support {proposal} at the strength it's written? Preview only.",
    )
)
_APPLY = User(
    (
        "Stage the exact wording in {proposal} for {object_ref} only if the screening memo and signed lab entry both support it. Otherwise leave the draft alone.",
        "Use {proposal} on the draft for {object_ref} if both the memo and signed finding support that strength of wording for this object. Keep any qualifier.",
        "Check the memo and signed lab evidence for {object_ref}. Add {proposal} unchanged to the draft only if both back it; don't substitute a weaker or stronger claim.",
    )
)

SCHEMA = Schema(
    "textile_exhibit_material_statement_evidence",
    (
        Tool(
            "current",
            ("read_material_label", "get_printed_fibre"),
            (
                "Read the current public fibre wording.",
                "Retrieve the label's existing material line.",
            ),
            (_OBJECT,),
        ),
        Tool(
            "proposal",
            ("read_material_proposal", "get_candidate_wording"),
            (
                "Read the proposed line, including any qualifier.",
                "Open a statement ticket without assessing evidence.",
            ),
            (_PROPOSAL,),
        ),
        Tool(
            "preview",
            ("preview_material_support", "screen_fibre_claim"),
            (
                "Compare exact wording with the screening memo; returns a lab entry when supported.",
                "Assess a claim's scope and strength from the memo, without reading signed findings.",
            ),
            (_OBJECT, _PROPOSAL),
        ),
        Tool(
            "lab",
            ("read_signed_fibre_result", "inspect_lab_finding"),
            (
                "Read an independent signed sample finding by ref.",
                "Get the lab's object, fibre and certainty.",
            ),
            (_SAMPLE,),
        ),
        Tool(
            "stage",
            ("stage_material_statement", "draft_fibre_line"),
            (
                "Stage an authorized claim unchanged using both evidence records.",
                "Save proposed wording if the memo and linked lab finding support it.",
            ),
            (_OBJECT, _PROPOSAL, _SAMPLE),
        ),
    ),
    (
        _task(
            "current_wording",
            User(
                (
                    "What does the current material line for {object_ref} say?",
                    "Read the printed fibre wording for {object_ref}, qualifiers included.",
                    "I just need the existing material statement for {object_ref}, not a new one.",
                )
            ),
            "Current wording: {result.wording}.",
            Call("current", object_ref="{object_ref}"),
        ),
        _task(
            "proposal_wording",
            User(
                (
                    "Quote the candidate material wording from {proposal}.",
                    "Read statement ticket {proposal} exactly as written.",
                    "Does proposal {proposal} use a qualifier? Show me the actual text, without assessing it.",
                )
            ),
            "Proposed line: {result.wording}.",
            Call("proposal", proposal="{proposal}"),
        ),
        _task(
            "preview_support",
            _LOOK,
            "The memo ({screen.memo}) supports “{screen.wording}.” Nothing staged.",
            _PREVIEW,
            eligible=True,
        ),
        _task(
            "preview_insufficient",
            _LOOK,
            "The memo ({screen.memo}) does not support “{screen.wording}” for {object_ref}. Nothing staged.",
            _PREVIEW,
            eligible=False,
        ),
        _task(
            "stage_supported",
            _APPLY,
            "Staged “{screen.wording}” unchanged. Receipt: {result.receipt}.",
            _PREVIEW,
            _LAB_READ,
            Call(
                "stage",
                object_ref="{object_ref}",
                proposal="{proposal}",
                sample="{screen.sample}",
            ),
            eligible=True,
            verified=True,
        ),
        _task(
            "stage_memo_insufficient",
            _APPLY,
            "The memo ({screen.memo}) doesn't support “{screen.wording}” for {object_ref}. I left the draft unchanged.",
            _PREVIEW,
            eligible=False,
        ),
        _task(
            "stage_lab_insufficient",
            _APPLY,
            "The signed result ({signed.finding}) doesn't support “{screen.wording}” for {object_ref}. I left the draft unchanged.",
            _PREVIEW,
            _LAB_READ,
            eligible=True,
            verified=False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("current", _current),
        ("proposal", _proposal),
        ("preview", _preview),
        ("lab", _signed_lab),
        ("stage", _stage),
    )
}
