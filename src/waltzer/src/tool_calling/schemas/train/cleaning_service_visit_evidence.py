"""Reconcile crew and inspection evidence before staging a cleaning review."""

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


def _records():
    rng = Random(1584)
    visits = rng.sample(range(10000, 99000), 120)
    inspections = rng.sample(range(10000, 99000), len(visits))
    photos = rng.sample(range(10000, 99000), len(visits))
    for visit, inspection, photo in zip(visits, inspections, photos, strict=True):
        item = rng.choice(
            ("oven racks", "shower tiles", "entry floor", "kitchen sink", "baseboards")
        )
        crew = rng.choice(("done", "done", "skipped"))
        observed = rng.choice(("done", "done", "skipped"))
        has_photo = rng.randrange(3) != 0
        window = rng.choice(("8–10 am", "10 am–noon", "1–3 pm", "3–5 pm"))
        yield (
            f"V{visit}",
            (
                item,
                crew,
                observed,
                f"I{inspection}",
                f"P{photo}" if has_photo else None,
                window,
            ),
        )


_RECORDS = dict(_records())
_INSPECTIONS = {row[3]: visit for visit, row in _RECORDS.items()}


def _scope(visit):
    item, _, _, _, _, window = _RECORDS[visit]
    return {"item": item, "window": window}


def _crew(visit):
    return {"mark": _RECORDS[visit][1]}


def _inspection(visit):
    _, _, observed, ref, _, _ = _RECORDS[visit]
    return {"mark": observed, "ref": ref}


def _photo(visit):
    ref = _RECORDS[visit][4]
    return {"ref": ref or "none", "availability": "on file" if ref else "missing"}


def _stage(inspection_ref, photo_ref):
    visit = _INSPECTIONS[inspection_ref]
    _, crew, observed, _, photo, _ = _RECORDS[visit]
    if crew != "done" or observed != "done" or photo is None or photo_ref != photo:
        return {"status": "not staged"}
    return {"status": "staged", "packet": f"review-{inspection_ref}"}


def _branch(row):
    _, crew, observed, _, photo, _ = row
    if crew != observed:
        return "contradiction"
    if crew != "done":
        return "skipped"
    return "supported" if photo else "missing_photo"


def _cases(rng, count, *, branch=None):
    visits = [
        visit
        for visit, row in _RECORDS.items()
        if branch is None or _branch(row) == branch
    ]
    for _ in range(count):
        visit = rng.choice(visits)
        yield {"visit": visit, "item": _RECORDS[visit][0]}


VISIT = Parameter(("visit", "visit_ref"))
CREW = Call("crew", visit="{visit}", save_as="crew")
INSPECT = Call("inspection", visit="{visit}", save_as="check")
PHOTO = Call("photo", visit="{visit}", save_as="photo")
REVIEW = User(
    (
        "Check the cleaning evidence for {item} on {visit}. Stage a review packet only if both checklists show it was done and a photo is on file.",
        "For {visit}, reconcile the crew and inspector marks on {item} and check the photo. Draft a packet only with two done marks and a photo.",
        "Please prepare a local completion review for {item} on {visit} only if both checklists confirm it and there's a photo; otherwise tell me what's off.",
    )
)


def _review_trace(branch):
    evidence = (REVIEW, CREW, INSPECT, PHOTO)
    if branch == "supported":
        return (
            *evidence,
            Call("stage", inspection_ref="{check.ref}", photo_ref="{photo.ref}"),
            Assistant(
                (
                    "Both checklists show done and photo {photo.ref} is on file. I staged {result.packet} for review only.",
                )
            ),
        )
    explanation = {
        "contradiction": "The crew marked {crew.mark}, but inspection marked {check.mark}. The photo is {photo.availability}. I didn't stage a packet; the checklist conflict needs review.",
        "skipped": "Both checklists say skipped; the photo is {photo.availability}. I didn't stage a completion packet.",
        "missing_photo": "Both checklists say done. No photo is on file, which isn't itself a conflicting checklist mark. I didn't stage a packet.",
    }
    return (*evidence, Assistant((explanation[branch],)))


SIMULATIONS = {
    "scope": (direct_case, _scope),
    "crew": (direct_case, _crew),
    "inspection": (direct_case, _inspection),
    "photo": (direct_case, _photo),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="cleaning_service_visit_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "scope",
            ("read_visit_scope", "visit_booking"),
            (
                "Read the booked item and arrival window.",
                "Get what the visit was booked to cover and when.",
            ),
            (VISIT,),
        ),
        Tool(
            "crew",
            ("read_crew_checklist", "service_tick_sheet"),
            (
                "Read the crew's done or skipped mark.",
                "Get the cleaner's checklist mark.",
            ),
            (VISIT,),
        ),
        Tool(
            "inspection",
            ("read_inspection", "supervisor_checklist"),
            (
                "Read the independent inspection mark and ref.",
                "Get the inspector's checklist mark and reference.",
            ),
            (VISIT,),
        ),
        Tool(
            "photo",
            ("find_visit_photo", "photo_register"),
            (
                "Check for a filed item photo.",
                "Read whether a visit photo exists and its ref.",
            ),
            (VISIT,),
        ),
        Tool(
            "stage",
            ("stage_evidence_packet", "draft_visit_review"),
            (
                "Stage a local completion packet, not a refund.",
                "Draft a review packet from inspection and photo refs.",
            ),
            (
                Parameter(("inspection_ref", "checklist_ref")),
                Parameter(("photo_ref", "image_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review_trace(branch),), partial(_cases, branch=branch))
            for branch in ("supported", "contradiction", "skipped", "missing_photo")
        ),
        Task(
            "booked_scope",
            (
                (
                    User(
                        (
                            "What was {visit} booked to cover and when was its arrival window?",
                            "Read the scope and arrival window for {visit}, not whether it was done.",
                            "Can you pull the booked cleaning item and time slot on visit {visit}?",
                        )
                    ),
                    Call("scope", visit="{visit}"),
                    Assistant(("{result.item} was booked for {result.window}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "crew_account",
            (
                (
                    User(
                        (
                            "What did the cleaning crew mark for {item} on {visit}?",
                            "Read the cleaner's checklist entry for {item}, visit {visit}.",
                            "Did the crew tick {item} as done or skipped on {visit}?",
                        )
                    ),
                    CREW,
                    Assistant(("The crew marked {item} {crew.mark}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspector_account",
            (
                (
                    User(
                        (
                            "What did the inspector mark for {item} on {visit}?",
                            "Read the supervisor's inspection entry for {item} on {visit}, not the crew sheet.",
                            "For {visit}, tell me what the independent checklist says about {item}.",
                        )
                    ),
                    INSPECT,
                    Assistant(("Inspection {check.ref} marked {item} {check.mark}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "photo_availability",
            (
                (
                    User(
                        (
                            "Is the photo for {item} on file for {visit}?",
                            "Check for a filed picture of {item} from {visit}; don't infer completion.",
                            "I just need the photo record for {item}, visit {visit}.",
                        )
                    ),
                    PHOTO,
                    Assistant(
                        ("Photo: {photo.availability}. Reference: {photo.ref}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
