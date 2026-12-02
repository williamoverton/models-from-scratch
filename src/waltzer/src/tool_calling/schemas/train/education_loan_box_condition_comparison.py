"""Compare documented loan-box condition without inferring condition or fault."""

from functools import partial
from hashlib import blake2s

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


CHECKS = (
    ("lid edge", ("flat", "creased")),
    ("tray liner", ("flat", "wrinkled")),
    ("divider tab", ("upright", "bent")),
    ("label sleeve", ("clear", "clouded")),
)
MISSING = "not recorded"


def _draw(key):
    return blake2s(key.encode()).digest()


def _checklist(box, stage):
    section, rubric, value, *ref = _draw(f"checklist:{stage}:{box}")
    item, terms = CHECKS[section % len(CHECKS)]
    return {
        "ref": f"CL-{bytes(ref[:3]).hex()}",
        "item": item,
        "rubric": f"R{1 + rubric % 2}",
        "mark": MISSING if value % 5 == 0 else terms[(value // 5) % 2],
    }


def _departure(box):
    return _checklist(box, "departure")


def _return(box):
    return _checklist(box, "return")


def _photos(box):
    outgoing, returned = _draw(f"photo index:{box}")[:2]
    return {"departure_photos": outgoing % 4, "return_photos": returned % 4}


def _compare(box, outgoing, returned):
    before, after = _departure(box), _return(box)
    if (outgoing, returned) != (before["ref"], after["ref"]):
        return {
            "status": "incompatible",
            "finding": "The two checklist references do not belong to this pair.",
        }
    if before["item"] != after["item"] or before["rubric"] != after["rubric"]:
        return {
            "status": "incompatible",
            "finding": "The checklists do not use the same item and rubric, so they cannot establish a change.",
        }
    old, new = before["mark"], after["mark"]
    if MISSING in (old, new):
        missing = (
            "both stages" if old == new else "departure" if old == MISSING else "return"
        )
        return {
            "status": "missing",
            "finding": f"Observation missing at {missing}; the condition change is unknown.",
        }
    item = before["item"].capitalize()
    if old == new:
        return {
            "status": "same",
            "finding": f"{item}: both comparable observations say {old}.",
        }
    return {
        "status": "changed",
        "finding": f"{item}: {old} at departure, {new} on return.",
    }


def _save(box, outgoing, returned):
    if _compare(box, outgoing, returned)["status"] != "changed":
        return {"status": "no change record saved"}
    ref = _draw(f"review:{box}:{outgoing}:{returned}")[:3].hex()
    return {"reference": f"CR-{ref}"}


def _cases(rng, count, *, status=None):
    for _ in range(count):
        while True:
            box = f"BX-{rng.getrandbits(24):06x}"
            before, after = _departure(box), _return(box)
            if (
                status is None
                or _compare(box, before["ref"], after["ref"])["status"] == status
            ):
                yield {"box": box}
                break


BOX = Parameter(("box", "loan_box_ref"))
PAIR = (
    BOX,
    Parameter(("outgoing", "departure_checklist")),
    Parameter(("returned", "return_checklist")),
)
OUT = Call("departure", box="{box}", save_as="outgoing_record")
BACK = Call("return", box="{box}", save_as="return_record")
PAIR_ARGS = {
    "box": "{box}",
    "outgoing": "{outgoing_record.ref}",
    "returned": "{return_record.ref}",
}
COMPARE = Call("compare", save_as="review", **PAIR_ARGS)
SAVE_CHANGE = User(
    (
        "Compare the departure and return checklists for {box}. Save a neutral condition note only if comparable observations show a change. Don't attribute blame.",
        "For {box}, log a condition difference only if both checklists recorded the same check under the same rubric and the marks differ. If they don't establish a change, don't log one.",
        "File a factual change record for {box} if the departure and return evidence supports it like for like. Otherwise just report what the evidence can show. No blame.",
    )
)

SCHEMA = Schema(
    id="education_loan_box_condition_comparison",
    offer_all_tools=True,
    tools=(
        Tool(
            "departure",
            ("read_departure_checklist", "inspect_outgoing_check"),
            (
                "Read the outgoing observation, item, rubric and checklist reference.",
                "Look up the condition checklist made before the box left.",
            ),
            (BOX,),
        ),
        Tool(
            "return",
            ("read_return_checklist", "inspect_incoming_check"),
            (
                "Read the return observation, item, rubric and checklist reference.",
                "Look up the condition checklist made when the box came back.",
            ),
            (BOX,),
        ),
        Tool(
            "photos",
            ("read_loan_photo_index", "count_condition_photos"),
            (
                "Count indexed departure and return photos; does not assess their contents.",
                "Read which stages have photo files indexed, not what the photos show.",
            ),
            (BOX,),
        ),
        Tool(
            "compare",
            ("compare_condition_checks", "reconcile_loan_checklists"),
            (
                "Compare paired box checklists for like-for-like condition evidence without writing a record.",
                "Check for missing, incompatible, same or changed observations across the referenced pair.",
            ),
            PAIR,
        ),
        Tool(
            "save",
            ("save_neutral_change_note", "record_box_condition_change"),
            (
                "Save a neutral condition-change note supported by both referenced checklists.",
                "Log a documented change between comparable observations without assigning responsibility.",
            ),
            PAIR,
        ),
    ),
    tasks=(
        Task(
            "archive_comparable_change",
            (
                (
                    SAVE_CHANGE,
                    OUT,
                    BACK,
                    COMPARE,
                    Call("save", **PAIR_ARGS),
                    Assistant(
                        (
                            "Saved condition note {result.reference}: {review.finding} The checklists do not establish cause or responsibility.",
                        )
                    ),
                ),
            ),
            partial(_cases, status="changed"),
        ),
        Task(
            "no_change_to_archive",
            (
                (
                    SAVE_CHANGE,
                    OUT,
                    BACK,
                    COMPARE,
                    Assistant(
                        (
                            "{review.finding} There is no documented difference for this check, so I did not file a change note.",
                        )
                    ),
                ),
            ),
            partial(_cases, status="same"),
        ),
        Task(
            "missing_evidence",
            (
                (
                    SAVE_CHANGE,
                    OUT,
                    BACK,
                    COMPARE,
                    Assistant(("{review.finding} I did not file a change note.",)),
                ),
            ),
            partial(_cases, status="missing"),
        ),
        Task(
            "incompatible_evidence",
            (
                (
                    SAVE_CHANGE,
                    OUT,
                    BACK,
                    COMPARE,
                    Assistant(("{review.finding} I did not file a change note.",)),
                ),
            ),
            partial(_cases, status="incompatible"),
        ),
        Task(
            "comparison_only",
            (
                (
                    User(
                        (
                            "Compare the logged departure and return checks for {box}; report the evidence and do not save a note.",
                            "Can you tell whether the checklists for {box} show a like-for-like change? Read only.",
                            "For {box}, tell me what the pair of checklists supports about the recorded condition. No filing.",
                        )
                    ),
                    OUT,
                    BACK,
                    COMPARE,
                    Assistant(("{review.finding} No note was saved.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "departure_baseline",
            (
                (
                    User(
                        (
                            "What was observed on the departure checklist for {box}? I only need the baseline.",
                            "Read {box}'s outgoing condition entry, including the rubric. Don't compare it with the return.",
                            "Give me the item and mark logged before {box} left, if there is a mark.",
                        )
                    ),
                    OUT,
                    Assistant(
                        (
                            "Departure checklist {outgoing_record.ref}: {outgoing_record.item} under {outgoing_record.rubric}; observation: {outgoing_record.mark}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "return_evidence_before_inference",
            (
                (
                    User(
                        (
                            "I heard {box} came back in a different condition. What did its return checklist actually record?",
                            "Just read the incoming entry for {box}. I'm not supplying a claim about what changed.",
                            "Show me the recorded return observation for {box}, not an attribution or a change note.",
                        )
                    ),
                    BACK,
                    Assistant(
                        (
                            "Return checklist {return_record.ref}: {return_record.item} under {return_record.rubric}; observation: {return_record.mark}. That entry alone does not establish a change.",
                        )
                    ),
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
                            "Are any departure or return photos indexed for {box}? I only need file counts.",
                            "Count the indexed photo records for each stage of {box}'s loan, without assessing condition.",
                            "For {box}, tell me how many photos are on file from before and after the loan. Don't interpret them.",
                        )
                    ),
                    Call("photos", box="{box}"),
                    Assistant(
                        (
                            "The index lists {result.departure_photos} departure photos and {result.return_photos} return photos. The counts don't establish condition.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "departure": (direct_case, _departure),
    "return": (direct_case, _return),
    "photos": (direct_case, _photos),
    "compare": (direct_case, _compare),
    "save": (direct_case, _save),
}
