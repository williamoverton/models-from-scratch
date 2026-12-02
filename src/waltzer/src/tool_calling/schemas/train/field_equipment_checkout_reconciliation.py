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


CREWS = ("Creek", "Hill", "Meadow", "Park")
GEAR = ("range pole", "survey tripod", "sample cooler", "measuring wheel")


def _scan(shift, asset):
    rng = Random(f"scan/{shift}/{asset}")
    return {"entry": rng.choice(CREWS), "event": "out"}


def _note(shift, asset):
    rng = Random(f"note/{shift}/{asset}")
    return {
        "crew": rng.choice(CREWS),
        "action": rng.choice(("accepted", "accepted", "expected")),
    }


def _stock(shift, asset, expected):
    counted = Random(f"shelf/{shift}/{asset}").randint(0, 4)
    gap = int(expected) - counted
    return {"count": counted, "shortfall": max(0, gap), "surplus": max(0, -gap)}


def _reconcile(entry, action, crew):
    if action != "accepted":
        return {"holder": f"{entry} (last scan; {crew} handoff unconfirmed)"}
    return {"holder": f"{crew} (confirmed by crew note)"}


def _record(shift, asset, to_crew):
    old = _scan(shift, asset)["entry"]
    note = _note(shift, asset)
    if note == {"crew": to_crew, "action": "accepted"} and to_crew != old:
        return {"status": "recorded in shift ledger", "holder": to_crew}
    return {"status": "unchanged; no confirmed change", "holder": old}


def _cases(rng, count, *, confirmed_change=None):
    while count:
        shift = f"F{rng.randrange(100, 1000)}"
        asset = rng.choice(GEAR)
        if confirmed_change is not None:
            note = _note(shift, asset)
            entry = _scan(shift, asset)["entry"]
            can_change = note["action"] == "accepted" and note["crew"] != entry
            if can_change != confirmed_change:
                continue
        yield {"shift": shift, "asset": asset, "expected": str(rng.randint(1, 4))}
        count -= 1


SHIFT = Parameter(("shift", "round_id"))
ASSET = Parameter(("asset", "gear"))
CREW = Parameter(("crew", "noted_crew"))

CHECKOUT_READ = User(
    (
        "For shift {shift}, who had the {asset} according to the checkout scanner only?",
        "Pull the recorded checkout scan for the {asset} on {shift}; I don't need a custody opinion.",
        "What crew does the scanner show taking the {asset} on round {shift}?",
    )
)
HANDOFF_READ = User(
    (
        "For shift {shift}, did the crew actually accept the {asset}, or is that just an expected handoff? Check the crew note.",
        "What did the receiver write about the {asset} on {shift}? I need the note, not the scanner entry.",
        "Look up the field note for the {asset} on {shift} and tell me what it says the receiving crew did.",
    )
)
STOCK_COUNT = User(
    (
        "For {shift}, count the {asset} units on the shelf against {expected} expected on the shelf, excluding checked-out units.",
        "We should have {expected} units of {asset} on the shelf after checkouts for {shift}. Is physical stock short?",
        "Compare the physical shelf tally for {asset} at {shift} with the shelf target of {expected}; I don't need custodian names.",
    )
)
CUSTODY_CHECK = User(
    (
        "Check scan and crew note for the {asset} on {shift}. Who has custody? Leave the ledger alone.",
        "For {shift}, reconcile the scanner and receiver note on the {asset}, but don't change anything.",
        "Can you tell who has the {asset} on round {shift}? Use both the scan and the handoff note, read-only.",
    )
)
RECORD = User(
    (
        "Check the checkout scan and handoff note for the {asset} on {shift}. Change the ledger only if the note confirms a different crew accepted it.",
        "For {shift}, correct the ledger holder for the {asset} only if the receiving crew accepted it and differs from the crew on the scan.",
        "Please check custody of the {asset} on {shift}. If the note confirms a transfer to a crew other than the one scanned, record it; otherwise leave the ledger alone.",
    )
)

EVIDENCE = (
    Call("scan", save_as="scanned", shift="{shift}", asset="{asset}"),
    Call("note", save_as="noted", shift="{shift}", asset="{asset}"),
)


SCHEMA = Schema(
    id="field_equipment_checkout_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "scan",
            ("checkout_scan", "find_gear_scan"),
            (
                "Read a gear item's checkout scan.",
                "Look up the scanner's recorded checkout crew.",
            ),
            (SHIFT, ASSET),
        ),
        Tool(
            "note",
            ("crew_handoff_note", "read_receiver_note"),
            (
                "Read the receiver's handoff note.",
                "Find whether a crew accepted or expected the gear.",
            ),
            (SHIFT, ASSET),
        ),
        Tool(
            "stock",
            ("compare_shelf_count", "gear_stock_gap"),
            (
                "Compare physical stock to an expected shelf count.",
                "Tally shelf units and report shortages or surplus.",
            ),
            (SHIFT, ASSET, Parameter(("expected", "shelf_target"))),
        ),
        Tool(
            "reconcile",
            ("resolve_custody", "compare_handoff_evidence"),
            (
                "Compare scan and note without editing custody.",
                "Infer the holder from scan and receiving evidence.",
            ),
            (
                Parameter(("entry", "scan_crew")),
                Parameter(("action", "note_action")),
                CREW,
            ),
        ),
        Tool(
            "record",
            ("record_custody_change", "correct_checkout_holder"),
            (
                "Record a confirmed gear transfer in the ledger.",
                "Change the ledger holder to the confirmed receiver.",
            ),
            (SHIFT, ASSET, Parameter(("to_crew", "new_holder"))),
        ),
    ),
    tasks=(
        Task(
            "checkout_entry",
            (
                (
                    CHECKOUT_READ,
                    Call("scan", shift="{shift}", asset="{asset}"),
                    Assistant(("The scanner shows {result.entry} checked it out.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "receiver_note",
            (
                (
                    HANDOFF_READ,
                    Call("note", shift="{shift}", asset="{asset}"),
                    Assistant(
                        ("The note says {result.crew} {result.action} the handoff.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "shelf_count",
            (
                (
                    STOCK_COUNT,
                    Call(
                        "stock", shift="{shift}", asset="{asset}", expected="{expected}"
                    ),
                    Assistant(
                        (
                            "Counted {result.count} against {expected}: {result.shortfall} short, {result.surplus} surplus.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "custody_review",
            (
                (
                    CUSTODY_CHECK,
                    *EVIDENCE,
                    Call(
                        "reconcile",
                        entry="{scanned.entry}",
                        action="{noted.action}",
                        crew="{noted.crew}",
                    ),
                    Assistant(("Custody: {result.holder}. No ledger change.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ledger_review",
            (
                (
                    RECORD,
                    *EVIDENCE,
                    Call(
                        "record",
                        shift="{shift}",
                        asset="{asset}",
                        to_crew="{noted.crew}",
                    ),
                    Assistant(("Custody {result.status}: {result.holder}.",)),
                ),
            ),
            partial(_cases, confirmed_change=True),
        ),
        Task(
            "ledger_followthrough",
            (
                (
                    RECORD,
                    *EVIDENCE,
                    Assistant(
                        (
                            "The scan lists {scanned.entry}; the note says {noted.crew} {noted.action} the handoff. No confirmed change to record.",
                        )
                    ),
                ),
            ),
            partial(_cases, confirmed_change=False),
        ),
    ),
)

SIMULATIONS = {
    "scan": (direct_case, _scan),
    "note": (direct_case, _note),
    "stock": (direct_case, _stock),
    "reconcile": (direct_case, _reconcile),
    "record": (direct_case, _record),
}
