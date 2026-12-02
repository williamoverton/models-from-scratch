"""Reconstruct a partial sign replacement chronology from distinct archive records."""

from datetime import date, timedelta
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


def _fixtures():
    rng = Random(86384)
    ids = iter(rng.sample(range(1000, 10000), 6 * 280))
    for _ in range(280):
        docket, installation, removal, handover, old, new = (
            f"P{next(ids)}" for _ in range(6)
        )
        mount = date(1975, 1, 1) + timedelta(days=rng.randrange(16000))
        lift = mount + timedelta(days=rng.randint(200, 4000))
        swap = lift + timedelta(days=rng.choice((0, 0, 3, 6, 14)))
        kind = rng.randrange(7)
        status = "planned" if kind == 3 else "missing" if kind == 4 else "observed"
        witness = lift + timedelta(days=rng.choice((-2, 1, 2))) if kind == 2 else lift
        if kind in (1, 5, 6):
            witness = None
        replaced = old if kind != 6 else "not identified"
        if kind == 5:
            swap = lift - timedelta(days=rng.randint(1, 5))
        elif kind == 2:
            swap = lift + timedelta(days=rng.choice((-4, 0, 1, 4)))
        yield (
            docket,
            (
                {"install": installation, "removal": removal, "handover": handover},
                {"sign": old, "date": mount.isoformat()},
                {
                    "sign": old,
                    "status": status,
                    "date": lift.isoformat() if status != "missing" else "not recorded",
                },
                {
                    "successor": new,
                    "installed": swap.isoformat(),
                    "replaces": replaced,
                    "old_lift": witness.isoformat() if witness else "not recorded",
                },
            ),
        )


_DOCKETS = dict(_fixtures())
_INSTALLS = {refs["install"]: row for refs, row, _, _ in _DOCKETS.values()}
_REMOVALS = {refs["removal"]: row for refs, _, row, _ in _DOCKETS.values()}
_HANDOVERS = {refs["handover"]: row for refs, _, _, row in _DOCKETS.values()}
_BUNDLES = {
    (refs["install"], refs["removal"], refs["handover"])
    for refs, *_ in _DOCKETS.values()
}


def _docket(docket):
    return _DOCKETS[docket][0]


def _installation(install):
    return _INSTALLS[install]


def _removal(removal):
    return _REMOVALS[removal]


def _handover(handover):
    return _HANDOVERS[handover]


def _sequence(install, removal, handover):
    if (install, removal, handover) not in _BUNDLES:
        return {
            "record": "References do not share a docket.",
            "inference": "No joined chronology.",
        }
    mounted, lifted, successor = (
        _INSTALLS[install],
        _REMOVALS[removal],
        _HANDOVERS[handover],
    )
    lift = lifted["date"]
    witness = successor["old_lift"]
    change = successor["installed"]
    records = (
        f"{mounted['sign']} mounted {mounted['date']}; lift {lift} ({lifted['status']}); "
        f"{successor['successor']} mounted {change} (replaces {successor['replaces']}); "
        f"handover lift entry: {witness}."
    )
    if successor["replaces"] != mounted["sign"]:
        inference = "The handover does not identify the old sign; no replacement link established."
    elif lifted["status"] != "observed":
        inference = "The old installation precedes the successor installation; the lift is not independently confirmed."
    elif witness != "not recorded" and witness != lift:
        if max(witness, lift) < change:
            inference = "Lift dates disagree, but both put the lift before successor installation."
        elif change < min(witness, lift):
            inference = "Lift dates disagree, but both put the lift after successor installation."
        else:
            inference = "Lift dates disagree and do not settle strict order relative to successor installation."
    elif lift == change:
        inference = "Both events follow the old installation, but the same date does not establish within-day order."
    elif lift < change:
        inference = "As recorded, old installation precedes lift, which precedes successor installation."
    else:
        inference = "The recorded successor installation predates the lift; don't infer a remove-then-install sequence."
    if (
        lifted["status"] == "observed"
        and successor["replaces"] == mounted["sign"]
        and witness == lift
    ):
        inference += " The two lift records agree."
    return {"record": records, "inference": inference}


def _cases(rng, count):
    for docket in rng.sample(tuple(_DOCKETS), count):
        yield {"docket": docket, **_DOCKETS[docket][0]}


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


_INSTALL = Parameter(("install", "mount_slip"))
_REMOVAL = Parameter(("removal", "lift_sheet"))
_HANDOVER = Parameter(("handover", "successor_card"))
_INDEX = Call("docket", docket="{docket}", save_as="refs")

SCHEMA = Schema(
    "park_sign_archive_replacement_event_sequence",
    (
        Tool(
            "docket",
            ("sign_replacement_docket", "find_replacement_records"),
            (
                "List the installation, removal and handover references.",
                "Find archival source cards for a replacement docket.",
            ),
            (Parameter(("docket", "file_ref")),),
        ),
        Tool(
            "install",
            ("read_mount_slip", "original_install_entry"),
            (
                "Read the old sign's installation record.",
                "Get the old sign and mounting date from its slip.",
            ),
            (_INSTALL,),
        ),
        Tool(
            "removal",
            ("read_lift_sheet", "removal_record_status"),
            (
                "Read whether removal was observed, planned or unrecorded.",
                "Read the removal sheet, including its date status.",
            ),
            (_REMOVAL,),
        ),
        Tool(
            "handover",
            ("read_successor_card", "handover_observations"),
            (
                "Read the successor and any predecessor observations.",
                "Get the successor handover's dates and identity link.",
            ),
            (_HANDOVER,),
        ),
        Tool(
            "sequence",
            ("reconstruct_sign_events", "compare_replacement_sources"),
            (
                "Compare the three archival records and separate chronology from inference.",
                "Check the install, lift and successor records for supported order and disagreement.",
            ),
            (_INSTALL, _REMOVAL, _HANDOVER),
        ),
    ),
    (
        _task(
            "file_index",
            (
                "List the three source references filed under {docket}; don't reconstruct the events yet.",
                "What installation, lift and handover slips are indexed in {docket}?",
                "Find the records for {docket}. I only need the document references.",
            ),
            _INDEX,
            Assistant(
                (
                    "Installation: {refs.install}; lift: {refs.removal}; handover: {refs.handover}.",
                )
            ),
        ),
        _task(
            "source_mount",
            (
                "For slip {install}, what sign was mounted, and when?",
                "Quote the installation recorded on {install}, not the replacement date.",
                "Pull the old sign's mount date and sign ID from slip {install}.",
            ),
            Call("install", install="{install}"),
            Assistant(("Slip records {result.sign} installed {result.date}.",)),
        ),
        _task(
            "source_lift",
            (
                "Does sheet {removal} record an actual lift, only a plan, or neither? Don't amend it.",
                "Read the date and evidence status on lift sheet {removal}; no changes are approved.",
                "What does {removal} actually say about removal? I don't need an inferred replacement date.",
            ),
            Call("removal", removal="{removal}"),
            Assistant(
                ("Lift sheet for {result.sign}: {result.status}; date {result.date}.",)
            ),
        ),
        _task(
            "source_successor",
            (
                "Read successor card {handover}, including whatever it says about the old sign.",
                "What successor and prior-sign facts does {handover} record on its own?",
                "Quote the recorded installation, predecessor link and lift entry from {handover}.",
            ),
            Call("handover", handover="{handover}"),
            Assistant(
                (
                    "{result.successor} installed {result.installed}; replaces {result.replaces}; old lift: {result.old_lift}.",
                )
            ),
        ),
        _task(
            "partial_chronology",
            (
                "Reconstruct the replacement sequence for {docket} from archive records only; flag any uncertainty.",
                "Compare the three sources for {docket}. What order can we infer, versus what the records actually say?",
                "Build a partial chronology for {docket}, preserving conflicting dates. No fieldwork or catalog changes.",
            ),
            _INDEX,
            Call(
                "sequence",
                install="{refs.install}",
                removal="{refs.removal}",
                handover="{refs.handover}",
            ),
            Assistant(("Records: {result.record} Inference: {result.inference}",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("docket", _docket),
        ("install", _installation),
        ("removal", _removal),
        ("handover", _handover),
        ("sequence", _sequence),
    )
}
