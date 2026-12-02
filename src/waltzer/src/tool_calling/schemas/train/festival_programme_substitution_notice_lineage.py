"""Replay linked programme notices without assuming the revised bill was performed."""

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


def _replay(original, notices):
    work, credit = original
    head = "print"
    applied = []
    while True:
        successors = [row for row in notices if row[1] == head and row[2] == "signed"]
        if not successors:
            return work, credit, applied, ()
        if len(successors) > 1:
            return work, credit, applied, tuple(row[0] for row in successors)
        head, _, _, field, value = successors[0]
        applied.append((head, field))
        if field == "work":
            work = value
        else:
            credit = value


def _records():
    rng = Random(480573)
    refs = iter(rng.sample(range(0x10000, 0x100000), 4 * 900))
    ids = iter(rng.sample(range(0x1000, 0x10000), 4 * 900))
    titles = (
        "Fallow",
        "Mooring",
        "Rivulet",
        "Flare",
        "Blue Thread",
        "East Wind",
        "Garden Dial",
    )
    acts = (
        "Reed Trio",
        "Low Quay Duo",
        "Pine Players",
        "Hush Ensemble",
        "Estuary Band",
    )
    for _ in range(900):
        slot, bundle, stage, floor = (f"{next(refs):05X}" for _ in range(4))
        a, b, c, extra = (f"{next(ids):04X}" for _ in range(4))
        original, substitute, later = rng.sample(titles, 3)
        billed, amended = rng.sample(acts, 2)
        layout = rng.randrange(6)
        if layout == 0:
            notices = [
                (a, "print", "signed", "credit", amended),
                (b, a, "signed", "work", substitute),
            ]
        elif layout == 1:
            notices = [
                (a, "print", "signed", "work", substitute),
                (b, a, "signed", "credit", amended),
                (c, b, "signed", "work", later),
            ]
        elif layout == 2:
            notices = [
                (a, "print", "signed", "work", substitute),
                (b, a, "signed", "credit", amended),
                (c, a, "signed", "work", later),
            ]
        elif layout == 3:
            notices = [
                (a, "print", "withdrawn", "work", substitute),
                (b, a, "signed", "credit", amended),
            ]
        elif layout == 4:
            notices = [
                (a, "print", "signed", "credit", amended),
                (b, c, "signed", "work", substitute),
            ]
        else:
            notices = [
                (a, "print", "signed", "work", substitute),
                (b, a, "draft", "work", later),
                (c, a, "signed", "credit", amended),
            ]
        if rng.randrange(4) == 0:
            notices.append((extra, "print", "draft", "credit", rng.choice(acts)))
        rng.shuffle(notices)
        work, credit, _, _ = _replay((original, billed), notices)
        work_options = (work, work, original, substitute, later, None)
        credit_options = (credit, credit, billed, amended, None)
        stage_seen = (rng.choice(work_options), rng.choice(credit_options))
        floor_seen = (
            rng.choice(work_options if rng.randrange(3) else (stage_seen[0],)),
            rng.choice(credit_options if rng.randrange(3) else (stage_seen[1],)),
        )
        yield (
            slot,
            bundle,
            stage,
            floor,
            (original, billed),
            tuple(notices),
            stage_seen,
            floor_seen,
        )


_ROWS = tuple(_records())
_SLOTS = {row[0]: row for row in _ROWS}
_BUNDLES = {row[1]: row[5] for row in _ROWS}
_STAGE = {row[2]: row[6] for row in _ROWS}
_FLOOR = {row[3]: row[7] for row in _ROWS}
_NOTICES = {notice[0]: (row[0], notice) for row in _ROWS for notice in row[5]}


def _advert(slot):
    _, bundle, stage, floor, (work, credit), _, _, _ = _SLOTS[slot]
    return {
        "work": work,
        "credit": credit,
        "notices": bundle,
        "stage_ref": stage,
        "floor_ref": floor,
    }


def _notice_text(notice):
    ref, parent, status, field, value = notice
    return f"{ref} after {parent}: {status} {field} → {value}"


def _notices(bundle):
    return {"links": "; ".join(map(_notice_text, _BUNDLES[bundle]))}


def _entry(notice):
    slot, row = _NOTICES[notice]
    return {"slot": slot, "link": _notice_text(row)}


def _observation(values):
    work, credit = values
    return {"work": work or "unrecorded", "performer": credit or "unrecorded"}


def _stage(report):
    return _observation(_STAGE[report])


def _floor(report):
    return _observation(_FLOOR[report])


def _summary(original, notices, stage_seen, floor_seen):
    work, credit, applied, fork = _replay(original, notices)
    history = ", ".join(f"{ref} ({field})" for ref, field in applied) or "none"
    detail = f"Print: {original[0]} / {original[1]}. Applied in order: {history}."
    if fork:
        detail += f" Stopped at {work} / {credit}: signed notices {fork[0]} and {fork[1]} compete."
    else:
        detail += f" Revised bill: {work} / {credit}."
    if not fork and len(applied) < len(notices):
        detail += " Unsigned, withdrawn or disconnected notices do not revise it."
    for field, baseline, stage_value, floor_value in zip(
        ("Work", "Performer"), (work, credit), stage_seen, floor_seen
    ):
        if stage_value is None and floor_value is None:
            detail += f" {field} unrecorded in both show reports."
        elif stage_value is None:
            detail += f" {field}: floor reports {floor_value}; stage is silent."
        elif floor_value is None:
            detail += f" {field}: stage reports {stage_value}; floor is silent."
        elif stage_value != floor_value:
            detail += f" {field} disputed: stage {stage_value}, floor {floor_value}."
        else:
            relation = (
                ""
                if fork
                else (
                    ", as revised"
                    if stage_value == baseline
                    else ", unlike the revised bill"
                )
            )
            detail += f" {field}, both show reports: {stage_value}{relation}."
    return detail


def _cases(rng, count):
    for (
        slot,
        bundle,
        stage,
        floor,
        original,
        notices,
        stage_seen,
        floor_seen,
    ) in rng.sample(_ROWS, count):
        yield {
            "slot": slot,
            "bundle": bundle,
            "stage": stage,
            "floor": floor,
            "notice": rng.choice(notices)[0],
            "summary": _summary(original, notices, stage_seen, floor_seen),
        }


SLOT = Parameter(("slot", "programme_entry"))
BUNDLE = Parameter(("bundle", "notice_register"))
NOTICE = Parameter(("notice", "amendment_ref"))
REPORT = Parameter(("report", "observation_ref"))
PRINT = Call("advert", slot="{slot}", save_as="printed")

SIMULATIONS = {
    "advert": (direct_case, _advert),
    "notices": (direct_case, _notices),
    "entry": (direct_case, _entry),
    "stage": (direct_case, _stage),
    "floor": (direct_case, _floor),
}

SCHEMA = Schema(
    id="festival_programme_substitution_notice_lineage",
    offer_all_tools=True,
    tools=(
        Tool(
            "advert",
            ("read_initial_programme", "original_advertised_slot"),
            (
                "Read original advertised work and credit with linked records.",
                "Get what the first printed slot promised, not what happened.",
            ),
            (SLOT,),
        ),
        Tool(
            "notices",
            ("read_linked_notice_register", "slot_amendment_chain"),
            (
                "Read a notice bundle with predecessor links and statuses.",
                "Get substitution and credit notices in register order.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "entry",
            ("read_individual_notice", "lookup_amendment_notice"),
            (
                "Read one notice, its slot and its predecessor.",
                "Get a specific amendment without replaying the chain.",
            ),
            (NOTICE,),
        ),
        Tool(
            "stage",
            ("read_stage_show_report", "stage_manager_observation"),
            (
                "Read the stage manager's observed work and performer.",
                "Get the backstage report of what was performed.",
            ),
            (REPORT,),
        ),
        Tool(
            "floor",
            ("read_floor_observer_report", "front_of_house_observation"),
            (
                "Read the separate floor observer's work and performer report.",
                "Get the front-of-house witness record, not a notice.",
            ),
            (REPORT,),
        ),
    ),
    tasks=(
        Task(
            "original_advertisement",
            (
                (
                    User(
                        (
                            "What did {slot} originally advertise, before notices or show reports?",
                            "Read the work and performer from the first printing for {slot}.",
                            "Which piece and credit were on the original bill for {slot}?",
                        )
                    ),
                    PRINT,
                    Assistant(
                        (
                            "The first print advertised {printed.work} with {printed.credit}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "notice_register",
            (
                (
                    User(
                        (
                            "List notices in bundle {bundle} with their links and statuses. Don't replay them.",
                            "Read the amendment register {bundle}, including draft or withdrawn notices.",
                            "What notice records does {bundle} contain? Include predecessor refs.",
                        )
                    ),
                    Call("notices", bundle="{bundle}"),
                    Assistant(("Register: {result.links}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_one_notice",
            (
                (
                    User(
                        (
                            "What does notice {notice} actually change, and which entry and predecessor does it name?",
                            "Read just notice {notice}: slot, predecessor, status and amendment.",
                            "Look up {notice} itself. I need its linked slot, earlier record and wording, not the whole register.",
                        )
                    ),
                    Call("entry", notice="{notice}"),
                    Assistant(("Slot {result.slot}: {result.link}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stage_manager_account",
            (
                (
                    User(
                        (
                            "What does stage manager report {stage} say was played and by whom?",
                            "Give me the backstage observation from {stage}, not the revised bill.",
                            "Read {stage} for observed work and performer. Say if either is unrecorded.",
                        )
                    ),
                    Call("stage", report="{stage}"),
                    Assistant(
                        (
                            "Stage report: work {result.work}; performer {result.performer}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "floor_observer_account",
            (
                (
                    User(
                        (
                            "Read front-of-house witness report {floor}; what work and performer did they see?",
                            "Give me only the floor observer's work and performer from {floor}.",
                            "What is actually recorded by the floor witness in {floor}?",
                        )
                    ),
                    Call("floor", report="{floor}"),
                    Assistant(
                        (
                            "Floor report: work {result.work}; performer {result.performer}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "replay_and_compare",
            (
                (
                    User(
                        (
                            "Audit {slot}: start from print and follow signed predecessor links, stopping at forks. Separate work and credit changes; compare both show reports. No edits.",
                            "For {slot}, replay linked signed notices and stop if they split. Distinguish the revised bill from what stage and floor observed; don't update the bill.",
                            "Trace {slot} from the original bill through signed notices. Keep credit-only changes separate and stop on competing links. Check both show accounts without rewriting anything.",
                        )
                    ),
                    PRINT,
                    Call("notices", bundle="{printed.notices}", save_as="lineage"),
                    Call("stage", report="{printed.stage_ref}", save_as="stage_seen"),
                    Call("floor", report="{printed.floor_ref}", save_as="floor_seen"),
                    Assistant(("{summary}",)),
                ),
            ),
            _cases,
        ),
    ),
)
