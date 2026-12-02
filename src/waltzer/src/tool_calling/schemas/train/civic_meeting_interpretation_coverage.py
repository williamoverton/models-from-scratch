"""Compare a language handoff with resequencing without booking anyone."""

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


LANGUAGES = ("Somali", "Arabic", "Spanish", "Polish")


def _time(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def _settings(meeting, block):
    rng = Random(f"interpretation/agenda/{meeting}/{block}")
    start = rng.choice((540, 570))
    return rng.choice(LANGUAGES), start, rng.random() < 0.75, rng.random() < 0.8


def _brief(meeting, block):
    language, start, handoff, move = _settings(meeting, block)
    return {
        "language": language,
        "slot": f"{_time(start)}–{_time(start + 30)}",
        "handoff": _time(start + 15) if handoff else "not allowed",
        "alternate": f"{_time(start + 120)}–{_time(start + 150)}"
        if move
        else "not allowed",
    }


def _roster(meeting, language, start):
    rng = Random(f"interpretation/roster/{meeting}/{language}/{start}")
    names = rng.sample(("Dara", "Mo", "Toni", "Rui", "Val"), 2)
    spans = rng.choice(
        (
            ((0, 30),),
            ((0, 15), (15, 30)),
            ((0, 15), (20, 30)),
            ((0, 15),),
            ((15, 30),),
            (),
        )
    )
    return [
        (name, start + left, start + right) for name, (left, right) in zip(names, spans)
    ]


def _range(meeting, block, language):
    _, start, _, _ = _settings(meeting, block)
    return {
        "windows": "; ".join(
            f"{name} {_time(left)}–{_time(right)}"
            for slot in (start, start + 120)
            for name, left, right in _roster(meeting, language, slot)
        )
        or "none"
    }


def _cover(rows, start, end):
    return [name for name, left, right in rows if left <= start and right >= end]


def _split(meeting, block):
    language, start, allowed, _ = _settings(meeting, block)
    if not allowed:
        return {"status": "blocked", "detail": "No handoff allowed in this block."}
    rows = _roster(meeting, language, start)
    middle = start + 15
    for first in _cover(rows, start, middle):
        for second in _cover(rows, middle, start + 30):
            if first != second:
                return {
                    "status": "split",
                    "detail": f"{first} to {_time(middle)}, then {second}; no gap.",
                }
    return {
        "status": "blocked",
        "detail": "No two interpreters cover both halves without a gap.",
    }


def _move(meeting, block):
    language, start, _, allowed = _settings(meeting, block)
    if not allowed:
        return {"status": "blocked", "detail": "No approved alternate slot."}
    alt = start + 120
    covering = _cover(_roster(meeting, language, alt), alt, alt + 30)
    if not covering:
        return {
            "status": "blocked",
            "detail": "No interpreter covers the whole alternate slot.",
        }
    return {
        "status": "resequence",
        "detail": f"Move the whole block to {_time(alt)} with {covering[0]}.",
    }


def _published(meeting, block, expected):
    mode = Random(f"interpretation/published/{meeting}/{block}").choice(
        ("split", "single", "resequence", "blank")
    )
    if expected == "split":
        comparison = (
            "match: the sheet shows the feasible handoff"
            if mode == "split"
            else "mismatch: the sheet omits the feasible handoff"
        )
    elif mode == "split":
        comparison = "mismatch: the sheet claims a handoff the preview ruled out"
    elif mode == "blank":
        comparison = (
            "match on the handoff check: the sheet is blank and no handoff is feasible"
        )
    else:
        comparison = "no handoff is claimed; the other printed mode was not checked"
    return {"posted": mode, "comparison": comparison}


def _recommend(meeting, block):
    language, start, _, _ = _settings(meeting, block)
    if _cover(_roster(meeting, language, start), start, start + 30):
        return "single"
    if _split(meeting, block)["status"] == "split":
        return "split"
    if _move(meeting, block)["status"] == "resequence":
        return "resequence"
    return "blocked"


def _cases(rng, count, *, recommendation=None, audit_handoff=False):
    while count:
        meeting, block = f"M{rng.randrange(10000, 99999)}", f"B{rng.randrange(2, 9)}"
        if recommendation is not None and _recommend(meeting, block) != recommendation:
            continue
        if audit_handoff and _split(meeting, block)["status"] != (
            "split" if count % 2 else "blocked"
        ):
            continue
        yield {
            "meeting": meeting,
            "block": block,
            "language": _settings(meeting, block)[0],
        }
        count -= 1


MEETING = Parameter(("meeting", "session"))
BLOCK = Parameter(("block", "agenda_block"))
SCOPE = (MEETING, BLOCK)
CHECK_BLOCK = Call("brief", save_as="brief", meeting="{meeting}", block="{block}")
READ_WINDOWS = Call(
    "windows", meeting="{meeting}", block="{block}", language="{brief.language}"
)
PREVIEW_SPLIT = Call("split", save_as="plan", meeting="{meeting}", block="{block}")
PREVIEW_MOVE = Call("move", save_as="plan", meeting="{meeting}", block="{block}")
PLAN = User(
    (
        "Find a coverage plan for {meeting}/{block}: keep the slot if one interpreter or a permitted handoff covers it, otherwise look at moving it whole. No bookings.",
        "Can we cover {block} in {meeting} in place, either with one person or a gapless allowed handoff? If not, consider moving it intact. Just advise.",
        "For {meeting} block {block}, prefer coverage in the current slot, including a split at an approved handoff; fall back to a whole-block move. Leave the schedule alone.",
    )
)

SCHEMA = Schema(
    id="civic_meeting_interpretation_coverage",
    offer_all_tools=True,
    tools=(
        Tool(
            "brief",
            ("read_language_brief", "get_block_constraints"),
            (
                "Read language, slot, handoff and move constraints.",
                "Get one agenda block's language requirement and timing rules.",
            ),
            SCOPE,
        ),
        Tool(
            "windows",
            ("read_interpreter_windows", "list_language_availability"),
            (
                "Read language availability near this block; no reservations.",
                "List interpreter windows for the current and alternate slots.",
            ),
            (*SCOPE, Parameter(("language", "requested_language"))),
        ),
        Tool(
            "split",
            ("preview_interpreter_split", "plan_gapless_handoff"),
            (
                "Preview a gapless interpreter handoff in the current slot.",
                "Check feasibility of splitting coverage at the permitted midpoint.",
            ),
            SCOPE,
        ),
        Tool(
            "move",
            ("preview_block_move", "assess_resequence_option"),
            (
                "Preview moving the full block to the approved alternate slot.",
                "Assess alternate timing with one interpreter; don't reschedule.",
            ),
            SCOPE,
        ),
        Tool(
            "published",
            ("compare_run_sheet_mode", "check_printed_coverage"),
            (
                "Compare the printed mode with a handoff preview: split or blocked.",
                "Check the independent run sheet against the handoff status without validating other modes or making edits.",
            ),
            (*SCOPE, Parameter(("expected", "planned_mode"))),
        ),
    ),
    tasks=(
        Task(
            "read_brief",
            (
                (
                    User(
                        (
                            "What language and timing constraints are written for {meeting} block {block}?",
                            "Pull just the brief for {meeting}/{block}. I need the language, slot and allowed changes.",
                            "For {block} in {meeting}, read the agenda brief without looking up staff.",
                        )
                    ),
                    CHECK_BLOCK,
                    Assistant(
                        (
                            "{brief.language}, {brief.slot}. Handoff: {brief.handoff}; alternate slot: {brief.alternate}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_windows",
            (
                (
                    User(
                        (
                            "List the {language} interpreter windows near {meeting}/{block}, no recommendation yet.",
                            "For {meeting} block {block}, who is available for {language}, and when? Don't hold anyone.",
                            "I already know {block} needs {language}. Just pull the availability for that block in {meeting}.",
                        )
                    ),
                    Call(
                        "windows",
                        meeting="{meeting}",
                        block="{block}",
                        language="{language}",
                    ),
                    Assistant(
                        ("Published availability: {result.windows}. No holds placed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "assess_split_only",
            (
                (
                    User(
                        (
                            "At {meeting}/{block}, can two interpreters hand off at the permitted break? Don't consider moving it.",
                            "Preview a gapless interpreter split for {block} in {meeting}, leaving its slot fixed.",
                            "Check just the handoff option for {meeting} block {block}; don't change anything.",
                        )
                    ),
                    PREVIEW_SPLIT,
                    Assistant(("{plan.detail} Nothing booked.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "assess_move_only",
            (
                (
                    User(
                        (
                            "Could we move all of {meeting}/{block} to its alternate slot with one interpreter? Don't move it yet.",
                            "For {block} in {meeting}, ignore handoffs and check if resequencing gives continuous coverage.",
                            "Check just the whole-block move option for {meeting} block {block}. This is a preview.",
                        )
                    ),
                    PREVIEW_MOVE,
                    Assistant(("{plan.detail} No schedule change made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "plan_single",
            (
                (
                    PLAN,
                    CHECK_BLOCK,
                    READ_WINDOWS,
                    Assistant(
                        (
                            "One {brief.language} interpreter can cover {brief.slot} in full. Keep the existing slot; nothing booked.",
                        )
                    ),
                ),
            ),
            partial(_cases, recommendation="single"),
        ),
        Task(
            "plan_split",
            (
                (
                    PLAN,
                    CHECK_BLOCK,
                    READ_WINDOWS,
                    PREVIEW_SPLIT,
                    Assistant(
                        ("Keep the slot with a handoff. {plan.detail} Nothing booked.",)
                    ),
                ),
            ),
            partial(_cases, recommendation="split"),
        ),
        Task(
            "plan_move",
            (
                (
                    PLAN,
                    CHECK_BLOCK,
                    READ_WINDOWS,
                    PREVIEW_MOVE,
                    Assistant(
                        (
                            "The current slot cannot be covered as allowed. {plan.detail} Nothing booked or moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, recommendation="resequence"),
        ),
        Task(
            "plan_blocked",
            (
                (
                    PLAN,
                    CHECK_BLOCK,
                    READ_WINDOWS,
                    Assistant(
                        (
                            "The windows don't support an allowed plan for {brief.language}. Ask for more availability or approved timing options; nothing booked.",
                        )
                    ),
                ),
            ),
            partial(_cases, recommendation="blocked"),
        ),
        Task(
            "verify_printed_mode",
            (
                (
                    User(
                        (
                            "At {meeting}/{block}, check whether an in-slot handoff is possible, then compare that result with the printed sheet, even if it's blocked.",
                            "Preview the interpreter split for {block} in {meeting}. Audit the run sheet for that handoff whether the preview passes or fails.",
                            "For {meeting} block {block}, check handoff feasibility, then say whether the printed entry is consistent with that check. No edits.",
                        )
                    ),
                    PREVIEW_SPLIT,
                    Call(
                        "published",
                        meeting="{meeting}",
                        block="{block}",
                        expected="{plan.status}",
                    ),
                    Assistant(
                        (
                            "{plan.detail} Printed mode: {result.posted}. Result: {result.comparison}. No edits.",
                        )
                    ),
                ),
            ),
            partial(_cases, audit_handoff=True),
        ),
    ),
)

SIMULATIONS = {
    "brief": (direct_case, _brief),
    "windows": (direct_case, _range),
    "split": (direct_case, _split),
    "move": (direct_case, _move),
    "published": (direct_case, _published),
}
