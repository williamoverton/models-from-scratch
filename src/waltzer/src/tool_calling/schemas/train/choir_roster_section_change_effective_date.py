"""Resolve half-open choir section history for a rehearsal without rewriting it."""

from datetime import date, timedelta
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

OUTCOMES = (
    "effective_day",
    "later_day",
    "overlap",
    "gap",
    "slip_conflict",
    "slip_stale",
)
SECTIONS = (
    "Soprano I",
    "Soprano II",
    "Alto I",
    "Alto II",
    "Tenor I",
    "Tenor II",
    "Bass I",
    "Bass II",
)
SINGERS = (
    "Ari Venn",
    "Bo Sellen",
    "Cai Verl",
    "Devi Wrenlow",
    "Eli Neral",
    "Fia Daven",
    "Gio Kelven",
    "Hal Trem",
    "Ira Lusk",
    "Jae Orrin",
    "Kit Vell",
    "Liv Brann",
)


def _catalog():
    rng = Random(67201)
    outcomes = list(OUTCOMES) * 196
    rng.shuffle(outcomes)
    history, calendar, slips, worksheets = {}, {}, {}, {}
    ids = rng.sample(range(1000, 10000), len(outcomes) * 3)
    days = rng.sample(range(2200), len(outcomes))
    for i, outcome in enumerate(outcomes):
        rehearsal, slip, sheet = (f"C{n}" for n in ids[3 * i : 3 * i + 3])
        singer = rng.choice(SINGERS)
        old, new = rng.sample(SECTIONS, 2)
        day = date(2027, 1, 1) + timedelta(days=days[i])
        elapsed = (
            0
            if outcome == "effective_day"
            else rng.randint(1, 7)
            if outcome == "later_day"
            else rng.randrange(8)
        )
        boundary = day - timedelta(days=elapsed)
        old_start = boundary - timedelta(days=rng.randint(16, 60))
        new_end = day + timedelta(days=rng.randint(5, 20))
        old_end = (
            day + timedelta(days=rng.randint(1, 4))
            if outcome == "overlap"
            else boundary
        )
        new_start = (
            day + timedelta(days=rng.randint(1, 4)) if outcome == "gap" else boundary
        )
        rows = [(old_start, old_end, old), (new_start, new_end, new)]
        rng.shuffle(rows)
        history[rehearsal] = rows
        calendar[rehearsal] = (singer, day, slip, sheet)
        signed_day = (
            day + timedelta(days=rng.choice((-7, 7)))
            if outcome == "slip_stale"
            else day
        )
        signed_section = old if outcome == "slip_conflict" else new
        slips[slip] = (singer, signed_day, signed_section)
        worksheets[sheet] = (singer, rng.choice(SECTIONS))
    return history, calendar, slips, worksheets


HISTORY, CALENDAR, SLIPS, WORKSHEETS = _catalog()


def _calendar(rehearsal):
    singer, day, slip, sheet = CALENDAR[rehearsal]
    return {"singer": singer, "day": str(day), "slip": slip, "worksheet": sheet}


def _history(rehearsal):
    return {
        "intervals": "; ".join(
            f"{section} [{start}, {end})" for start, end, section in HISTORY[rehearsal]
        )
    }


def _slip(slip):
    singer, day, section = SLIPS[slip]
    return {"singer": singer, "day": str(day), "section": section}


def _worksheet(worksheet):
    singer, section = WORKSHEETS[worksheet]
    return {"singer": singer, "section": section}


def _applicable(rehearsal):
    day = CALENDAR[rehearsal][1]
    return [row for row in HISTORY[rehearsal] if row[0] <= day < row[1]]


def _preview(rehearsal, section, slip):
    singer, day, linked_slip, _ = CALENDAR[rehearsal]
    rows = _applicable(rehearsal)
    if (
        len(rows) != 1
        or rows[0][2] != section
        or slip != linked_slip
        or SLIPS[slip] != (singer, day, section)
    ):
        return {"status": "blocked"}
    return {"status": "draft only", "section": section, "history": "unchanged"}


def _outcome(rehearsal):
    rows = _applicable(rehearsal)
    if len(rows) != 1:
        return "overlap" if rows else "gap"
    _, day, slip, _ = CALENDAR[rehearsal]
    _, signed_day, section = SLIPS[slip]
    if signed_day != day:
        return "slip_stale"
    if section != rows[0][2]:
        return "slip_conflict"
    return "effective_day" if rows[0][0] == day else "later_day"


def _cases(rng, count, *, outcome=None):
    pool = [item for item in CALENDAR if outcome is None or _outcome(item) == outcome]
    for rehearsal in rng.sample(pool, count):
        singer, day, slip, worksheet = CALENDAR[rehearsal]
        yield {
            "rehearsal": rehearsal,
            "singer": singer,
            "day": str(day),
            "slip": slip,
            "worksheet": worksheet,
        }


CHANGE = User(
    (
        "Preview {singer}'s section for rehearsal {rehearsal} only if one history interval applies and the signed slip agrees for that day. Keep history; flag if this is the effective day.",
        "For {singer} at {rehearsal}, draft just the rehearsal assignment if its dated history and slip agree on one section. Is it effective that very day? Leave the intervals alone.",
        "Check {rehearsal} for {singer}: preview only a unique dated section confirmed by the rehearsal slip. Keep history intact and tell me if the change takes effect that day.",
    )
)
WHEN = Call("calendar", rehearsal="{rehearsal}", save_as="event")
HISTORY_READ = Call("history", rehearsal="{rehearsal}")
SIGNED = Call("slip", slip="{event.slip}", save_as="signed")
PREVIEW = Call(
    "preview",
    rehearsal="{rehearsal}",
    section="{signed.section}",
    slip="{event.slip}",
    save_as="draft",
)
CHANGE_ENDINGS = {
    "effective_day": (
        SIGNED,
        PREVIEW,
        Assistant(
            (
                "{event.day} is the first day of {draft.section}. Preview only; history is {draft.history}.",
            )
        ),
    ),
    "later_day": (
        SIGNED,
        PREVIEW,
        Assistant(
            (
                "{draft.section} applies on {event.day}, but its interval began earlier. Preview only; history is {draft.history}.",
            )
        ),
    ),
    "overlap": (
        Assistant(
            (
                "Two section intervals cover {event.day}. Please confirm which is authoritative before I preview anything.",
            )
        ),
    ),
    "gap": (
        Assistant(
            (
                "No section interval covers {event.day}. Please provide the applicable assignment; I didn't preview one.",
            )
        ),
    ),
    "slip_conflict": (
        SIGNED,
        Assistant(
            (
                "The slip says {signed.section}, which disagrees with the sole interval covering {event.day}. Which source should be corrected? No preview made.",
            )
        ),
    ),
    "slip_stale": (
        SIGNED,
        Assistant(
            (
                "The slip covers {signed.day}, not {event.day}. I need a slip for this rehearsal before previewing it.",
            )
        ),
    ),
}

REHEARSAL = Parameter(("rehearsal", "session_ref"))
SLIP = Parameter(("slip", "signed_ref"))
SHEET = Parameter(("worksheet", "sheet_ref"))
SECTION = Parameter(("section", "voice_part"))

SCHEMA = Schema(
    id="choir_roster_section_change_effective_date",
    offer_all_tools=True,
    tools=(
        Tool(
            "calendar",
            ("read_rehearsal_calendar", "lookup_choir_session"),
            (
                "Read rehearsal date and source refs.",
                "Find the dated session and its linked records.",
            ),
            (REHEARSAL,),
        ),
        Tool(
            "history",
            ("read_section_intervals", "list_voice_part_history"),
            (
                "List section intervals [start, end).",
                "Read voice-part tenure: starts inclusive, ends exclusive.",
            ),
            (REHEARSAL,),
        ),
        Tool(
            "slip",
            ("read_signed_section_slip", "inspect_part_assignment_slip"),
            (
                "Read the signed singer, date and section.",
                "Inspect a dated section confirmation.",
            ),
            (SLIP,),
        ),
        Tool(
            "worksheet",
            ("read_rehearsal_worksheet", "inspect_seating_copy"),
            (
                "Read the section printed on the seating copy.",
                "Inspect the worksheet as filed, not the history.",
            ),
            (SHEET,),
        ),
        Tool(
            "preview",
            ("preview_rehearsal_section", "draft_session_part"),
            (
                "Preview a confirmed section without editing intervals.",
                "Draft a one-session assignment using its signed slip.",
            ),
            (REHEARSAL, SECTION, SLIP),
        ),
    ),
    tasks=(
        *(
            Task(
                f"preview_{outcome}",
                ((CHANGE, WHEN, HISTORY_READ, *CHANGE_ENDINGS[outcome]),),
                partial(_cases, outcome=outcome),
            )
            for outcome in OUTCOMES
        ),
        Task(
            "read_intervals",
            (
                (
                    User(
                        (
                            "List the section intervals for {singer} in the {day} rehearsal file {rehearsal}; don't select one.",
                            "For rehearsal {rehearsal} on {day}, show {singer}'s recorded section history and its boundaries.",
                            "What voice-part intervals does {rehearsal} on {day} hold for {singer}? History only.",
                        )
                    ),
                    HISTORY_READ,
                    Assistant(
                        (
                            "Recorded intervals (end dates excluded): {result.intervals}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_slip",
            (
                (
                    User(
                        (
                            "Read {slip}, the signed slip linked to {singer}'s {day} rehearsal. No preview.",
                            "What assignment did the slip {slip} attached to the {day} rehearsal actually sign?",
                            "Give me the singer, signed date and part on {slip} in the rehearsal file for {day}.",
                        )
                    ),
                    Call("slip", slip="{slip}"),
                    Assistant(("{result.singer}: {result.section}, {result.day}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_worksheet_copy",
            (
                (
                    User(
                        (
                            "Which section did the {day} seating copy {worksheet} print for {singer}?",
                            "Check the {day} worksheet {worksheet} as printed for {singer}, even if other records differ.",
                            "Read {worksheet} for {day}; I just need {singer}'s part on that seating copy.",
                        )
                    ),
                    Call("worksheet", worksheet="{worksheet}"),
                    Assistant(
                        (
                            "Worksheet {worksheet} prints {result.singer} under {result.section}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "calendar": (direct_case, _calendar),
    "history": (direct_case, _history),
    "slip": (direct_case, _slip),
    "worksheet": (direct_case, _worksheet),
    "preview": (direct_case, _preview),
}
