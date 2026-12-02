"""Enumerate civil month candidates before considering an independent dated register."""

from calendar import monthrange
from datetime import date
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

_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _month(number):
    year, index = divmod(number, 12)
    return f"{year:04d}-{index + 1:02d}"


def _number(civil_month):
    year, month = map(int, civil_month.split("-"))
    return 12 * year + month - 1


def _search(span, day, weekday):
    start, end = map(_number, span.split(".."))
    day = int(day)
    matches = []
    for number in range(start, end + 1):
        year, month = map(int, _month(number).split("-"))
        first, length = monthrange(year, month)
        if 1 <= day <= length and _WEEKDAYS[(first + day - 1) % 7] == weekday:
            matches.append(_month(number))
    return {"months": ", ".join(matches) if matches else "none"}


def _register_date(rng, start, end, day, weekday, matches):
    """Draw from both agreement and independent ways the register can disagree."""
    options = ["not found"]
    matching_months = [] if matches == "none" else matches.split(", ")
    if matching_months:
        month = rng.choice(matching_months)
        options.extend(
            (f"{month}-{day:02d}", f"{month}-{rng.choice((1, 8, 14, 19, 24, 27)):02d}")
        )

    wrong_weekday = []
    for number in range(start, end + 1):
        civil_month = _month(number)
        year, month = map(int, civil_month.split("-"))
        if day <= monthrange(year, month)[1] and civil_month not in matching_months:
            wrong_weekday.append(date(year, month, day).isoformat())
    if wrong_weekday:
        options.append(rng.choice(wrong_weekday))

    outside = f"{_month(end + 1)}..{_month(end + 24)}"
    outside_matches = _search(outside, str(day), weekday)["months"]
    if outside_matches != "none":
        options.append(f"{rng.choice(outside_matches.split(', '))}-{day:02d}")
    return rng.choice(options)


def _fixtures():
    rng = Random(8734)
    titles = (
        "blue bin",
        "window wash",
        "key pickup",
        "shoe repair",
        "boiler check",
        "garden visit",
        "book return",
        "parcel pickup",
        "clock repair",
        "piano lesson",
    )
    rows = {}
    for serial in rng.sample(range(10000, 99999), 900):
        start = rng.randrange(12 * 2016, 12 * 2031)
        end = start + rng.randrange(2, 12)
        span = f"{_month(start)}..{_month(end)}"
        day = str(rng.choice((2, 6, 9, 13, 17, 23, 28, 29, 30, 31)))
        weekday = rng.choice(_WEEKDAYS)
        note = rng.choice(titles)
        matches = _search(span, day, weekday)["months"]
        logged = _register_date(rng, start, end, int(day), weekday, matches)
        rows[f"N{serial}"] = (note, day, weekday, span, logged)
    return rows


_ROWS = _fixtures()


def _read_note(note_ref):
    text, day, weekday, _, _ = _ROWS[note_ref]
    return {"text": f"{text}, {weekday} {day}", "month": "not written"}


def _read_cover(note_ref):
    return {"span": _ROWS[note_ref][3]}


def _read_register(note_ref):
    text, _, _, _, logged = _ROWS[note_ref]
    return {"entry": text, "logged": logged}


def _corroborate(note_ref, months):
    _, day, weekday, span, logged = _ROWS[note_ref]
    if logged == "not found":
        return {"assessment": "There is no independent dated register entry."}
    month, logged_day = logged.rsplit("-", 1)
    start, end = map(_number, span.split(".."))
    if not start <= _number(month) <= end:
        reason = "outside the folder bounds"
    elif int(logged_day) != int(day):
        reason = "different day number"
    elif _WEEKDAYS[date.fromisoformat(logged).weekday()] != weekday:
        reason = "wrong weekday"
    elif month not in months.split(", "):
        reason = "not among the supplied matches"
    else:
        return {"assessment": f"The separate register supports {logged}."}
    return {"assessment": f"The register says {logged} ({reason}); no corroboration."}


def _cases(rng, count):
    for note_ref in rng.sample(tuple(_ROWS), count):
        _, day, weekday, span, _ = _ROWS[note_ref]
        yield {"note_ref": note_ref, "day": day, "weekday": weekday, "span": span}


_NOTE = Parameter(("note_ref", "loose_note"))
_SEARCH_INPUTS = (
    Parameter(("span", "civil_month_range")),
    Parameter(("day", "day_number")),
    Parameter(("weekday", "day_of_week")),
)

SCHEMA = Schema(
    "household_calendar_undated_note_candidate_months",
    (
        Tool(
            "note",
            ("read_loose_calendar_note", "inspect_undated_jotting"),
            (
                "Return the literal undated note.",
                "Read the handwritten wording and whether it names a month.",
            ),
            (_NOTE,),
        ),
        Tool(
            "cover",
            ("read_folder_month_bounds", "get_note_civil_span"),
            (
                "Read the folder's independent inclusive YYYY-MM..YYYY-MM limits.",
                "Get the inclusive civil-month span from the folder cover.",
            ),
            (_NOTE,),
        ),
        Tool(
            "search",
            ("find_weekday_month_matches", "enumerate_possible_months"),
            (
                "List every month in a YYYY-MM..YYYY-MM span with the requested weekday and day.",
                "Test the weekday and day across the inclusive civil-month span.",
            ),
            _SEARCH_INPUTS,
        ),
        Tool(
            "register",
            ("read_dated_household_register", "lookup_register_entry"),
            (
                "Read the independently dated register entry without assessing a candidate.",
                "Fetch the separate register's date for the note subject.",
            ),
            (_NOTE,),
        ),
        Tool(
            "corroborate",
            ("verify_month_matches_in_register", "crosscheck_candidate_months"),
            (
                "Compare candidate months for a note with its separately dated register entry.",
                "Assess independent register support without changing the candidate list.",
            ),
            (_NOTE, Parameter(("months", "candidate_months"))),
        ),
    ),
    (
        Task(
            "read_note",
            (
                (
                    User(
                        (
                            "Copy note {note_ref} as written; I don't need a date guess.",
                            "What's actually on the undated slip {note_ref}?",
                            "Transcribe {note_ref} and tell me whether it names a month.",
                        )
                    ),
                    Call("note", note_ref="{note_ref}"),
                    Assistant(("It says ‘{result.text}’. Month: {result.month}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_cover",
            (
                (
                    User(
                        (
                            "What civil-month limits does the folder cover give for {note_ref}?",
                            "Read only the inclusive filing range for note {note_ref}.",
                            "For {note_ref}, what's the month span on the cover before we do any date math?",
                        )
                    ),
                    Call("cover", note_ref="{note_ref}"),
                    Assistant(("The cover bounds are {result.span}, inclusive.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "arithmetic_only",
            (
                (
                    User(
                        (
                            "Within {span}, which months have day {day} on a {weekday}? List all matches.",
                            "I copied {weekday} the {day}. Test civil months {span} without choosing one.",
                            "For {span}, give every month where {day} falls on {weekday}. Dates only, no filing.",
                        )
                    ),
                    Call("search", span="{span}", day="{day}", weekday="{weekday}"),
                    Assistant(
                        (
                            "Calendar matches: {result.months}. This alone does not date the note.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_register",
            (
                (
                    User(
                        (
                            "What's the register date for note {note_ref}? Just read the register.",
                            "Find the separately dated entry for {note_ref}; don't infer from weekdays.",
                            "For {note_ref}, give me the register entry and its date, if present.",
                        )
                    ),
                    Call("register", note_ref="{note_ref}"),
                    Assistant(
                        ("Register search for ‘{result.entry}’: {result.logged}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "arithmetic_and_corroboration",
            (
                (
                    User(
                        (
                            "Note {note_ref} says {weekday} the {day}. Use its folder bounds for all month matches, then check the separate register. Keep those conclusions apart.",
                            "For {note_ref}, find where {weekday} the {day} fits within the cover range and say separately what the register supports.",
                            "Using the cover for {note_ref}, enumerate months for {weekday} {day}, then check them against the independent register. Don't date the note.",
                        )
                    ),
                    Call("cover", note_ref="{note_ref}", save_as="cover"),
                    Call(
                        "search",
                        span="{cover.span}",
                        day="{day}",
                        weekday="{weekday}",
                        save_as="calendar",
                    ),
                    Call(
                        "corroborate", note_ref="{note_ref}", months="{calendar.months}"
                    ),
                    Assistant(
                        (
                            "Calendar matches: {calendar.months}. {result.assessment} No date applied to the note.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "note": (direct_case, _read_note),
    "cover": (direct_case, _read_cover),
    "search": (direct_case, _search),
    "register": (direct_case, _read_register),
    "corroborate": (direct_case, _corroborate),
}
