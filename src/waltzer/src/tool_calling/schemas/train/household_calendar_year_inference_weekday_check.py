"""Test year hypotheses against a month grid and separate same-year observations."""

from calendar import monthrange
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

_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _layout(year, month):
    first, length = monthrange(year, month)
    return f"{_MONTHS[month - 1]}/{_DAYS[first]}/{length}"


def _years(years):
    return ", ".join(map(str, years)) if years else "none"


def _fit_grid(span, layout):
    start, end = map(int, span.split(".."))
    month = _MONTHS.index(layout.split("/")[0]) + 1
    return {
        "years": _years(
            [year for year in range(start, end + 1) if _layout(year, month) == layout]
        )
    }


def _fixtures():
    rng = Random(31560)
    rows = {}
    source_names = (
        "school slip",
        "library card",
        "visit ticket",
        "collection notice",
        "class flyer",
        "club stub",
    )
    for serial in rng.sample(range(10000, 99999), 900):
        year = rng.randrange(1960, 2031)
        start, end = year - rng.randrange(6, 25), year + rng.randrange(6, 25)
        span = f"{start}..{end}"
        month = rng.choice((1, 2, 3, 4, 6, 8, 9, 10, 11, 12))
        layout = _layout(year, month)
        marks = []
        for source, mark_month in zip(
            rng.sample(source_names, 2),
            (month, rng.choice((1, 2, 3, 7, 9, 11))),
            strict=True,
        ):
            day = rng.randrange(3, 29)
            weekday = (monthrange(year, mark_month)[0] + day - 1) % 7
            if rng.randrange(12) == 0:
                weekday = (weekday + rng.randrange(1, 7)) % 7
            marks.append((source, mark_month, day, weekday))
        if rng.randrange(3) == 0:
            marks.append(("annual index", 2, 29, None))
        rows[f"G{serial}"] = (layout, span, marks)
    return rows


_ROWS = _fixtures()


def _grid(page):
    return {"layout": _ROWS[page][0]}


def _cover(page):
    return {"span": _ROWS[page][1]}


def _describe(mark):
    source, month, day, weekday = mark
    suffix = " listed" if weekday is None else f" {_DAYS[weekday]}"
    return f"{source}: {_MONTHS[month - 1]} {day}{suffix}"


def _marks(page):
    return {"marks": "; ".join(map(_describe, _ROWS[page][2]))}


def _agrees(year, mark):
    _, month, day, weekday = mark
    first, length = monthrange(year, month)
    return day <= length and (weekday is None or (first + day - 1) % 7 == weekday)


def _verify(page, years):
    original = [] if years == "none" else list(map(int, years.split(", ")))
    survivors = original[:]
    assessments = []
    for mark in _ROWS[page][2]:
        rejected = [year for year in original if not _agrees(year, mark)]
        if not original:
            effect = "no years to test"
        elif not rejected:
            effect = "rules out none"
        elif len(rejected) == len(original):
            effect = "rules out all"
        else:
            effect = f"rules out {_years(rejected)}"
        assessments.append(f"{_describe(mark)} ({effect})")
        survivors = [year for year in survivors if year not in rejected]
    return {"checks": "; ".join(assessments), "years": _years(survivors)}


def _cases(rng, count):
    for page in rng.sample(tuple(_ROWS), count):
        layout, span, _ = _ROWS[page]
        yield {
            "page": page,
            "layout": layout,
            "span": span,
            "years": _fit_grid(span, layout)["years"],
        }


_PAGE = Parameter(("page", "grid_ref"))

SCHEMA = Schema(
    "household_calendar_year_inference_weekday_check",
    (
        Tool(
            "grid",
            ("read_month_grid_shape", "inspect_calendar_layout"),
            (
                "Read month/first weekday/day count as seen on the yearless grid.",
                "Return the page layout without inferring its year.",
            ),
            (_PAGE,),
        ),
        Tool(
            "cover",
            ("read_calendar_cover_years", "get_grid_year_bounds"),
            (
                "Read the archive cover's inclusive YYYY..YYYY span.",
                "Get the filed year bounds for the grid.",
            ),
            (_PAGE,),
        ),
        Tool(
            "marks",
            ("read_same_year_clues", "get_detached_weekday_marks"),
            (
                "Read the separate weekday and leap-day clues.",
                "Transcribe loose records tied to the same year.",
            ),
            (_PAGE,),
        ),
        Tool(
            "fit",
            ("find_layout_compatible_years", "search_years_by_month_grid"),
            (
                "Find years in the span matching month/first weekday/day count.",
                "Enumerate grid matches within a YYYY..YYYY span.",
            ),
            (
                Parameter(("span", "year_range")),
                Parameter(("layout", "grid_signature")),
            ),
        ),
        Tool(
            "verify",
            ("test_years_against_loose_records", "check_weekday_year_hypotheses"),
            (
                "Test proposed years against separate clues for the page.",
                "Report each clue's eliminations and the surviving years.",
            ),
            (_PAGE, Parameter(("years", "proposed_years"))),
        ),
    ),
    (
        Task(
            "read_grid",
            (
                (
                    User(
                        (
                            "For page {page}, read the month grid without guessing its year.",
                            "Which month, starting weekday and day count are visible on {page}?",
                            "Copy the layout signature of {page} only.",
                        )
                    ),
                    Call("grid", page="{page}"),
                    Assistant(
                        ("Observed month/first weekday/day count: {result.layout}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_bounds",
            (
                (
                    User(
                        (
                            "What range of years does the folder cover permit for {page}?",
                            "Find the filed year limits for page {page}; no inference yet.",
                            "Read just the inclusive year span the archive gives for grid {page}.",
                        )
                    ),
                    Call("cover", page="{page}"),
                    Assistant(("Cover range: {result.span}, inclusive.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_independent_marks",
            (
                (
                    User(
                        (
                            "List the loose same-year clues filed with {page}; don't evaluate them.",
                            "What date markings do the other records actually give for {page}?",
                            "Transcribe the detached weekday or leap-day clues for page {page}.",
                        )
                    ),
                    Call("marks", page="{page}"),
                    Assistant(("Separate observations: {result.marks}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "layout_only",
            (
                (
                    User(
                        (
                            "Which years in {span} could have month/first weekday/day count {layout}? Don't use other notes.",
                            "Use the grid signature {layout} alone to find all matching years in {span}.",
                            "Between the bounds {span}, list every year with layout {layout}; don't choose one.",
                        )
                    ),
                    Call("fit", span="{span}", layout="{layout}"),
                    Assistant(
                        (
                            "Grid-compatible years: {result.years}. This only checks the grid.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_proposed_years",
            (
                (
                    User(
                        (
                            "The proposed years for {page} are {years}. Check each against the loose records and say what remains.",
                            "For {page}, test years {years} using the detached weekday or leap-day clues. Show what each clue rules out.",
                            "Audit the separate marks for {page} against {years}, keeping all surviving years. Don't alter the calendar.",
                        )
                    ),
                    Call("verify", page="{page}", years="{years}"),
                    Assistant(("{result.checks}. Remaining years: {result.years}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "infer_and_verify",
            (
                (
                    User(
                        (
                            "Grid {page} has layout {layout}. Use its cover limits to find plausible years, then check the separate same-year clues.",
                            "For {page} ({layout}), find grid matches in the filed range before testing them against the loose dated records.",
                            "Start with the cover of {page}, then fit layout {layout} and check those years against the independent evidence. No edits.",
                        )
                    ),
                    Call("cover", page="{page}", save_as="cover"),
                    Call("fit", span="{cover.span}", layout="{layout}", save_as="grid"),
                    Call("verify", page="{page}", years="{grid.years}"),
                    Assistant(
                        (
                            "Grid matches: {grid.years}. {result.checks}. Remaining years: {result.years}.",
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
    "grid": (direct_case, _grid),
    "cover": (direct_case, _cover),
    "marks": (direct_case, _marks),
    "fit": (direct_case, _fit_grid),
    "verify": (direct_case, _verify),
}
