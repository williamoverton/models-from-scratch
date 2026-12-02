"""Read local overnight timetable labels without changing the published service date."""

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


EXTENDED = "Each 24 clock hours advances the local civil date by one; the service date stays fixed."
SAME_DAY = "Only 00:00–23:59 is valid; those times are on the service date."
UNKNOWN = "The clock-to-date convention is not documented."


def _clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _civil(day, minutes, rule):
    offset, within_day = divmod(minutes, 1440)
    if rule == EXTENDED or (rule == SAME_DAY and offset == 0):
        return f"{day + timedelta(days=offset)} {_clock(within_day)}"
    return "unresolved"


def _catalog():
    rng = Random(52815)
    stops = (
        "Canal",
        "West Gate",
        "Exchange",
        "Cedar",
        "Shipyard",
        "Lakeside",
        "Central",
        "North Park",
    )
    edges = (
        date(2023, 12, 31),
        date(2024, 2, 28),
        date(2024, 2, 29),
        date(2025, 4, 30),
        date(2025, 12, 31),
        date(2026, 8, 31),
        date(2026, 12, 30),
        date(2026, 12, 31),
        date(2027, 1, 1),
    )
    trips, rules, archives = {}, {}, {}
    ids = (rng.sample(range(1000, 9999), 768) for _ in range(3))
    ordinary = (
        (date(2024, 3, 1) + timedelta(days=i), rng.randrange(1920)) for i in range(384)
    )
    boundary = rng.sample(range(len(edges) * 1920), 384)
    dated = [*ordinary, *((edges[i // 1920], i % 1920) for i in boundary)]
    for trip, key, receipt, (day, minutes) in zip(*ids, dated, strict=True):
        minutes += 1260  # 21:00 through 52:59, irrespective of legend.
        stop = rng.choice(stops)
        key = f"K{key}"
        rules[key] = rng.choice((EXTENDED, EXTENDED, EXTENDED, SAME_DAY, UNKNOWN))
        trip = f"T{trip}"
        trips[trip] = (day, stop, minutes, key)
        # A separately retained board can use a stale date, display a correction, or have no legible stamp.
        offset, within_day = divmod(minutes, 1440)
        correction = rng.choice((0, 0, 0, -1, 1))
        board_day = day + timedelta(days=offset + correction)
        board_minutes = (within_day + rng.choice((0, 0, 0, 0, -5, 5))) % 1440
        observed = (
            "unreadable"
            if rng.randrange(10) == 0
            else f"{board_day} {_clock(board_minutes)}"
        )
        archives[f"B{receipt}"] = (trip, observed)
    return trips, rules, archives


TRIPS, RULES, ARCHIVES = _catalog()


def _row(trip):
    day, stop, minutes, key = TRIPS[trip]
    return {
        "service_date": day.isoformat(),
        "stop": stop,
        "printed": _clock(minutes),
        "legend": key,
    }


def _legend(legend):
    return {"convention": RULES[legend]}


def _preview(trip):
    day, _, minutes, key = TRIPS[trip]
    return {
        "civil_label": _civil(day, minutes, RULES[key]),
        "service_date": day.isoformat(),
        "printed": _clock(minutes),
    }


def _archive(receipt):
    trip, observed = ARCHIVES[receipt]
    return {"trip": trip, "civil_stamp": observed}


def _service_date(trip):
    day, _, _, _ = TRIPS[trip]
    return {"calendar_key": day.isoformat(), "weekday": day.strftime("%A")}


def _cases(rng, count):
    for receipt in rng.sample(tuple(ARCHIVES), count):
        trip, observed = ARCHIVES[receipt]
        day, stop, minutes, key = TRIPS[trip]
        rule = RULES[key]
        civil = _civil(day, minutes, rule)
        if civil != "unresolved":
            answer = f"{stop}: {_clock(minutes)} is {civil} local civil time. The service date remains {day}."
        elif rule == UNKNOWN:
            answer = f"The row prints {_clock(minutes)} for service date {day}, but the missing convention prevents confirming a civil timestamp."
        else:
            answer = f"The row prints {_clock(minutes)} for service date {day}, outside the legend's 00:00–23:59 range. No supported civil conversion."
        if civil == "unresolved" or observed == "unreadable":
            check = "No usable pair of civil timestamps; no confirmation."
        elif observed == civil:
            check = "The published preview and archived board agree."
        else:
            check = (
                "The published preview and archived board disagree; no confirmation."
            )
        yield {"trip": trip, "receipt": receipt, "answer": answer, "check": check}


def _calendar_cases(rng, count):
    one_trip_per_day = {row[0]: trip for trip, row in TRIPS.items()}
    for trip in rng.sample(tuple(one_trip_per_day.values()), count):
        yield {"trip": trip}


TRIP = Parameter(("trip", "trip_ref"))
LEGEND = Parameter(("legend", "clock_key"))
RECEIPT = Parameter(("receipt", "board_ref"))
SCHEMA = Schema(
    "transit_timetable_overnight_service_date",
    (
        Tool(
            "row",
            ("read_overnight_row", "get_printed_time"),
            (
                "Read the service date, stop, printed clock and legend key.",
                "Look up the literal published trip row.",
            ),
            (TRIP,),
        ),
        Tool(
            "legend",
            ("read_clock_convention", "get_date_notation_rule"),
            (
                "Read the publisher's clock-to-date convention.",
                "Look up the handling of overnight clock labels.",
            ),
            (LEGEND,),
        ),
        Tool(
            "preview",
            ("preview_civil_label", "render_local_timestamp"),
            (
                "Preview the civil label under the published clock rule; no edits.",
                "Render a local timestamp if the published convention supports one.",
            ),
            (TRIP,),
        ),
        Tool(
            "archive",
            ("read_board_archive", "get_recorded_stamp"),
            (
                "Read the civil stamp independently retained on a rider board.",
                "Look up the archived board stamp and linked trip.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "service",
            ("read_service_day_key", "get_operating_calendar_date"),
            (
                "Read the service date used for calendar lookup, not the civil arrival date.",
                "Show the calendar key and weekday assigned to a trip.",
            ),
            (TRIP,),
        ),
    ),
    (
        Task(
            "interpret_time",
            (
                (
                    User(
                        (
                            "On what local civil date and time is {trip} scheduled to arrive, and what's its service date?",
                            "Interpret the printed clock for {trip}. Keep the civil timestamp separate from the service date.",
                            "For {trip}, can I turn the published time into a local date and time? Which date owns the service?",
                        )
                    ),
                    Call("row", trip="{trip}", save_as="row"),
                    Call("legend", legend="{row.legend}"),
                    Assistant(("{answer}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_row",
            (
                (
                    User(
                        (
                            "Quote the stop and time exactly as printed on {trip}, with the service date. No conversion.",
                            "Read the source fields on {trip}; don't normalize the clock label.",
                            "Give me the literal dated timetable entry for {trip}, including its stop.",
                        )
                    ),
                    Call("row", trip="{trip}"),
                    Assistant(
                        (
                            "{result.stop}: {result.printed} as printed; service date {result.service_date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_label",
            (
                (
                    User(
                        (
                            "Preview the rider-facing civil label for {trip} without changing the timetable.",
                            "What local date and time would the unsaved display for {trip} show?",
                            "Give me a read-only civil timestamp rendering for {trip} if the convention permits it.",
                        )
                    ),
                    Call("preview", trip="{trip}"),
                    Assistant(
                        (
                            "Civil-label preview: {result.civil_label}. Service date: {result.service_date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_board",
            (
                (
                    User(
                        (
                            "Does board archive {receipt} corroborate the published civil label for its trip?",
                            "Check the recorded rider-board stamp in {receipt} against a fresh source rendering.",
                            "Compare the independent archived timestamp {receipt} with its trip's civil-label preview.",
                        )
                    ),
                    Call("archive", receipt="{receipt}", save_as="board"),
                    Call("preview", trip="{board.trip}"),
                    Assistant(
                        (
                            "Board: {board.civil_stamp}; source preview: {result.civil_label}. {check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "calendar_key",
            (
                (
                    User(
                        (
                            "What calendar date and weekday should I use to look up service for {trip}? Not the civil timestamp.",
                            "Give me the operating-calendar key for {trip}, even if the printed time rolls over.",
                            "Which service day owns {trip}? I only need the lookup date and weekday.",
                        )
                    ),
                    Call("service", trip="{trip}"),
                    Assistant(
                        ("Service lookup: {result.calendar_key} ({result.weekday}).",)
                    ),
                ),
            ),
            _calendar_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "row": (direct_case, _row),
    "legend": (direct_case, _legend),
    "preview": (direct_case, _preview),
    "archive": (direct_case, _archive),
    "service": (direct_case, _service_date),
}
