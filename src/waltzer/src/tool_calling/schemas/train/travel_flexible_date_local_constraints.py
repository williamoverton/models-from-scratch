"""Apply flexible arrival preferences only on corroborated local festival dates."""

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


EVE = timedelta(days=1)


def _records():
    rng = Random(621353)
    festivals = (
        ("Lantern Walk", "Ghent", 10),
        ("River Lights", "Utrecht", 7),
        ("Harvest Parade", "Nagano", 9),
        ("Kite Weekend", "Kaohsiung", 11),
        ("Open Studios", "Wellington", 4),
        ("Harbor Fair", "Halifax", 8),
    )
    plans = [
        (festival, city, date(year, month, day), eligible)
        for festival, city, month in festivals
        for year in (2027, 2028, 2029)
        for day in range(8, 25)
        for eligible in (True, False)
    ]
    trip_ids = rng.sample(range(10000, 99999), len(plans))
    issue_ids = rng.sample(range(10000, 99999), len(plans))
    trips, bulletins = {}, {}
    for (festival, city, opening, eligible), key, issue in zip(
        plans, trip_ids, issue_ids, strict=True
    ):
        calendar_state, bulletin_offset = (
            ("confirmed", 0)
            if eligible
            else rng.choice(
                (
                    ("confirmed", -2),
                    ("confirmed", 1),
                    ("confirmed", None),
                    ("tentative", 0),
                    ("unlisted", 0),
                )
            )
        )
        bulletin_open = (
            "none"
            if bulletin_offset is None
            else (opening + timedelta(days=bulletin_offset)).isoformat()
        )
        slot = f"B{issue}"
        trips[f"P{key}"] = (
            festival,
            city,
            opening.isoformat() if calendar_state != "unlisted" else "none",
            calendar_state,
            slot,
            (opening - timedelta(days=rng.choice((2, 3, 5)))).isoformat(),
            tuple(
                (opening + timedelta(days=offset)).isoformat()
                for offset in sorted(rng.sample(range(-4, 4), 3))
            ),
        )
        bulletins[slot] = bulletin_open
    return trips, bulletins


TRIPS, BULLETINS = _records()


def _calendar(trip):
    festival, city, opening, status, bulletin, *_ = TRIPS[trip]
    eve = (
        (date.fromisoformat(opening) - EVE).isoformat() if opening != "none" else "none"
    )
    return {
        "festival": festival,
        "city": city,
        "opening": opening,
        "status": status,
        "bulletin": bulletin,
        "eve": eve,
    }


def _bulletin(issue):
    return {"opening": BULLETINS[issue]}


def _preference(trip):
    return {"arrival": TRIPS[trip][-2]}


def _alternatives(trip):
    return {"dates": ", ".join(TRIPS[trip][-1])}


def _eligible(trip):
    _, _, opening, status, bulletin, *_ = TRIPS[trip]
    return status == "confirmed" and opening == BULLETINS[bulletin]


def _apply(trip, arrival):
    opening = TRIPS[trip][2]
    if (
        not _eligible(trip)
        or date.fromisoformat(arrival) != date.fromisoformat(opening) - EVE
    ):
        return {"status": "not saved", "arrival": _preference(trip)["arrival"]}
    return {"status": "saved", "arrival": arrival}


def _cases(rng, count, eligible=None):
    keys = tuple(
        trip for trip in TRIPS if eligible is None or _eligible(trip) == eligible
    )
    for trip in rng.sample(keys, count):
        yield {"trip": trip, "issue": TRIPS[trip][4]}


TRIP = Parameter(("trip", "plan"))
ISSUE = Parameter(("issue", "bulletin_ref"))
CONDITIONAL = User(
    (
        "For {trip}, set my preferred arrival to the day before the local festival opens, but only if the official date is confirmed and the city bulletin agrees. No booking.",
        "Move the arrival preference on {trip} to the local eve of the festival. Leave it alone unless the organizer confirms opening and the city bulletin has the same date.",
        "On {trip}, save the day before the festival opens as my arrival preference if the official calendar confirms opening and the city bulletin corroborates it. Don't book anything.",
    )
)
CALENDAR = Call("calendar", trip="{trip}", save_as="calendar")
EVIDENCE = (
    CONDITIONAL,
    CALENDAR,
    Call("bulletin", issue="{calendar.bulletin}", save_as="bulletin"),
)

SCHEMA = Schema(
    "travel_flexible_date_local_constraints",
    (
        Tool(
            "calendar",
            ("organizer_calendar", "festival_dates"),
            (
                "Get the official opening date, status and city bulletin link.",
                "Read local festival dates and publication status from the organizer.",
            ),
            (TRIP,),
        ),
        Tool(
            "bulletin",
            ("city_festival_bulletin", "read_city_notice"),
            (
                "Get the opening date published by the city.",
                "Read the local opening date in a city bulletin.",
            ),
            (ISSUE,),
        ),
        Tool(
            "preference",
            ("read_arrival_preference", "current_arrival_date"),
            (
                "Read the plan's saved arrival preference.",
                "Get the currently preferred local arrival day.",
            ),
            (TRIP,),
        ),
        Tool(
            "alternatives",
            ("available_arrival_days", "list_flexible_dates"),
            (
                "List available local arrival days without changing the plan.",
                "Find alternative arrival dates for the trip.",
            ),
            (TRIP,),
        ),
        Tool(
            "apply",
            ("save_arrival_preference", "set_preferred_arrival"),
            (
                "Save an arrival preference without booking travel.",
                "Set the plan's preferred local date, not its ticket.",
            ),
            (TRIP, Parameter(("arrival", "local_date"))),
        ),
    ),
    (
        Task(
            "authorized_change",
            (
                (
                    *EVIDENCE,
                    Call("apply", trip="{trip}", arrival="{calendar.eve}"),
                    Assistant(
                        (
                            "Both sources give {calendar.opening}. Arrival preference {result.status}: {result.arrival} local. No booking made.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "no_supported_change",
            (
                (
                    *EVIDENCE,
                    Assistant(
                        (
                            "Preference unchanged. Organizer: {calendar.opening} ({calendar.status}); city bulletin: {bulletin.opening}. These do not establish a confirmed shared opening date.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        Task(
            "current_preference",
            (
                (
                    User(
                        (
                            "What's my saved arrival preference on {trip}? Leave it as is.",
                            "Read back the preferred local arrival date for {trip}; no changes.",
                            "Which arrival day is currently saved on {trip}, not which day should I pick?",
                        )
                    ),
                    Call("preference", trip="{trip}"),
                    Assistant(
                        ("Your saved arrival preference is {result.arrival} local.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "candidate_dates",
            (
                (
                    User(
                        (
                            "What flexible local arrival dates are available for {trip}? Don't pick one.",
                            "List the alternative arrival days on {trip}, without setting a preference.",
                            "I'm browsing arrival options for {trip}; what local dates can I choose from?",
                        )
                    ),
                    Call("alternatives", trip="{trip}"),
                    Assistant(("Available local arrival dates: {result.dates}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "organizer_publication",
            (
                (
                    User(
                        (
                            "What opening date does the organizer list for {trip}'s festival? Is it confirmed?",
                            "Read the official festival listing for {trip}, including the opening date's status.",
                            "For {trip}, give me the organizer's local opening date and whether it's firm.",
                        )
                    ),
                    CALENDAR,
                    Assistant(
                        (
                            "{calendar.festival} in {calendar.city}: {calendar.opening} ({calendar.status}) local.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "city_publication",
            (
                (
                    User(
                        (
                            "What's the local festival opening date according to city bulletin {issue}?",
                            "Read {issue} for the city's published opening day, not the organizer's date.",
                            "I only need the date the city printed in bulletin {issue} for opening day.",
                        )
                    ),
                    Call("bulletin", issue="{issue}"),
                    Assistant(("City bulletin opening date: {result.opening} local.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "calendar": (direct_case, _calendar),
    "bulletin": (direct_case, _bulletin),
    "preference": (direct_case, _preference),
    "alternatives": (direct_case, _alternatives),
    "apply": (direct_case, _apply),
}
