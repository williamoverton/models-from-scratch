"""Reconcile date-line and overnight travel dates without inventing evidence."""

from datetime import datetime, timedelta, timezone
from random import Random
from zoneinfo import ZoneInfo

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


def _records():
    rng = Random(54162)
    routes = (
        ("HNL–NRT", "Pacific/Honolulu", "Asia/Tokyo", (11, 14), 9 * 60),
        ("NRT–HNL", "Asia/Tokyo", "Pacific/Honolulu", (9, 20), 7 * 60),
        ("AKL–LAX", "Pacific/Auckland", "America/Los_Angeles", (13, 21), 12 * 60),
        ("LAX–AKL", "America/Los_Angeles", "Pacific/Auckland", (9, 22), 13 * 60),
        ("SFO–JFK", "America/Los_Angeles", "America/New_York", (15, 20, 22), 330),
        ("JFK–LHR", "America/New_York", "Europe/London", (17, 20, 23), 7 * 60),
        ("LHR–DEL", "Europe/London", "Asia/Kolkata", (10, 17, 21), 510),
        ("DEL–KTM", "Asia/Kolkata", "Asia/Kathmandu", (8, 21, 22), 105),
        ("SYD–ADL", "Australia/Sydney", "Australia/Adelaide", (8, 21, 22), 130),
        ("DOH–PER", "Asia/Qatar", "Australia/Perth", (8, 14, 23), 11 * 60),
    )
    states = ("agree", "agree", "ticket_undated", "no_ops", "conflict", "undated_both")
    cases_per_route = 120
    keys = iter(rng.sample(range(10000, 99999), len(routes) * cases_per_route))
    result = {}
    for route, origin, destination, hours, duration in routes:
        start = datetime(2026, 1, 1, tzinfo=ZoneInfo(origin))
        destination_zone = ZoneInfo(destination)
        slots_per_day = len(hours) * 60
        slots = rng.sample(range(730 * slots_per_day), cases_per_route)
        for index, slot in enumerate(slots):
            day, slot_in_day = divmod(slot, slots_per_day)
            hour_index, minute = divmod(slot_in_day, 60)
            depart = start + timedelta(
                days=day, hours=hours[hour_index], minutes=minute
            )
            utc = depart.astimezone(timezone.utc) + timedelta(minutes=duration)
            local = utc.astimezone(destination_zone)
            state = states[index % len(states)]
            printed = local.date()
            if state == "conflict":
                shift = timedelta(days=rng.choice((-1, 1)))
                if rng.choice((False, True)):
                    utc += shift
                else:
                    printed += shift
            result[f"R{next(keys)}"] = (
                route,
                depart.isoformat(timespec="minutes"),
                destination,
                local.strftime("%H:%M"),
                "none"
                if state in ("ticket_undated", "undated_both")
                else printed.isoformat(),
                "none"
                if state in ("no_ops", "undated_both")
                else utc.replace(tzinfo=None).isoformat(timespec="minutes"),
            )
    return result


RECORDS = _records()


def _ticket(trip):
    _, depart, zone, clock, ticket_date, _ = RECORDS[trip]
    return {"depart": depart, "zone": zone, "clock": clock, "date": ticket_date}


def _operations(trip):
    return {"utc": RECORDS[trip][-1]}


def _local_time(utc, zone):
    local = (
        datetime.fromisoformat(utc)
        .replace(tzinfo=timezone.utc)
        .astimezone(ZoneInfo(zone))
    )
    return {"local": local.isoformat(timespec="minutes")}


def _reconcile(ticket_date, utc, zone):
    if utc == "none":
        if ticket_date == "none":
            return {"finding": "neither source supplies a dated arrival"}
        return {
            "finding": f"the ticket lists {ticket_date}, but operations has no dated arrival to verify it"
        }
    observed = _local_time(utc, zone)["local"][:10]
    if ticket_date == "none":
        return {
            "finding": f"operations gives {observed} locally, but the ticket does not supply a date to verify"
        }
    if observed != ticket_date:
        return {
            "finding": f"ticket says {ticket_date}; operations gives {observed} locally. Neither is confirmed"
        }
    return {
        "finding": f"both records support {observed} as the destination-local arrival date"
    }


def _route(trip):
    route, _, zone, *_ = RECORDS[trip]
    return {"route": route, "zone": zone}


def _cases(rng, count):
    for trip in rng.sample(tuple(RECORDS), count):
        yield {"trip": trip}


def _conversion_cases(rng, count):
    inputs = tuple(
        dict.fromkeys(
            (utc, zone) for _, _, zone, _, _, utc in RECORDS.values() if utc != "none"
        )
    )
    for utc, zone in rng.sample(inputs, count):
        yield {"utc": utc, "zone": zone}


TRIP = Parameter(("trip", "record"))
DATE = Parameter(("ticket_date", "printed_date"))
UTC = Parameter(("utc", "arrival_utc"))
ZONE = Parameter(("zone", "destination_zone"))
TICKET = Call("ticket", trip="{trip}", save_as="ticket")
OPS = Call("operations", trip="{trip}", save_as="ops")

SCHEMA = Schema(
    "travel_overnight_date_disambiguation",
    (
        Tool(
            "ticket",
            ("read_ticket", "ticket_fields"),
            ("Read printed times and dates.", "Get the ticket's travel fields."),
            (TRIP,),
        ),
        Tool(
            "operations",
            ("read_ops", "arrival_log"),
            (
                "Read the operations arrival in UTC.",
                "Get the independent UTC arrival record.",
            ),
            (TRIP,),
        ),
        Tool(
            "local_time",
            ("utc_to_local", "destination_time"),
            (
                "Convert a supplied UTC instant to a local zone.",
                "Show local date and time for a UTC instant.",
            ),
            (UTC, ZONE),
        ),
        Tool(
            "reconcile",
            ("compare_arrival_dates", "check_ticket_date"),
            (
                "Compare printed date and UTC arrival in the destination zone.",
                "Check dated ticket and operations evidence for agreement.",
            ),
            (DATE, UTC, ZONE),
        ),
        Tool(
            "route",
            ("route_zones", "trip_endpoints"),
            (
                "Get filed route and destination zone.",
                "Look up endpoints and the arrival timezone.",
            ),
            (TRIP,),
        ),
    ),
    (
        Task(
            "verified_arrival",
            (
                (
                    User(
                        (
                            "For {trip}, verify the arrival date on the ticket against operations in local time. No guessing.",
                            "Which local day does {trip} land? I need the ticket date backed by the ops record.",
                            "Reconcile the ticket and operations arrival dates for {trip}; flag missing or conflicting evidence.",
                        )
                    ),
                    TICKET,
                    OPS,
                    Call(
                        "reconcile",
                        ticket_date="{ticket.date}",
                        utc="{ops.utc}",
                        zone="{ticket.zone}",
                    ),
                    Assistant(("Arrival check: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_schedule",
            (
                (
                    User(
                        (
                            "What's printed on ticket {trip} for departure and arrival? Don't fill in missing dates.",
                            "Read ticket {trip} as issued, including the arrival date field.",
                            "Pull only the dates and clocks shown on {trip}. Leave any absent date unfilled.",
                        )
                    ),
                    TICKET,
                    Assistant(
                        (
                            "Departure: {ticket.depart}. Arrival: {ticket.clock} ({ticket.zone}); printed date: {ticket.date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "operations_record",
            (
                (
                    User(
                        (
                            "What UTC arrival did operations record for {trip}?",
                            "Look in operations for the UTC arrival on {trip}, not the ticket.",
                            "I need the recorded arrival instant for {trip} in UTC only.",
                        )
                    ),
                    OPS,
                    Assistant(("Recorded UTC arrival: {ops.utc}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "convert_instant",
            (
                (
                    User(
                        (
                            "What is {utc} UTC in {zone}? Give the local date too.",
                            "Convert {utc} UTC to {zone}, including the calendar day.",
                            "For a pickup in {zone}, what local timestamp corresponds to {utc} UTC?",
                        )
                    ),
                    Call("local_time", utc="{utc}", zone="{zone}"),
                    Assistant(("Local timestamp: {result.local}.",)),
                ),
            ),
            _conversion_cases,
        ),
        Task(
            "route_identity",
            (
                (
                    User(
                        (
                            "What route and destination timezone are filed for {trip}?",
                            "Tell me the endpoints and arrival zone on {trip}, no timings.",
                            "For {trip} I only need its filed route and destination timezone.",
                        )
                    ),
                    Call("route", trip="{trip}"),
                    Assistant(("{result.route}; destination zone: {result.zone}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "ticket": (direct_case, _ticket),
    "operations": (direct_case, _operations),
    "local_time": (direct_case, _local_time),
    "reconcile": (direct_case, _reconcile),
    "route": (direct_case, _route),
}
