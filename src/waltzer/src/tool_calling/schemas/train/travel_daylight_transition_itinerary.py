"""Interpret local itinerary times with IANA timezone rules, not a default fold."""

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


def _possibilities(local, zone):
    naive = datetime.fromisoformat(local)
    tz = ZoneInfo(zone)
    candidates = []
    for fold in (0, 1):
        wall = naive.replace(tzinfo=tz, fold=fold)
        utc = wall.astimezone(timezone.utc)
        restored = utc.astimezone(tz)
        if restored.replace(tzinfo=None) == naive and restored.fold == fold:
            candidates.append((fold, wall.isoformat(timespec="minutes")[-6:], utc))
    return candidates


def _utc_text(instant):
    return (
        instant.astimezone(timezone.utc)
        .isoformat(timespec="minutes")
        .replace("+00:00", "Z")
    )


def _records():
    rng = Random(92540)
    transitions = (
        ("America/New_York", "2026-03-08T02", "2026-11-01T01"),
        ("Europe/Paris", "2026-03-29T02", "2026-10-25T02"),
        ("Australia/Lord_Howe", "2026-10-04T02", "2026-04-05T01"),
        ("America/Los_Angeles", "2026-03-08T02", "2026-11-01T01"),
        ("Europe/London", "2026-03-29T01", "2026-10-25T01"),
        ("America/New_York", "2027-03-14T02", "2027-11-07T01"),
        ("Europe/Paris", "2027-03-28T02", "2027-10-31T02"),
        ("Australia/Lord_Howe", "2027-10-03T02", "2027-04-04T01"),
        ("America/Los_Angeles", "2027-03-14T02", "2027-11-07T01"),
        ("Europe/London", "2027-03-28T01", "2027-10-31T01"),
    )
    walls = []
    boundary_probes = set()
    for zone, spring, autumn in transitions:
        for transition in (spring, autumn):
            hour = datetime.fromisoformat(transition)
            for minute in (
                0,
                5,
                10,
                15,
                20,
                25,
                28,
                29,
                30,
                31,
                35,
                40,
                45,
                50,
                55,
                59,
            ):
                wall = hour.replace(minute=minute)
                ordinary = wall + timedelta(weeks=rng.choice((-2, -1, 1, 2)))
                transition_wall = (wall.isoformat(timespec="minutes"), zone)
                walls.extend(
                    (transition_wall, (ordinary.isoformat(timespec="minutes"), zone))
                )
                if zone == "Australia/Lord_Howe" and minute in (29, 30):
                    boundary_probes.add(transition_wall)
            for hours in (-1, 1):
                ordinary_hour = hour + timedelta(hours=hours, minutes=rng.randrange(60))
                walls.append((ordinary_hour.isoformat(timespec="minutes"), zone))

    size = len(walls)
    itineraries = rng.sample(range(10000, 99999), size)
    logs = rng.sample(range(10000, 99999), size)
    bookings, dispatch = {}, {}
    for (local, zone), key, launch in zip(walls, itineraries, logs, strict=True):
        candidates = _possibilities(local, zone)
        offset = "none"
        if candidates:
            _, published_offset, instant = rng.choice(candidates)
            if rng.random() < 0.75:
                offset = published_offset
            if rng.random() < 0.33:
                other = [value for _, _, value in candidates if value != instant]
                instant = other[0] if other else instant + timedelta(minutes=45)
        else:
            later = datetime.fromisoformat(local) + timedelta(hours=2)
            instant = later.replace(tzinfo=ZoneInfo(zone))
        log = f"D{launch}"
        bookings[f"I{key}"] = (local, zone, offset, log)
        dispatch[log] = _utc_text(instant)
    return bookings, dispatch, boundary_probes


BOOKINGS, DISPATCH, BOUNDARY_PROBES = _records()


def _booking(itinerary):
    local, zone, offset, log = BOOKINGS[itinerary]
    return {"wall": local, "zone": zone, "offset": offset, "log": log}


def _dispatch(log):
    return {"utc": DISPATCH[log]}


def _classify(wall, zone):
    candidates = _possibilities(wall, zone)
    if not candidates:
        return {"finding": "that wall time is skipped; ask for a different time"}
    options = "; ".join(
        f"fold {fold} ({offset}) = {_utc_text(utc)}" for fold, offset, utc in candidates
    )
    return {
        "finding": ("repeated time: " if len(candidates) == 2 else "unique time: ")
        + options
    }


def _view(instant, zone):
    local = datetime.fromisoformat(instant).astimezone(ZoneInfo(zone))
    return {"wall": local.isoformat(timespec="minutes"), "fold": str(local.fold)}


def _compare(itinerary, log):
    local, zone, offset, linked_log = BOOKINGS[itinerary]
    if log != linked_log:
        return {"finding": "the dispatch record belongs to a different itinerary"}
    candidates = _possibilities(local, zone)
    if not candidates:
        return {
            "finding": "the itinerary wall time does not exist in this zone; ask for a corrected itinerary"
        }
    if len(candidates) == 2 and offset == "none":
        if all(_utc_text(utc) != DISPATCH[log] for _, _, utc in candidates):
            return {
                "finding": "dispatch matches neither occurrence of the booked wall time"
            }
        return {
            "finding": "dispatch gives one instant, but the itinerary does not specify which occurrence was booked"
        }
    matches = [
        candidate for candidate in candidates if offset in ("none", candidate[1])
    ]
    if not matches:
        return {"finding": "the published offset does not match the zone rules"}
    fold, expected_offset, utc = matches[0]
    if _utc_text(utc) != DISPATCH[log]:
        return {
            "finding": f"the itinerary selects fold {fold} ({expected_offset}), but dispatch reports {DISPATCH[log]}"
        }
    return {
        "finding": f"dispatch agrees with fold {fold} ({expected_offset}), at {_utc_text(utc)}"
    }


def _cases(rng, count):
    for itinerary in rng.sample(tuple(BOOKINGS), count):
        _, _, _, log = BOOKINGS[itinerary]
        yield {"itinerary": itinerary, "log": log}


def _wall_cases(rng, count):
    probes, other = [], []
    for wall, zone, _, _ in BOOKINGS.values():
        pair = (wall, zone)
        (probes if pair in BOUNDARY_PROBES else other).append(pair)
    probe_count = min(count, len(probes))
    selected = rng.sample(probes, probe_count) + rng.sample(other, count - probe_count)
    rng.shuffle(selected)
    for wall, zone in selected:
        yield {"wall": wall, "zone": zone}


def _instant_cases(rng, count):
    inputs = tuple(
        dict.fromkeys((DISPATCH[log], zone) for _, zone, _, log in BOOKINGS.values())
    )
    for instant, zone in rng.sample(inputs, count):
        yield {"instant": instant, "zone": zone}


ITINERARY = Parameter(("itinerary", "booking"))
LOG = Parameter(("log", "dispatch_ref"))
WALL = Parameter(("wall", "local_time"))
ZONE = Parameter(("zone", "iana_zone"))
BOOKING = Call("booking", itinerary="{itinerary}", save_as="booking")

SCHEMA = Schema(
    "travel_daylight_transition_itinerary",
    (
        Tool(
            "booking",
            ("itinerary_clock", "booking_times"),
            (
                "Read the booking's wall time and published offset.",
                "Get the reserved local time and dispatch reference.",
            ),
            (ITINERARY,),
        ),
        Tool(
            "dispatch",
            ("dispatch_time", "read_departure_log"),
            (
                "Read dispatch's recorded UTC departure.",
                "Get the UTC instant from dispatch.",
            ),
            (LOG,),
        ),
        Tool(
            "classify",
            ("wall_time_options", "clock_transition"),
            (
                "Find valid instants for a local wall time.",
                "Detect skipped and repeated local times and list folds.",
            ),
            (WALL, ZONE),
        ),
        Tool(
            "view",
            ("localize_departure", "utc_to_wall"),
            (
                "Convert a UTC instant to local time and fold.",
                "Show the local occurrence and offset for UTC.",
            ),
            (Parameter(("instant", "utc_time")), ZONE),
        ),
        Tool(
            "compare",
            ("verify_departure", "compare_booking_log"),
            (
                "Compare linked booking and dispatch records using zone rules.",
                "Check whether the booked occurrence matches dispatch.",
            ),
            (ITINERARY, LOG),
        ),
    ),
    (
        Task(
            "booked_occurrence",
            (
                (
                    User(
                        (
                            "Verify the booked departure on {itinerary} against its dispatch log. Flag any ambiguity.",
                            "Does dispatch agree with the occurrence reserved on {itinerary}? Don't assume a fold.",
                            "Cross-check {itinerary}'s local departure with dispatch, including any clock change.",
                        )
                    ),
                    BOOKING,
                    Call("compare", itinerary="{itinerary}", log="{booking.log}"),
                    Assistant(("Departure check: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "wall_time_validity",
            (
                (
                    User(
                        (
                            "Can a train leave at {wall} in {zone}? Give both folds and offsets if it repeats.",
                            "Check {wall} in {zone} for a clock change. List every valid UTC occurrence and offset.",
                            "Is {wall} in {zone} unique, repeated or skipped? Don't choose an occurrence for me.",
                        )
                    ),
                    Call("classify", wall="{wall}", zone="{zone}"),
                    Assistant(("Zone rules: {result.finding}.",)),
                ),
            ),
            _wall_cases,
        ),
        Task(
            "display_instant",
            (
                (
                    User(
                        (
                            "Display {instant} in {zone}, with its offset and fold.",
                            "What does the local clock in {zone} show at {instant}, and which fold is that?",
                            "Localize {instant} to {zone} without dropping the offset or fold.",
                        )
                    ),
                    Call("view", instant="{instant}", zone="{zone}"),
                    Assistant(("{result.wall}, fold {result.fold}.",)),
                ),
            ),
            _instant_cases,
        ),
        Task(
            "booking_as_published",
            (
                (
                    User(
                        (
                            "Read the published departure on {itinerary}; is there an offset printed?",
                            "For {itinerary}, give me the wall time, zone and offset as booked.",
                            "What does {itinerary} say the departure clock and offset are? Don't use dispatch.",
                        )
                    ),
                    BOOKING,
                    Assistant(
                        (
                            "Booked: {booking.wall} in {booking.zone}; published offset: {booking.offset}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dispatch_as_logged",
            (
                (
                    User(
                        (
                            "What's the UTC departure in dispatch log {log}?",
                            "Look up {log} in dispatch and give the original UTC timestamp only.",
                            "Read the departure instant directly from dispatch record {log}.",
                        )
                    ),
                    Call("dispatch", log="{log}"),
                    Assistant(("Dispatch recorded {result.utc}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "booking": (direct_case, _booking),
    "dispatch": (direct_case, _dispatch),
    "classify": (direct_case, _classify),
    "view": (direct_case, _view),
    "compare": (direct_case, _compare),
}
