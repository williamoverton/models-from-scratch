"""Join archive labels by service date without confusing station and trip identity."""

from datetime import date, timedelta
from itertools import product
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


def _catalog():
    rng = Random(200665)
    names = [
        f"{area} {site}"
        for area, site in product(
            (
                "Alder",
                "Birch",
                "Cedar",
                "Dale",
                "Elm",
                "Fir",
                "Grove",
                "Hazel",
                "Ivy",
                "Juniper",
                "King",
                "Linden",
            ),
            (
                "Arch",
                "Bridge",
                "Court",
                "Depot",
                "Ferry",
                "Gate",
                "Hill",
                "Lane",
                "Market",
                "Park",
                "Quay",
                "Row",
                "Square",
                "Terrace",
                "Walk",
                "Yard",
            ),
        )
    ]
    rng.shuffle(names)
    # Each label pair has two station IDs and at most thirteen date triples.
    keys = iter(rng.sample(range(1000, 10000), len(names) // 2 * (2 + 13 * 3)))
    aliases, packets, trips, surveys = {}, {}, {}, {}
    for left, right in zip(names[::2], names[1::2]):
        old, other = f"S{next(keys)}", f"S{next(keys)}"
        year = rng.randint(2018, 2025)
        first = f"{year}-01-01"
        rename = f"{year}-{rng.randint(3, 6):02d}-01"
        end = f"{year}-{rng.randint(7, 10):02d}-01"
        reuse = f"{year}-{rng.randint(5, 11):02d}-01"
        stop = f"{year + 1}-01-01"
        aliases[left] = ((old, first, end), (other, reuse, stop))
        aliases[right] = ((old, rename, stop),)
        # Survey readings follow sign changes, which can lag catalog effective dates.
        field_cutovers = [
            when[:-2] + rng.choice(("01", "09", "18")) for when in (end, reuse, rename)
        ]
        field_end, field_reuse, field_rename = field_cutovers
        sign_history = {
            left: ((old, first, field_end), (other, field_reuse, stop)),
            right: ((old, field_rename, stop),),
        }
        days = {
            f"{year}-{month:02d}-{rng.randint(4, 27):02d}"
            for month in rng.sample(range(1, 13), 7)
        }
        for cutover in (rename, end, reuse):
            days.add(cutover)
            days.add((date.fromisoformat(cutover) - timedelta(days=1)).isoformat())
        for day in sorted(days):
            packet, one, two = (str(next(keys)) for _ in range(3))
            trips[one] = (day, left)
            trips[two] = (day, right)
            primary, secondary = rng.choice(
                ((one, one), (one, two), (one, None), (None, two), (None, None))
            )
            packets[packet] = (day, left, right, primary, secondary, one, two)
            for label in (left, right):
                code_set = _on_day(sign_history[label], day)
                seen = rng.choice((code_set, code_set, code_set, code_set, ()))
                surveys[label, day] = seen
    return aliases, packets, trips, surveys


def _on_day(history, day):
    return tuple(sorted(code for code, start, stop in history if start <= day < stop))


ALIASES, PACKETS, TRIPS, SURVEYS = _catalog()


def _codes(codes):
    return "/".join(codes) or "none recorded"


def _pair(packet):
    day, left, right, first, second, _, _ = PACKETS[packet]
    return {
        "day": day,
        "a_label": left,
        "b_label": right,
        "a_id": first or "missing",
        "b_id": second or "missing",
    }


def _dated(label, day):
    return {"stations": _codes(_on_day(ALIASES[label], day))}


def _history(label):
    return {
        "intervals": "; ".join(
            f"{code} {start} to before {stop}" for code, start, stop in ALIASES[label]
        )
    }


def _trip(trip):
    day, label = TRIPS[trip]
    return {"service_day": day, "printed_label": label}


def _survey(label, day):
    return {"stations": _codes(SURVEYS[label, day])}


def _conclusion(day, left, right, first, second):
    a, b = (_on_day(ALIASES[label], day) for label in (left, right))
    overlap = sorted(set(a).intersection(b))
    if not a or not b:
        station = "Station evidence is incomplete."
    elif not overlap:
        station = "Dated station sets are disjoint."
    elif len(a) == len(b) == 1:
        station = f"Both dated labels map to {a[0]}."
    else:
        station = f"Possible station overlap at {_codes(overlap)}; not unique."
    if first is None or second is None:
        identity = "Missing exact ID: same trip isn't established."
    elif first != second:
        identity = f"Exact IDs {first} and {second} are different trips regardless of the names."
    elif a and b and not overlap:
        identity = f"Both print trip {first}, but the station evidence conflicts."
    else:
        identity = f"Both print the same exact trip ID {first}."
    return f"{station} {identity}"


def _cases(rng, count):
    packets = tuple(PACKETS)
    for _ in range(count):
        packet = rng.choice(packets)
        day, left, right, first, second, one, two = PACKETS[packet]
        label = rng.choice((left, right))
        yield {
            "packet": packet,
            "label": label,
            "day": day,
            "trip": rng.choice((one, two)),
            "conclusion": _conclusion(day, left, right, first, second),
            "agreement": (
                "The records agree."
                if _on_day(ALIASES[label], day) == SURVEYS[label, day]
                else "The records disagree; neither was changed."
            ),
        }


LABEL = Parameter(("label", "printed_name"))
DAY = Parameter(("day", "service_date"))

SCHEMA = Schema(
    id="bike_share_trip_station_alias_history_join",
    tools=(
        Tool(
            "pair",
            ("read_trip_archive_pair", "read_bike_record_packet"),
            (
                "Read two archived trip labels and exact trip IDs for one service day.",
                "Fetch the archive pair, preserving missing trip IDs.",
            ),
            (Parameter(("packet", "archive_pair")),),
        ),
        Tool(
            "dated",
            ("resolve_archived_station_name", "dated_bike_alias_lookup"),
            (
                "Read all catalog station IDs for a label on a service date.",
                "Find active alias intervals by name and day; retain ambiguity.",
            ),
            (LABEL, DAY),
        ),
        Tool(
            "history",
            ("read_station_alias_timeline", "archive_label_history"),
            (
                "Read complete station-code intervals for a label without resolving a date.",
                "Fetch the name's full dated alias history.",
            ),
            (LABEL,),
        ),
        Tool(
            "trip",
            ("lookup_exact_trip_id", "read_exact_archive_ride"),
            (
                "Read one record by exact operator-wide trip ID.",
                "Fetch a ride's archived service date and printed station label by ID.",
            ),
            (Parameter(("trip", "exact_trip_id")),),
        ),
        Tool(
            "survey",
            ("read_station_sign_survey", "independent_station_label_register"),
            (
                "Read the independent dated sign survey's station IDs for a label.",
                "Read field survey associations on that date, not alias catalog mappings.",
            ),
            (LABEL, DAY),
        ),
    ),
    tasks=(
        Task(
            "compare_archives",
            (
                (
                    User(
                        (
                            "Compare the records in packet {packet}. Check the dated names for station overlap and independently compare exact trip IDs.",
                            "Do archive pair {packet}'s station labels line up for the recorded day, and do the IDs actually support the same trip?",
                            "For {packet}, join the archived names as of the service date. Report station overlap separately from what the exact trip IDs establish.",
                        )
                    ),
                    Call("pair", packet="{packet}", save_as="pair"),
                    Call(
                        "dated",
                        label="{pair.a_label}",
                        day="{pair.day}",
                        save_as="first",
                    ),
                    Call(
                        "dated",
                        label="{pair.b_label}",
                        day="{pair.day}",
                        save_as="second",
                    ),
                    Assistant(("{conclusion}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "resolve_dated_name",
            (
                (
                    User(
                        (
                            "Which station IDs are cataloged as '{label}' on {day}? Keep multiple hits if any.",
                            "Find the archived alias mapping for '{label}' on {day}, not its current name.",
                            "For service date {day}, look up the station codes active under '{label}' in the alias catalog.",
                        )
                    ),
                    Call("dated", label="{label}", day="{day}"),
                    Assistant(("Catalog on {day}: {result.stations}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exact_trip",
            (
                (
                    User(
                        (
                            "Look up exact trip ID {trip}. Give its service date and station label as recorded.",
                            "Read the archive entry for trip {trip} by ID, without resolving the printed label.",
                            "For operator trip {trip}, what day and name are on the archived record?",
                        )
                    ),
                    Call("trip", trip="{trip}"),
                    Assistant(
                        ("{result.service_day}: '{result.printed_label}' as printed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_dated_mapping",
            (
                (
                    User(
                        (
                            "Does the dated sign survey for '{label}' on {day} corroborate the alias catalog? Compare the station IDs.",
                            "Check the catalog lookup for '{label}' on {day} against the independent field register.",
                            "Compare the stations recorded for '{label}' on {day} in the sign survey and archive mapping; don't choose a winner.",
                        )
                    ),
                    Call("survey", label="{label}", day="{day}", save_as="field"),
                    Call("dated", label="{label}", day="{day}"),
                    Assistant(
                        (
                            "Survey: {field.stations}. Catalog: {result.stations}. {agreement}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_history_without_date",
            (
                (
                    User(
                        (
                            "I might ask to link an old note labeled '{label}', but I don't know the date yet. Show its alias history only.",
                            "No service date for this '{label}' reference. Read its timeline, but don't select or attach a station.",
                            "Before I decide what to link '{label}' to, list its dated codes. I don't know when the note was written.",
                        )
                    ),
                    Call("history", label="{label}"),
                    Assistant(
                        (
                            "{result.intervals}. No station selected or linked without a date.",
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
    "pair": (direct_case, _pair),
    "dated": (direct_case, _dated),
    "history": (direct_case, _history),
    "trip": (direct_case, _trip),
    "survey": (direct_case, _survey),
}
