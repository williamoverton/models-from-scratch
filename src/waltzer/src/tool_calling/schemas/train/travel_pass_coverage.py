from datetime import datetime, timedelta

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


COVERAGE = {"local": ("A",), "regional": ("A", "B"), "network": ("A", "B", "C", "D")}


def cases(rng, count):
    for _ in range(count):
        yield {
            "pass_type": rng.choice(tuple(COVERAGE)),
            "zone": rng.choice(("A", "B", "C", "D")),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


EXTENSION_PRICES = {
    ("local", "B"): 2.50,
    ("local", "C"): 4.00,
    ("regional", "C"): 2.75,
    ("regional", "D"): 5.00,
}
PASS_PRICES = {"local": 18, "regional": 29, "network": 43}
BOUNDARY_STOPS = {
    "A": ("Canal Bridge", "Clock Tower"),
    "B": ("Clock Tower", "Kiln Lane", "Dana Square"),
    "C": ("Dana Square", "East Mill"),
    "D": ("East Mill", "Fen Edge"),
}


def extension_cases(rng, count):
    for _ in range(count):
        pass_type, zone = rng.choice(tuple(EXTENSION_PRICES))
        yield {"pass_type": pass_type, "zone": zone}


def pass_price_cases(rng, count):
    for _ in range(count):
        yield {"pass_type": rng.choice(tuple(PASS_PRICES))}


def expiry_cases(rng, count):
    for _ in range(count):
        expiry = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 24 * 60))
        checked = expiry + timedelta(
            minutes=rng.choice((-rng.randint(1, 120), 0, rng.randint(1, 120)))
        )
        yield {
            "expires_at": expiry.isoformat(timespec="minutes"),
            "checked_at": checked.isoformat(timespec="minutes"),
        }


def boundary_cases(rng, count):
    for _ in range(count):
        yield {"zone": rng.choice(tuple(BOUNDARY_STOPS))}


def resolve_quote_zone_extension(pass_type, zone):
    return f"${EXTENSION_PRICES[pass_type, zone]:.2f}"


def resolve_lookup_transit_pass_price(pass_type):
    return f"${PASS_PRICES[pass_type]:.2f}"


def resolve_check_transit_pass_expiry(expires_at, checked_at):
    return (
        "expired"
        if datetime.fromisoformat(checked_at) >= datetime.fromisoformat(expires_at)
        else "still valid"
    )


def resolve_find_zone_boundary_stops(zone):
    return ", ".join(BOUNDARY_STOPS[zone])


SCHEMA = Schema(
    id="travel_pass_coverage",
    tools=(
        Tool(
            id="travel_pass_coverage",
            names=(
                "check_pass_zone",
                "pass_coverage",
                "check_zone_coverage",
                "determine_pass_coverage",
                "lookup_pass_zone",
                "check_transit_pass_zone",
                "verify_pass_coverage",
                "assess_pass_zone",
                "get_pass_zone_coverage",
                "evaluate_pass_coverage",
            ),
            descriptions=(
                "Check whether a sample pass type covers a transit zone.",
                "Determine zone coverage for a sample transit pass.",
                "Check a zone against the sample pass coverage.",
                "Report whether the named sample pass includes the given zone.",
                "Look up coverage of a zone by a sample pass type.",
                "Evaluate whether a sample transit pass covers a specified zone.",
                "Determine if a zone is included with a sample pass.",
                "Compare a sample pass type with a transit zone.",
                "Return the sample pass coverage status for a zone.",
                "Check the given zone against the sample transit pass.",
            ),
            parameters=(
                Parameter(names=("pass_type", "pass_name")),
                Parameter(names=("zone", "travel_zone")),
            ),
        ),
        Tool(
            id="lookup_transit_pass_price",
            names=("lookup_transit_pass_price",),
            descriptions=(
                "Return the listed price of a pass product without checking its zones.",
            ),
            parameters=(Parameter(("pass_type",)),),
        ),
        Tool(
            id="check_transit_pass_expiry",
            names=("check_transit_pass_expiry",),
            descriptions=(
                "Report whether a dated pass has expired at a specified time.",
            ),
            parameters=(Parameter(("expires_at",)), Parameter(("checked_at",))),
        ),
        Tool(
            id="find_zone_boundary_stops",
            names=("find_zone_boundary_stops",),
            descriptions=("List stops on the boundary of a specified transit zone.",),
            parameters=(Parameter(("zone",)),),
        ),
        Tool(
            id="quote_zone_extension",
            names=("quote_zone_extension",),
            descriptions=(
                "Estimate the surcharge to extend an existing pass by one zone.",
            ),
            parameters=(Parameter(("pass_type",)), Parameter(("zone",))),
        ),
    ),
    tasks=(
        Task(
            id="coverage",
            traces=(
                (
                    User(
                        (
                            "Does the sample {pass_type} pass cover zone {zone}?",
                            "Check whether zone {zone} is included in the sample {pass_type} transit pass.",
                            "In the sample system, is zone {zone} covered by a {pass_type} pass?",
                            "Determine whether the sample {pass_type} pass includes zone {zone}.",
                            "For zone {zone}, check coverage under the sample {pass_type} transit pass.",
                            "Would the sample {pass_type} pass cover travel in zone {zone}?",
                            "Look up whether zone {zone} falls within the sample {pass_type} pass coverage.",
                            "Does zone {zone} belong to the zones covered by the sample {pass_type} pass?",
                            "Assess the sample {pass_type} pass against zone {zone}. Is it covered?",
                            "Check the sample coverage of zone {zone} for pass type {pass_type}.",
                            "Is a sample {pass_type} transit pass valid for zone {zone}?",
                            "Report whether the sample {pass_type} pass covers the specified zone {zone}.",
                        )
                    ),
                    Call("travel_pass_coverage"),
                    Assistant(("{result}", "Sample coverage result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="quote_zone_extension",
            traces=(
                (
                    User(
                        (
                            "What is the extra charge to add only zone {zone} to my sample {pass_type} pass?",
                            "Quote the sample surcharge to extend a {pass_type} pass to include the uncovered zone {zone}.",
                        )
                    ),
                    Call("quote_zone_extension"),
                    Assistant(
                        (
                            "The single-zone surcharge is {result}.",
                            "Sample extension price: {result}.",
                        )
                    ),
                ),
            ),
            cases=extension_cases,
        ),
        Task(
            id="lookup_transit_pass_price",
            traces=(
                (
                    User(
                        (
                            "What is the listed purchase price of the sample {pass_type} transit pass?",
                            "How much does a new {pass_type} pass cost in the sample catalog, before any add-ons?",
                        )
                    ),
                    Call("lookup_transit_pass_price"),
                    Assistant(
                        (
                            "The listed pass costs {result}.",
                            "Sample pass price: {result}.",
                        )
                    ),
                ),
            ),
            cases=pass_price_cases,
        ),
        Task(
            id="check_transit_pass_expiry",
            traces=(
                (
                    User(
                        (
                            "The pass expires at {expires_at}. Is it expired when checked at {checked_at}? Both times are local; the expiry instant itself is invalid.",
                            "Check a pass at {checked_at} given expiry at {expires_at} in the same timezone. The pass stops being valid at the stated expiry time.",
                        )
                    ),
                    Call("check_transit_pass_expiry"),
                    Assistant(("The pass is {result}.", "Expiry check: {result}.")),
                ),
            ),
            cases=expiry_cases,
        ),
        Task(
            id="find_zone_boundary_stops",
            traces=(
                (
                    User(
                        (
                            "Which sample transit stops sit on the boundary of fare zone {zone}?",
                            "List the stations marked as boundary stops for zone {zone} in the sample network.",
                        )
                    ),
                    Call("find_zone_boundary_stops"),
                    Assistant(
                        (
                            "Boundary stops: {result}.",
                            "The sample network marks {result}.",
                        )
                    ),
                ),
            ),
            cases=boundary_cases,
        ),
    ),
)


def resolve(pass_type, zone):
    status = "covers" if zone in COVERAGE[pass_type] else "does not cover"
    return f"The {pass_type} pass {status} zone {zone}."


SIMULATIONS = {
    "travel_pass_coverage": (prepare, resolve),
    "quote_zone_extension": (prepare, resolve_quote_zone_extension),
    "lookup_transit_pass_price": (prepare, resolve_lookup_transit_pass_price),
    "check_transit_pass_expiry": (prepare, resolve_check_transit_pass_expiry),
    "find_zone_boundary_stops": (prepare, resolve_find_zone_boundary_stops),
}
