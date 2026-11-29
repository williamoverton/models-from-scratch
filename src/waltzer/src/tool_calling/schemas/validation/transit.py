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


def cases(rng, count):
    for _ in range(count):
        yield {
            "zone": rng.choice(tuple("ABCDEFGHIJ")),
            "rider": rng.choice(("adult", "child", "student", "senior")),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


MONTHLY_PASS_DOLLARS = {
    "A": {"adult": 42, "child": 21, "student": 31, "senior": 24},
    "B": {"adult": 47, "child": 23, "student": 34, "senior": 27},
    "C": {"adult": 51, "child": 25, "student": 38, "senior": 30},
    "D": {"adult": 57, "child": 28, "student": 41, "senior": 34},
    "E": {"adult": 62, "child": 30, "student": 47, "senior": 37},
    "F": {"adult": 66, "child": 32, "student": 50, "senior": 39},
    "G": {"adult": 72, "child": 35, "student": 54, "senior": 42},
    "H": {"adult": 76, "child": 37, "student": 56, "senior": 46},
    "I": {"adult": 83, "child": 40, "student": 60, "senior": 49},
    "J": {"adult": 89, "child": 43, "student": 64, "senior": 51},
}
CONCESSION_DOCUMENTS = {
    "adult": "no concession documentation required",
    "child": "an age eligibility card",
    "student": "a current student ID and dated enrolment letter",
    "senior": "a senior concession card",
}
BOUNDARY_STOPS = {
    "A": ("Foundry Gates", "Glasshouse"),
    "B": ("Glasshouse", "Mill Weir"),
    "C": ("Mill Weir", "High Orchard", "Coppice Lane"),
    "D": ("Coppice Lane", "Hearth Bridge"),
    "E": ("Hearth Bridge", "Tin Square"),
    "F": ("Tin Square", "Copper Yard"),
    "G": ("Copper Yard", "Sparrow Hill"),
    "H": ("Sparrow Hill", "Tannery Green", "West Gate"),
    "I": ("West Gate", "Marsh Lock"),
    "J": ("Marsh Lock", "Far Beacon"),
}


def monthly_pass_price(zone, rider):
    return f"${MONTHLY_PASS_DOLLARS[zone][rider]:.2f}"


def concession_cases(rng, count):
    for _ in range(count):
        yield {"rider": rng.choice(tuple(CONCESSION_DOCUMENTS))}


def concession_documents(rider):
    return CONCESSION_DOCUMENTS[rider]


def boundary_cases(rng, count):
    for _ in range(count):
        yield {"zone": rng.choice(tuple(BOUNDARY_STOPS))}


def boundary_stops(zone):
    return ", ".join(BOUNDARY_STOPS[zone])


TICKET_VALIDITY_MINUTES = {
    "single-ride": dict(
        zip("ABCDEFGHIJ", (45, 50, 65, 70, 80, 95, 105, 110, 125, 145))
    ),
    "return": dict(
        zip("ABCDEFGHIJ", (150, 160, 185, 190, 220, 235, 245, 255, 275, 290))
    ),
    "day-flex": dict.fromkeys("ABCDEFGHIJ", 1440),
}


def ticket_validity_cases(rng, count):
    for _ in range(count):
        ticket = rng.choice(tuple(TICKET_VALIDITY_MINUTES))
        yield {
            "zone": rng.choice(tuple(TICKET_VALIDITY_MINUTES[ticket])),
            "ticket_type": ticket,
        }


def ticket_validity(zone, ticket_type):
    return str(TICKET_VALIDITY_MINUTES[ticket_type][zone])


SCHEMA = Schema(
    id="transit_fare",
    tools=(
        Tool(
            id="transit_fare",
            names=(
                "transit_fare",
                "fare_lookup",
                "lookup_sample_transit_fare",
                "get_sample_ticket_price",
                "calculate_sample_fare",
                "find_zone_rider_fare",
                "sample_transit_ticket_price",
                "get_zone_passenger_fare",
                "compute_sample_ticket_fare",
                "lookup_zone_fare",
            ),
            descriptions=(
                "Look up a fixed sample transit fare by zone and passenger category.",
                "Return the sample ticket price for a zone and rider type.",
                "Calculate the sample transit fare for a travel zone and rider category.",
                "Find the sample ticket fare for the specified zone and passenger type.",
                "Get the fixed sample fare for a zone and rider category.",
                "Compute the sample price of a transit ticket from zone and rider type.",
                "Look up a sample transit ticket price using zone and passenger category.",
                "Determine the sample fare for the given travel zone and rider.",
                "Return the fixed sample zone fare adjusted for the passenger category.",
                "Find a sample transit ticket price by zone and rider type.",
            ),
            parameters=(
                Parameter(names=("zone", "travel_zone")),
                Parameter(names=("rider", "passenger")),
            ),
        ),
        Tool(
            id="lookup_monthly_zone_pass_price",
            names=("lookup_monthly_zone_pass_price",),
            descriptions=(
                "Return the price of a monthly pass rather than a single ticket.",
            ),
            parameters=(Parameter(("zone",)), Parameter(("rider",))),
        ),
        Tool(
            id="check_concession_proof_requirement",
            names=("check_concession_proof_requirement",),
            descriptions=("List the documents required to claim a rider concession.",),
            parameters=(Parameter(("rider",)),),
        ),
        Tool(
            id="get_zone_ticket_validity",
            names=("get_zone_ticket_validity",),
            descriptions=("Return the time a ticket remains valid after activation.",),
            parameters=(Parameter(("zone",)), Parameter(("ticket_type",))),
        ),
        Tool(
            id="find_transit_zone_boundary",
            names=("find_transit_zone_boundary",),
            descriptions=("List stops on the boundary of a named travel zone.",),
            parameters=(Parameter(("zone",)),),
        ),
    ),
    tasks=(
        Task(
            id="fare",
            traces=(
                (
                    User(
                        (
                            "What is the {rider} fare for zone {zone}?",
                            "Find a zone {zone} ticket price for the {rider} rider.",
                            "Look up the sample fare for a {rider} travelling in zone {zone}.",
                            "How much is a sample zone {zone} ticket for a {rider}?",
                            "Give the sample transit ticket price for rider type {rider} in zone {zone}.",
                            "Calculate the sample fare for zone {zone} and passenger category {rider}.",
                            "For a {rider} in zone {zone}, find the sample ticket cost.",
                            "What sample transit price applies to a {rider} in zone {zone}?",
                            "Determine the sample zone {zone} fare for a {rider} passenger.",
                            "A {rider} travels in zone {zone}; what is the sample fare?",
                            "Find the sample fare associated with zone {zone} and rider {rider}.",
                            "Report the sample ticket price for a {rider} riding in zone {zone}.",
                        )
                    ),
                    Call("transit_fare"),
                    Assistant(
                        ("The fare is {result}.", "The {rider} ticket costs {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="monthly_pass",
            traces=(
                (
                    User(
                        (
                            "What does a sample monthly pass for a {rider} in zone {zone} cost? I am budgeting for a month, not one ride.",
                            "Give me the sample price of one month of travel in zone {zone} for the {rider} fare category.",
                        )
                    ),
                    Call("lookup_monthly_zone_pass_price"),
                    Assistant(
                        (
                            "Monthly pass price: {result}.",
                            "The monthly pass costs {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="concession_proof",
            traces=(
                (
                    User(
                        (
                            "What paperwork, if any, does the sample transit policy require for the {rider} fare category?",
                            "For a {rider} rider, list any documents needed to claim a concession in the sample fare system.",
                        )
                    ),
                    Call("check_concession_proof_requirement"),
                    Assistant(
                        (
                            "Required proof: {result}.",
                            "The sample policy says: {result}.",
                        )
                    ),
                ),
            ),
            cases=concession_cases,
        ),
        Task(
            id="zone_boundary",
            traces=(
                (
                    User(
                        (
                            "List the stops marked on the edge of zone {zone} on the sample fare map.",
                            "Which named stops sit on the sample boundary of travel zone {zone}?",
                        )
                    ),
                    Call("find_transit_zone_boundary"),
                    Assistant(
                        (
                            "Boundary stops: {result}.",
                            "Zone {zone} is bounded by these stops: {result}.",
                        )
                    ),
                ),
            ),
            cases=boundary_cases,
        ),
        Task(
            id="ticket_validity",
            traces=(
                (
                    User(
                        (
                            "Once I activate a sample {ticket_type} ticket in zone {zone}, how many minutes does it stay valid?",
                            "I need the validity window, not the fare. For a {ticket_type} in sample zone {zone}, give the number of minutes from activation until expiry.",
                        )
                    ),
                    Call("get_zone_ticket_validity"),
                    Assistant(
                        (
                            "It is valid for {result} minutes after activation.",
                            "Activation starts a {result}-minute validity window.",
                        )
                    ),
                ),
            ),
            cases=ticket_validity_cases,
        ),
    ),
)


def resolve(zone, rider):
    cents = {
        "A": 200,
        "B": 300,
        "C": 400,
        "D": 500,
        "E": 600,
        "F": 700,
        "G": 800,
        "H": 900,
        "I": 1000,
        "J": 1100,
    }[zone]
    cents = (
        cents * {"adult": 100, "child": 50, "student": 75, "senior": 60}[rider] // 100
    )
    return f"${cents // 100}.{cents % 100:02d}"


SIMULATIONS = {
    "transit_fare": (prepare, resolve),
    "lookup_monthly_zone_pass_price": (prepare, monthly_pass_price),
    "check_concession_proof_requirement": (prepare, concession_documents),
    "find_transit_zone_boundary": (prepare, boundary_stops),
    "get_zone_ticket_validity": (prepare, ticket_validity),
}
