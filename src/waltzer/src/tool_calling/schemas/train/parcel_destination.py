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

DESTINATIONS = {
    "P100": "Oslo",
    "P101": "Lima",
    "P102": "Kyoto",
    "P103": "Accra",
    "P104": "Perth",
    "P105": "Riga",
    "P106": "Quito",
    "P107": "Dublin",
}


def cases(rng, count):
    for _ in range(count):
        shipment = rng.choice(tuple(DESTINATIONS))
        yield {"shipment": shipment}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"shipment": case["shipment"]})


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


ROUTE_DETAILS = {  # (origin city, next sorting hub, return depot)
    "P100": ("Bergen", "Oslo North Hub", "Bergen Returns"),
    "P101": ("Arequipa", "Lima South Hub", "Arequipa Parcel Returns"),
    "P102": ("Nara", "Kansai Sorting Hub", "Nara East Depot"),
    "P103": ("Kumasi", "Accra West Hub", "Kumasi Central Depot"),
    "P104": ("Albany", "Perth Airport Hub", "Albany Returns"),
    "P105": ("Liepāja", "Riga Terminal Hub", "Liepāja West Depot"),
    "P106": ("Cuenca", "Quito South Hub", "Cuenca Central Depot"),
    "P107": ("Cork", "Dublin West Hub", "Cork South Depot"),
}
POSTAL_ZONES = {
    "0101": "A",
    "0501": "A",
    "3015": "B",
    "7008": "C",
    "8130": "D",
    "9024": "C",
}


def route_cases(rng, count):
    for _ in range(count):
        yield {"shipment_id": rng.choice(tuple(ROUTE_DETAILS))}


def resolve_sender(shipment_id):
    return ROUTE_DETAILS[shipment_id][0]


def resolve_sorting_hub(shipment_id):
    return ROUTE_DETAILS[shipment_id][1]


def resolve_return_depot(shipment_id):
    return ROUTE_DETAILS[shipment_id][2]


def zone_cases(rng, count):
    for _ in range(count):
        yield {"postal_code": rng.choice(tuple(POSTAL_ZONES))}


def resolve_zone(postal_code):
    return POSTAL_ZONES[postal_code]


SCHEMA = Schema(
    id="parcel_destination_lookup",
    tools=(
        Tool(
            id="parcel_destination_lookup",
            names=(
                "lookup_shipment_destination",
                "show_parcel_destination",
                "find_shipment_destination",
                "get_parcel_destination",
                "retrieve_shipment_destination",
                "query_parcel_destination",
                "identify_shipment_destination",
                "get_shipment_city",
                "find_parcel_destination",
                "read_shipment_destination",
            ),
            descriptions=(
                "Look up a shipment's destination in the shipment records.",
                "Show the destination associated with a shipment identifier.",
                "Find the recorded destination for a shipment ID.",
                "Retrieve the destination city assigned to a shipment.",
                "Identify where a shipment is going from its record.",
                "Query shipment records for the destination of a parcel.",
                "Return the destination associated with the given shipment.",
                "Read the destination city for a shipment identifier.",
                "Find a parcel's recorded destination using its shipment ID.",
                "Get the shipment's destination from the shipment records.",
            ),
            parameters=(Parameter(names=("shipment", "shipment_id")),),
        ),
        Tool(
            id="get_parcel_sender_city",
            names=("get_parcel_sender_city",),
            descriptions=("Look up the sender city on a shipment record.",),
            parameters=(Parameter(("shipment_id",)),),
        ),
        Tool(
            id="lookup_next_sorting_hub",
            names=("lookup_next_sorting_hub",),
            descriptions=("Find the next sorting hub on a parcel's route.",),
            parameters=(Parameter(("shipment_id",)),),
        ),
        Tool(
            id="get_return_depot",
            names=("get_return_depot",),
            descriptions=("Look up the assigned depot for undeliverable parcels.",),
            parameters=(Parameter(("shipment_id",)),),
        ),
        Tool(
            id="find_delivery_zone_by_postcode",
            names=("find_delivery_zone_by_postcode",),
            descriptions=("Return the carrier zone for a postal code.",),
            parameters=(Parameter(("postal_code",)),),
        ),
    ),
    tasks=(
        Task(
            id="lookup",
            traces=(
                (
                    User(
                        (
                            "What is the destination of shipment {shipment}?",
                            "Look up where shipment {shipment} is going.",
                            "Find the recorded destination for shipment {shipment}.",
                            "Which city is shipment {shipment} destined for?",
                            "Check the shipment records for {shipment}'s destination.",
                            "Where is parcel shipment {shipment} headed?",
                            "Retrieve the destination associated with shipment ID {shipment}.",
                            "Identify the destination city recorded for {shipment}.",
                            "Show me where shipment {shipment} is going.",
                            "Consult the shipment records: destination of {shipment}?",
                            "What destination is assigned to shipment {shipment}?",
                            "Read the destination for parcel {shipment} from its shipment record.",
                        )
                    ),
                    Call("parcel_destination_lookup"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sender",
            traces=(
                (
                    User(
                        (
                            "Which city is listed for the sender of shipment {shipment_id}? I need the origin, not the destination.",
                            "Where did sample parcel {shipment_id} originate? Give the sender’s city.",
                        )
                    ),
                    Call("get_parcel_sender_city"),
                    Assistant(
                        ("Sender city: {result}.", "The parcel originated in {result}.")
                    ),
                ),
            ),
            cases=route_cases,
        ),
        Task(
            id="sorting_hub",
            traces=(
                (
                    User(
                        (
                            "Which sorting facility is shipment {shipment_id} scheduled to pass through next?",
                            "Read the next hub on the sample route for {shipment_id}, not its final destination.",
                        )
                    ),
                    Call("lookup_next_sorting_hub"),
                    Assistant(("Next sorting hub: {result}.",)),
                ),
            ),
            cases=route_cases,
        ),
        Task(
            id="return_depot",
            traces=(
                (
                    User(
                        (
                            "If sample parcel {shipment_id} cannot be delivered, which depot is assigned to take the return?",
                            "Give the recorded return depot for shipment {shipment_id}. Do not change its route.",
                        )
                    ),
                    Call("get_return_depot"),
                    Assistant(("Assigned return depot: {result}.",)),
                ),
            ),
            cases=route_cases,
        ),
        Task(
            id="zone",
            traces=(
                (
                    User(
                        (
                            "Which delivery zone does the sample carrier assign to postal code {postal_code}?",
                            "Look up the sample carrier zone for postcode {postal_code}, not a shipment’s destination city.",
                        )
                    ),
                    Call("find_delivery_zone_by_postcode"),
                    Assistant(("Carrier zone: {result}.",)),
                ),
            ),
            cases=zone_cases,
        ),
    ),
)


def resolve(shipment):
    return f"Shipment {shipment} is destined for {DESTINATIONS[shipment]}."


SIMULATIONS = {
    "parcel_destination_lookup": (prepare, resolve),
    "get_parcel_sender_city": (prepare_case, resolve_sender),
    "lookup_next_sorting_hub": (prepare_case, resolve_sorting_hub),
    "get_return_depot": (prepare_case, resolve_return_depot),
    "find_delivery_zone_by_postcode": (prepare_case, resolve_zone),
}
