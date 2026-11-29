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


DAYS = {"North": "Monday", "East": "Tuesday", "South": "Thursday", "West": "Friday"}


def cases(rng, count):
    for _ in range(count):
        yield {"zone": rng.choice(tuple(DAYS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(zone):
    return DAYS[zone]


BIN_MATERIALS = {
    ("North", "recycling"): "paper, cardboard, and metal cans",
    ("East", "recycling"): "cardboard, metal cans, and plastic bottles",
    ("South", "recycling"): "paper, cardboard, and glass jars",
    ("West", "recycling"): "paper, plastic bottles, and aluminum cans",
    ("North", "compost"): "fruit scraps and coffee grounds",
    ("East", "compost"): "vegetable scraps and tea leaves",
    ("South", "compost"): "grass clippings and dry leaves",
    ("West", "compost"): "vegetable scraps and garden trimmings",
}


def accepted_materials_cases(rng, count):
    for _ in range(count):
        zone, bin_type = rng.choice(tuple(BIN_MATERIALS))
        yield {"zone": zone, "bin_type": bin_type}


def resolve_accepted_materials(zone, bin_type):
    return BIN_MATERIALS[zone, bin_type]


PICKUP_WINDOWS = {
    ("North", "2026-09-14"): "07:00–10:00",
    ("North", "2026-09-21"): "08:00–11:00",
    ("East", "2026-09-15"): "09:00–12:00",
    ("South", "2026-09-17"): "11:00–14:00",
    ("West", "2026-09-18"): "13:00–16:00",
}


def arrival_window_cases(rng, count):
    for _ in range(count):
        zone, pickup_date = rng.choice(tuple(PICKUP_WINDOWS))
        yield {"zone": zone, "pickup_date": pickup_date}


def resolve_arrival_window(zone, pickup_date):
    return PICKUP_WINDOWS[zone, pickup_date]


DROPOFF_SITES = {
    ("North", "glass"): "Cedar Transfer Yard",
    ("North", "garden waste"): "Mill Lane Compost Depot",
    ("East", "garden waste"): "Quarry Green Waste Station",
    ("South", "foam packaging"): "Bramble Reuse Center",
    ("West", "glass"): "Alder and Hawthorn Recycling Depots",
}


def dropoff_sites_cases(rng, count):
    for _ in range(count):
        zone, material = rng.choice(tuple(DROPOFF_SITES))
        yield {"zone": zone, "material": material}


def resolve_dropoff_sites(zone, material):
    return DROPOFF_SITES[zone, material]


MISSED_STOPS = {
    ("North N1", "2026-09"): ("N14", "N27", "N38"),
    ("North N1", "2026-10"): ("N27",),
    ("East E3", "2026-09"): (),
    ("East E3", "2026-10"): ("E22", "E49"),
    ("South S2", "2026-09"): ("S12", "S13", "S14", "S21"),
}


def missed_pickups_cases(rng, count):
    for _ in range(count):
        route, month = rng.choice(tuple(MISSED_STOPS))
        yield {"route": route, "month": month}


def resolve_missed_pickups(route, month):
    return str(len(MISSED_STOPS[route, month]))


SCHEMA = Schema(
    id="civic_collection_day",
    tools=(
        Tool(
            id="civic_collection_day",
            names=(
                "lookup_collection_day",
                "get_zone_collection_day",
                "find_sample_collection_weekday",
                "query_zone_collection_schedule",
                "resolve_zone_collection_day",
                "get_sample_zone_pickup_day",
                "lookup_weekly_zone_collection",
                "find_collection_day_by_zone",
                "read_sample_collection_schedule",
                "retrieve_zone_collection_weekday",
            ),
            descriptions=(
                "Look up the sample weekly collection day by zone.",
                "Find the sample collection weekday for a zone.",
                "Return the weekday mapped to the zone in the sample schedule.",
                "Query the fixed sample collection schedule by zone.",
                "Find the weekly collection day for the specified sample zone.",
                "Resolve a collection zone to its scheduled sample weekday.",
                "Retrieve a zone's collection day from the sample table.",
                "Look up the weekday assigned to the given collection zone.",
                "Identify the scheduled sample collection day for a zone.",
                "Find the zone's weekday in the sample weekly collection mapping.",
            ),
            parameters=(Parameter(names=("zone", "collection_zone")),),
        ),
        Tool(
            id="lookup_zone_bin_guidelines",
            names=("lookup_zone_bin_guidelines",),
            descriptions=(
                "List the accepted materials for a bin type in the named zone.",
            ),
            parameters=(
                Parameter(("zone",)),
                Parameter(("bin_type",)),
            ),
        ),
        Tool(
            id="read_pickup_arrival_window",
            names=("read_pickup_arrival_window",),
            descriptions=(
                "Return the collection crew's estimated hours for a date already selected.",
            ),
            parameters=(
                Parameter(("zone",)),
                Parameter(("pickup_date",)),
            ),
        ),
        Tool(
            id="lookup_zone_dropoff_sites",
            names=("lookup_zone_dropoff_sites",),
            descriptions=(
                "List staffed drop-off sites serving the named collection zone.",
            ),
            parameters=(
                Parameter(("zone",)),
                Parameter(("material",)),
            ),
        ),
        Tool(
            id="count_route_missed_pickups",
            names=("count_route_missed_pickups",),
            descriptions=("Count missed collections recorded on a route this month.",),
            parameters=(
                Parameter(("route",)),
                Parameter(("month",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="day",
            traces=(
                (
                    User(
                        (
                            "Weekly collection schedule: North Monday, East Tuesday, South Thursday, West Friday. What is the collection day for {zone}?",
                            "Which weekday is collection in {zone}? Schedule: North Monday; East Tuesday; South Thursday; West Friday.",
                            "For {zone}, find the collection weekday using the sample schedule: North on Monday, East on Tuesday, South on Thursday, West on Friday.",
                            "The sample assigns Monday to North, Tuesday to East, Thursday to South, and Friday to West. When is collection in {zone}?",
                            "A resident lives in {zone}. Consult the weekly schedule—North Monday, East Tuesday, South Thursday, West Friday—and give their collection day.",
                            "Identify the day for {zone}: West collects Friday, South Thursday, East Tuesday, and North Monday in the sample schedule.",
                            "Collection lookup for {zone}: North/Monday, East/Tuesday, South/Thursday, West/Friday. Return the weekday.",
                            "On the sample route, North is serviced Monday and East Tuesday; South is serviced Thursday and West Friday. Which day belongs to {zone}?",
                            "What day should {zone} expect collection? Use the weekly assignments North = Monday, East = Tuesday, South = Thursday, West = Friday.",
                            "Match the zone {zone} to its scheduled weekday: Monday for North, Tuesday for East, Thursday for South, Friday for West.",
                            "The weekly sample has Friday pickups in West, Thursday in South, Tuesday in East, and Monday in North. Name the collection day for {zone}.",
                            "Using North: Monday; East: Tuesday; South: Thursday; West: Friday, determine the collection weekday associated with {zone}.",
                            "A collection schedule lists North on Monday, East on Tuesday, South on Thursday, and West on Friday. Retrieve the day assigned to {zone}.",
                            "Which weekday corresponds to {zone} in this sample: West Friday, North Monday, South Thursday, East Tuesday?",
                        )
                    ),
                    Call("civic_collection_day"),
                    Assistant(("Collection is on {result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="accepted_materials",
            traces=(
                (
                    User(
                        (
                            "What materials does the {zone} zone accept in its {bin_type} bin under the sample guidelines?",
                            "Give the fictional collection program’s accepted materials for the {bin_type} bin in {zone}, not its pickup day.",
                        )
                    ),
                    Call("lookup_zone_bin_guidelines"),
                    Assistant(("Accepted materials: {result}.",)),
                ),
            ),
            cases=accepted_materials_cases,
        ),
        Task(
            id="arrival_window",
            traces=(
                (
                    User(
                        (
                            "Pickup is already booked for {pickup_date} in {zone}. What hours does the sample schedule give for the crew’s arrival?",
                            "For the collection dated {pickup_date} in the {zone} zone, give the fictional estimated arrival window, not the weekday.",
                        )
                    ),
                    Call("read_pickup_arrival_window"),
                    Assistant(("Estimated arrival: {result}.",)),
                ),
            ),
            cases=arrival_window_cases,
        ),
        Task(
            id="dropoff_sites",
            traces=(
                (
                    User(
                        (
                            "Which staffed location serves {zone} for {material} drop-off in the sample directory?",
                            "I am taking {material} to a staffed site rather than putting it out with the bins. Where does the fictional guide send people in {zone}?",
                        )
                    ),
                    Call("lookup_zone_dropoff_sites"),
                    Assistant(("Staffed drop-off: {result}.",)),
                ),
            ),
            cases=dropoff_sites_cases,
        ),
        Task(
            id="missed_pickups",
            traces=(
                (
                    User(
                        (
                            "How many missed pickups were recorded for sample route {route} in {month}?",
                            "Give the missed-collection total from the fictional route log for {route}, month {month}.",
                        )
                    ),
                    Call("count_route_missed_pickups"),
                    Assistant(("Missed pickups: {result}.",)),
                ),
            ),
            cases=missed_pickups_cases,
        ),
    ),
)


SIMULATIONS = {
    "civic_collection_day": (prepare, resolve),
    "lookup_zone_bin_guidelines": (prepare, resolve_accepted_materials),
    "read_pickup_arrival_window": (prepare, resolve_arrival_window),
    "lookup_zone_dropoff_sites": (prepare, resolve_dropoff_sites),
    "count_route_missed_pickups": (prepare, resolve_missed_pickups),
}
