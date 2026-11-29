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
        names = rng.sample(("Aspen", "Birch", "Cedar", "Dune", "Elm"), 3)
        limit = rng.randint(3, 8)
        lengths = [
            rng.randint(1, limit),
            rng.randint(limit + 1, limit + 4),
            rng.randint(1, limit),
        ]
        accessible = ["yes", "yes", "no"]
        trails = list(zip(names, lengths, accessible))
        rng.shuffle(trails)
        yield {
            "limit": str(limit),
            "trails": "; ".join(
                f"{name}: {distance} km, wheelchair accessible {access}"
                for name, distance, access in trails
            ),
        }


def prepare(*, task_id, case):
    for entry in case["trails"].split("; "):
        name, details = entry.split(": ")
        distance, access = details.split(", ")
        if (
            int(distance.split()[0]) <= int(case["limit"])
            and access == "wheelchair accessible yes"
        ):
            return Decision(fields=case, arguments={"trail": name})


def resolve(trail):
    return f"Selected trail: {trail}."


TRAIL_FEATURES = {
    "Aspen": ("asphalt", "4%"),
    "Birch": ("crushed gravel", "7%"),
    "Cedar": ("packed earth", "9%"),
    "Dune": ("boardwalk", "2%"),
    "Elm": ("wood chips", "6%"),
}
TRAILHEAD_FACILITIES = {
    "Aspen Gate": ("reserved parking", "accessible washroom"),
    "Cedar West": ("step-free information kiosk",),
    "Dune Landing": ("reserved parking", "lowered picnic tables"),
    "Elm Corner": (),
}


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_lookup_trail_surface(rng, count):
    for _ in range(count):
        yield {"trail_id": rng.choice(tuple(TRAIL_FEATURES))}


def lookup_trail_surface(trail_id):
    return TRAIL_FEATURES[trail_id][0]


def cases_estimate_walking_time(rng, count):
    for _ in range(count):
        yield {"length_km": str(rng.randint(1, 16)), "pace": str(rng.randint(8, 25))}


def estimate_walking_time(length_km, pace):
    return str(int(length_km) * int(pace))


def cases_get_trail_steepest_grade(rng, count):
    for _ in range(count):
        yield {"trail_id": rng.choice(tuple(TRAIL_FEATURES))}


def get_trail_steepest_grade(trail_id):
    return TRAIL_FEATURES[trail_id][1]


def cases_list_accessible_trailhead_facilities(rng, count):
    for _ in range(count):
        yield {"trailhead_id": rng.choice(tuple(TRAILHEAD_FACILITIES))}


def list_accessible_trailhead_facilities(trailhead_id):
    return ", ".join(TRAILHEAD_FACILITIES[trailhead_id]) or "none"


SCHEMA = Schema(
    id="recreation_trail_access",
    tools=(
        Tool(
            id="recreation_trail_access",
            names=(
                "select_accessible_trail",
                "record_trail_selection",
                "report_selected_trail",
                "identify_chosen_trail",
                "submit_trail_choice",
                "mark_selected_trail",
                "register_trail_selection",
                "note_chosen_trail",
                "return_trail_choice",
                "capture_selected_trail",
            ),
            descriptions=(
                "Record the selected trail name.",
                "Report the chosen trail.",
                "Submit the name of the selected trail.",
                "Identify the trail chosen by name.",
                "Register a trail selection by name.",
                "Return the selected trail's name.",
                "Note which trail was selected.",
                "Capture the name of the chosen trail.",
                "Mark a named trail as selected.",
                "Provide the chosen trail identifier.",
            ),
            parameters=(Parameter(names=("trail", "trail_id")),),
        ),
        Tool(
            id="lookup_trail_surface",
            names=("lookup_trail_surface",),
            descriptions=("Return the recorded surface type for a trail.",),
            parameters=(Parameter(("trail_id",)),),
        ),
        Tool(
            id="estimate_walking_time",
            names=("estimate_walking_time",),
            descriptions=("Estimate a walking duration from trail length and pace.",),
            parameters=(Parameter(("length_km",)), Parameter(("pace",))),
        ),
        Tool(
            id="get_trail_steepest_grade",
            names=("get_trail_steepest_grade",),
            descriptions=("Return the steepest measured grade on a route.",),
            parameters=(Parameter(("trail_id",)),),
        ),
        Tool(
            id="list_accessible_trailhead_facilities",
            names=("list_accessible_trailhead_facilities",),
            descriptions=("List accessible facilities at a trail entrance.",),
            parameters=(Parameter(("trailhead_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="select",
            traces=(
                (
                    User(
                        (
                            "Trail details: {trails}. Select the trail that is wheelchair accessible and no longer than {limit} km; exactly one meets both requirements.",
                            "From {trails}, select the only wheelchair-accessible trail at most {limit} km long.",
                            "Choose the sole trail in {trails} that is wheelchair accessible and within {limit} km.",
                            "Which trail meets both wheelchair accessibility and a maximum length of {limit} km? {trails}. Select it.",
                            "Select the unique wheelchair-accessible route no longer than {limit} km: {trails}.",
                            "Given {trails}, pick the one accessible by wheelchair whose distance does not exceed {limit} km.",
                            "Among {trails}, select the only wheelchair-accessible trail with length <= {limit} km.",
                            "Trail options: {trails}. Record the sole wheelchair-accessible choice within {limit} km.",
                            "Find and select the one trail that is wheelchair accessible and up to {limit} km: {trails}.",
                            "Use {trails} to select the unique trail satisfying wheelchair accessibility and the {limit} km maximum.",
                            "Pick the only qualifying trail: wheelchair accessible, no more than {limit} km. Details: {trails}.",
                        )
                    ),
                    Call("recreation_trail_access"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="lookup_trail_surface",
            traces=(
                (
                    User(
                        (
                            "What kind of surface does the trail catalog list for {trail_id}?",
                            "We have chosen {trail_id}. Look up its recorded path material.",
                        )
                    ),
                    Call("lookup_trail_surface"),
                    Assistant(("The trail surface is {result}.", "{result}")),
                ),
            ),
            cases=cases_lookup_trail_surface,
        ),
        Task(
            id="estimate_walking_time",
            traces=(
                (
                    User(
                        (
                            "How many minutes will it take to walk {length_km} km at a pace of {pace} minutes per kilometre?",
                            "At {pace} min/km, estimate how long in minutes a {length_km}-km walk takes without stops.",
                        )
                    ),
                    Call("estimate_walking_time"),
                    Assistant(("Allow {result} minutes.", "{result}")),
                ),
            ),
            cases=cases_estimate_walking_time,
        ),
        Task(
            id="get_trail_steepest_grade",
            traces=(
                (
                    User(
                        (
                            "What is the steepest measured grade recorded for {trail_id}?",
                            "I am looking up slopes in the sample map. What maximum grade is listed for the {trail_id} trail?",
                        )
                    ),
                    Call("get_trail_steepest_grade"),
                    Assistant(
                        ("The catalog shows a steepest grade of {result}.", "{result}")
                    ),
                ),
            ),
            cases=cases_get_trail_steepest_grade,
        ),
        Task(
            id="list_accessible_trailhead_facilities",
            traces=(
                (
                    User(
                        (
                            "What accessible facilities, if any, does the catalog list at {trailhead_id}?",
                            "Check the sample trail guide for accessible amenities at the {trailhead_id} entrance.",
                        )
                    ),
                    Call("list_accessible_trailhead_facilities"),
                    Assistant(("Facilities listed: {result}.", "{result}")),
                ),
            ),
            cases=cases_list_accessible_trailhead_facilities,
        ),
    ),
)


SIMULATIONS = {
    "recreation_trail_access": (prepare, resolve),
    "lookup_trail_surface": (prepare_direct, lookup_trail_surface),
    "estimate_walking_time": (prepare_direct, estimate_walking_time),
    "get_trail_steepest_grade": (prepare_direct, get_trail_steepest_grade),
    "list_accessible_trailhead_facilities": (
        prepare_direct,
        list_accessible_trailhead_facilities,
    ),
}
