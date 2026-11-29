from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def cases(rng, count):
    for _ in range(count):
        threshold = rng.randrange(6 * 60, 20 * 60, 5)
        departures = rng.sample(range(6 * 60, 23 * 60, 5), 3)
        if not any(time > threshold for time in departures):
            departures[0] = threshold + 5
        rng.shuffle(departures)
        yield {
            "after": clock(threshold),
            "departures": ", ".join(clock(time) for time in departures),
        }


def prepare(*, task_id, case):
    eligible = (
        time.strip()
        for time in case["departures"].split(",")
        if time.strip() > case["after"]
    )
    return Decision(fields=case, arguments={"departure": min(eligible)})


PLATFORMS = {
    "R-12": {"07:15": "2A", "09:45": "3B"},
    "R-24": {"07:15": "1", "11:30": "4"},
    "R-38": {"09:45": "5A", "15:20": "2B"},
}


def cutoff_cases(rng, count):
    for _ in range(count):
        cutoff = rng.randrange(7 * 60, 20 * 60, 5)
        departures = [cutoff + offset for offset in rng.sample(range(-45, 46, 5), 3)]
        yield {"cutoff": clock(cutoff), "departures": ", ".join(map(clock, departures))}


def spacing_cases(rng, count):
    for _ in range(count):
        first = rng.randrange(6 * 60, 22 * 60, 5)
        second = first + rng.randrange(5, 91, 5)
        yield {"first_departure": clock(first), "second_departure": clock(second)}


def platform_cases(rng, count):
    for _ in range(count):
        service = rng.choice(tuple(PLATFORMS))
        yield {
            "departure": rng.choice(tuple(PLATFORMS[service])),
            "service_id": service,
        }


def resolve_find_last_departure_before(departures, cutoff):
    times = (time.strip() for time in departures.split(","))
    return max(
        (time for time in times if time < cutoff), default="no matching departure"
    )


def resolve_count_departures_after(departures, after):
    return str(sum(time.strip() > after for time in departures.split(",")))


def resolve_get_departure_spacing(first_departure, second_departure):
    first_hour, first_minute = map(int, first_departure.split(":"))
    second_hour, second_minute = map(int, second_departure.split(":"))
    return f"{(second_hour - first_hour) * 60 + second_minute - first_minute} minutes"


def resolve_find_departure_platform(departure, service_id):
    return PLATFORMS[service_id][departure]


SCHEMA = Schema(
    id="travel_earliest_departure",
    tools=(
        Tool(
            id="travel_earliest_departure",
            names=(
                "report_selected_departure",
                "identify_departure",
                "return_selected_departure",
                "state_departure_choice",
                "show_selected_departure",
                "report_departure_choice",
                "present_selected_departure",
                "display_departure_choice",
                "provide_selected_departure",
                "name_selected_departure",
            ),
            descriptions=(
                "Report the supplied selected departure time.",
                "Return a selected departure time without booking.",
                "State the chosen departure time.",
                "Present the provided departure selection.",
                "Identify the departure already selected by time.",
                "Show the supplied departure choice.",
                "Return the time of a chosen departure.",
                "Report a departure selection without making a booking.",
                "Display the provided selected departure time.",
                "Provide the chosen departure time.",
            ),
            parameters=(Parameter(names=("departure", "departure_time")),),
        ),
        Tool(
            id="find_last_departure_before",
            names=("find_last_departure_before",),
            descriptions=(
                "Return the latest departure strictly earlier than the cutoff.",
            ),
            parameters=(Parameter(("departures",)), Parameter(("cutoff",))),
        ),
        Tool(
            id="count_departures_after",
            names=("count_departures_after",),
            descriptions=(
                "Count departures strictly later than the cutoff without naming one.",
            ),
            parameters=(Parameter(("departures",)), Parameter(("after",))),
        ),
        Tool(
            id="get_departure_spacing",
            names=("get_departure_spacing",),
            descriptions=(
                "Calculate the interval between two consecutive departures.",
            ),
            parameters=(
                Parameter(("first_departure",)),
                Parameter(("second_departure",)),
            ),
        ),
        Tool(
            id="find_departure_platform",
            names=("find_departure_platform",),
            descriptions=("Look up the boarding platform of a scheduled service.",),
            parameters=(Parameter(("departure",)), Parameter(("service_id",))),
        ),
    ),
    tasks=(
        Task(
            id="departure",
            traces=(
                (
                    User(
                        (
                            "Departures are {departures}. Select the earliest strictly after {after}.",
                            "From {departures}, choose the first departure later than {after}; a departure at {after} does not count.",
                            "Which departure in {departures} is earliest strictly later than {after}? Select it.",
                            "Pick the first time after {after} from {departures}; a time equal to {after} is excluded.",
                            "From the listed departures {departures}, report the earliest one that is later than {after}.",
                            "Find the minimum departure strictly beyond {after} among {departures}.",
                            "Select the earliest eligible time in {departures}, where eligibility means strictly after {after}.",
                            "Given {departures}, choose the earliest departure after {after}, not at {after}.",
                            "The cutoff is {after}, exclusive. Which time in {departures} is the earliest qualifying departure?",
                            "Identify the first departure later than {after} in {departures}; equality is not allowed.",
                            "Report the earliest time from {departures} that exceeds {after}.",
                            "Filter departures {departures} to those strictly after {after} and select the earliest.",
                        )
                    ),
                    Call("travel_earliest_departure"),
                    Assistant(
                        (
                            "The selected departure is {result}.",
                            "Choose the {result} departure.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_last_departure_before",
            traces=(
                (
                    User(
                        (
                            "Departures are {departures}. Which is the latest strictly before {cutoff}? Report if none match.",
                            "Give the last departure earlier than {cutoff} from {departures}; exclude a departure exactly at the cutoff and say if none qualify.",
                        )
                    ),
                    Call("find_last_departure_before"),
                    Assistant(
                        ("Latest qualifying departure: {result}.", "Result: {result}.")
                    ),
                ),
            ),
            cases=cutoff_cases,
        ),
        Task(
            id="count_departures_after",
            traces=(
                (
                    User(
                        (
                            "How many of {departures} are strictly later than {after}? Give only the count.",
                            "Count the listed departures {departures} that are after {after}, excluding departures at the cutoff.",
                        )
                    ),
                    Call("count_departures_after"),
                    Assistant(
                        (
                            "The count is {result}.",
                            "Departures after the cutoff: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_departure_spacing",
            traces=(
                (
                    User(
                        (
                            "The two consecutive departures on the same day are at {first_departure} and {second_departure}. What is the gap in minutes?",
                            "How many minutes separate the {first_departure} and {second_departure} departures on the same day?",
                        )
                    ),
                    Call("get_departure_spacing"),
                    Assistant(
                        ("The interval is {result}.", "Departure spacing: {result}.")
                    ),
                ),
            ),
            cases=spacing_cases,
        ),
        Task(
            id="find_departure_platform",
            traces=(
                (
                    User(
                        (
                            "What platform does the {departure} departure of service {service_id} use in the sample schedule?",
                            "In the example timetable, where do passengers board service {service_id} leaving at {departure}?",
                        )
                    ),
                    Call("find_departure_platform"),
                    Assistant(
                        (
                            "Board at platform {result}.",
                            "Sample boarding platform: {result}.",
                        )
                    ),
                ),
            ),
            cases=platform_cases,
        ),
    ),
)


def resolve(departure):
    return departure


SIMULATIONS = {
    "travel_earliest_departure": (prepare, resolve),
    "find_last_departure_before": (direct_case, resolve_find_last_departure_before),
    "count_departures_after": (direct_case, resolve_count_departures_after),
    "get_departure_spacing": (direct_case, resolve_get_departure_spacing),
    "find_departure_platform": (direct_case, resolve_find_departure_platform),
}
