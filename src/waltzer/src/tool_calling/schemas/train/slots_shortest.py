from statistics import median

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


def cases(rng, count):
    for _ in range(count):
        durations = rng.sample(range(10, 100, 5), 3)
        names = rng.sample(
            (
                "consultation",
                "checkup",
                "follow-up",
                "screening",
                "assessment",
                "therapy",
            ),
            3,
        )
        entries = list(zip(names, durations))
        rng.shuffle(entries)
        yield {
            "options": "; ".join(
                f"{name}: {minutes} minutes" for name, minutes in entries
            )
        }


def prepare(*, task_id, case):
    options = [item.split(": ") for item in case["options"].split("; ")]
    name, _ = min(options, key=lambda item: int(item[1].split()[0]))
    return Decision(fields=case, arguments={"appointment": name})


def median_visit_cases(rng, count):
    for _ in range(count):
        durations = rng.choices(range(10, 100, 5), k=rng.randint(3, 6))
        yield {"visit_minutes": ", ".join(map(str, durations))}


def resolve_median_visit(visit_minutes):
    return f"{median(map(int, visit_minutes.split(', '))):g}"


_VISIT_DATA = {
    "consultation": (5, 55),
    "checkup": (10, 45),
    "follow-up": (5, 30),
    "screening": (15, 55),
    "assessment": (20, 75),
    "therapy": (25, 90),
}


def setup_cases(rng, count):
    for _ in range(count):
        yield {"visit_type": rng.choice(tuple(_VISIT_DATA))}


def resolve_setup(visit_type):
    return str(_VISIT_DATA[visit_type][0])


def fee_difference_cases(rng, count):
    for _ in range(count):
        first, second = rng.sample(tuple(_VISIT_DATA), 2)
        yield {"first_visit": first, "second_visit": second}


def resolve_fee_difference(first_visit, second_visit):
    first, second = _VISIT_DATA[first_visit][1], _VISIT_DATA[second_visit][1]
    if first == second:
        return "same fee ($0.00 difference)"
    cheaper = first_visit if first < second else second_visit
    return f"${abs(first - second)}.00 difference; {cheaper} costs less"


def shortest_wait_cases(rng, count):
    for _ in range(count):
        visits = rng.sample(tuple(_VISIT_DATA), 3)
        waits = rng.sample(range(0, 61, 5), 3)
        yield {
            "estimated_waits": "; ".join(
                f"{visit}={wait}" for visit, wait in zip(visits, waits)
            )
        }


def resolve_shortest_wait(estimated_waits):
    waits = [entry.split("=") for entry in estimated_waits.split("; ")]
    visit, minutes = min(waits, key=lambda item: int(item[1]))
    return f"{visit} ({minutes} minutes)"


SCHEMA = Schema(
    id="schedule_shortest_appointment",
    tools=(
        Tool(
            id="schedule_shortest_appointment",
            names=(
                "select_shortest_appointment",
                "choose_brief_visit",
                "record_appointment_choice",
                "acknowledge_selected_visit",
                "report_selected_appointment",
                "confirm_visit_selection",
                "register_appointment_type",
                "submit_visit_choice",
                "identify_selected_visit",
                "select_appointment_type",
            ),
            descriptions=(
                "Acknowledge the selected appointment.",
                "Select an appointment type.",
                "Return the supplied appointment type as selected.",
                "Acknowledge the chosen visit type.",
                "Record the specified appointment as the selection.",
                "Report the provided appointment type as selected.",
                "Confirm the supplied visit type as the choice.",
                "Identify the selected appointment by its name.",
                "Return an acknowledgement of the appointment choice.",
                "Register the specified appointment type as selected.",
            ),
            parameters=(Parameter(names=("appointment", "visit_type")),),
        ),
        Tool(
            id="get_visit_setup_minutes",
            names=("get_visit_setup_minutes",),
            descriptions=("Look up the setup time for a named visit type.",),
            parameters=(Parameter(("visit_type",)),),
        ),
        Tool(
            id="calculate_median_visit_duration",
            names=("calculate_median_visit_duration",),
            descriptions=("Return the median of a list of visit lengths.",),
            parameters=(Parameter(("visit_minutes",)),),
        ),
        Tool(
            id="compare_visit_fees",
            names=("compare_visit_fees",),
            descriptions=("Show the listed price difference between two visit types.",),
            parameters=(Parameter(("first_visit",)), Parameter(("second_visit",))),
        ),
        Tool(
            id="find_shortest_wait_time",
            names=("find_shortest_wait_time",),
            descriptions=("Identify the visit type with the shortest queue delay.",),
            parameters=(Parameter(("estimated_waits",)),),
        ),
    ),
    tasks=(
        Task(
            id="shortest",
            traces=(
                (
                    User(
                        (
                            "Appointment options: {options}. Select the shortest.",
                            "Choose the appointment with the least duration from {options}.",
                            "Select the briefest appointment among {options}.",
                            "Which visit in {options} takes the fewest minutes? Select it.",
                            "Pick the minimum-duration appointment from {options}.",
                            "Compare {options} and select the shortest visit.",
                            "From {options}, choose the appointment that lasts the least time.",
                            "Identify and select the quickest appointment: {options}.",
                            "Select the appointment with the smallest duration in {options}.",
                            "Which of {options} is shortest? Choose that appointment.",
                            "Please select the least lengthy visit from {options}.",
                            "Choose the appointment requiring the fewest minutes: {options}.",
                        )
                    ),
                    Call("schedule_shortest_appointment"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="median_visit",
            traces=(
                (
                    User(
                        (
                            "These visits last {visit_minutes} minutes. What is their median duration for planning?",
                            "Find the middle visit length for this list in minutes, averaging the two middle lengths if necessary: {visit_minutes}.",
                        )
                    ),
                    Call("calculate_median_visit_duration"),
                    Assistant(
                        (
                            "Median visit duration: {result} minutes.",
                            "The median is {result} minutes.",
                        )
                    ),
                ),
            ),
            cases=median_visit_cases,
        ),
        Task(
            id="setup",
            traces=(
                (
                    User(
                        (
                            "How much setup time does a {visit_type} require in the sample schedule, before the visit itself?",
                            "Look up the preparation time for a {visit_type} appointment. Do not include the visit length.",
                        )
                    ),
                    Call("get_visit_setup_minutes"),
                    Assistant(
                        (
                            "Setup time: {result} minutes.",
                            "Allow {result} minutes to prepare.",
                        )
                    ),
                ),
            ),
            cases=setup_cases,
        ),
        Task(
            id="fee_difference",
            traces=(
                (
                    User(
                        (
                            "How far apart are the listed fees for {first_visit} and {second_visit}, and which costs less if they differ?",
                            "Compare the price of {first_visit} with {second_visit} using the sample fee list. Tell me the difference and, if unequal, the cheaper visit.",
                        )
                    ),
                    Call("compare_visit_fees"),
                    Assistant(
                        (
                            "Listed fee comparison: {result}.",
                            "The prices compare as follows: {result}.",
                        )
                    ),
                ),
            ),
            cases=fee_difference_cases,
        ),
        Task(
            id="shortest_wait",
            traces=(
                (
                    User(
                        (
                            "Which visit type has the shortest queue delay? The estimates are visit=minutes: {estimated_waits}.",
                            "From {estimated_waits} (visit=wait in minutes), identify the option with the least time in the queue, not the shortest appointment.",
                        )
                    ),
                    Call("find_shortest_wait_time"),
                    Assistant(
                        (
                            "Shortest wait: {result}.",
                            "The first available by queue estimate is {result}.",
                        )
                    ),
                ),
            ),
            cases=shortest_wait_cases,
        ),
    ),
)


def resolve(appointment):
    return f"Selected {appointment}."


SIMULATIONS = {
    "schedule_shortest_appointment": (prepare, resolve),
    "calculate_median_visit_duration": (direct_case, resolve_median_visit),
    "get_visit_setup_minutes": (direct_case, resolve_setup),
    "compare_visit_fees": (direct_case, resolve_fee_difference),
    "find_shortest_wait_time": (direct_case, resolve_shortest_wait),
}
