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
        names = rng.sample(("Ash", "Birch", "Cedar", "Elm", "Fir", "Hazel"), 3)
        if rng.choice((True, False)):
            smallest_fit = rng.randint(6, 90)
            attendance = rng.choice((smallest_fit, rng.randint(2, smallest_fit - 1)))
            other = rng.choice(
                (rng.randint(1, attendance - 1), rng.randint(smallest_fit + 1, 100))
            )
            capacities = [smallest_fit, smallest_fit, other]
        else:
            capacities = sorted(rng.sample(range(5, 101), 3))
            attendance = rng.choice(
                (rng.choice(capacities), rng.randint(1, capacities[-1]))
            )
        rooms = list(zip(names, capacities))
        rng.shuffle(rooms)
        yield {
            "attendance": str(attendance),
            "rooms": ", ".join(f"{name}={capacity}" for name, capacity in rooms),
        }


def prepare(*, task_id, case):
    parsed = (entry.strip().split("=") for entry in case["rooms"].split(","))
    fitting = (
        (int(capacity), name)
        for name, capacity in parsed
        if int(capacity) >= int(case["attendance"])
    )
    _, room = min(fitting)
    return Decision(fields=case, arguments={"room": room})


_TABLE_COUNTS = {"Ash": 1, "Birch": 2, "Cedar": 6, "Elm": 4, "Fir": 8, "Hazel": 12}


def _capacity_cases(rng, count):
    for _ in range(count):
        capacity = rng.randint(5, 100)
        attendance = rng.choice((capacity, rng.randint(1, capacity)))
        yield {"capacity": str(capacity), "attendance": str(attendance)}


def _table_cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(_TABLE_COUNTS))}


def _count_undersized_rooms(rooms, attendance):
    count = sum(
        int(entry.split("=")[1]) < int(attendance) for entry in rooms.split(", ")
    )
    return f"{count} rooms"


def _calculate_room_spare_seats(capacity, attendance):
    return f"{int(capacity) - int(attendance)} seats"


def _calculate_room_fill_percent(attendance, capacity):
    return f"{int(attendance) / int(capacity):.2%}"


def _get_room_table_count(room):
    return f"{_TABLE_COUNTS[room]} tables"


SCHEMA = Schema(
    id="facilities_smallest_room",
    tools=(
        Tool(
            id="facilities_smallest_room",
            names=(
                "report_selected_room",
                "identify_fitting_room",
                "return_selected_room",
                "record_fitting_room",
                "name_selected_room",
                "report_room_choice",
                "identify_room_choice",
                "return_fitting_room",
                "record_selected_room_name",
                "get_selected_room_name",
            ),
            descriptions=(
                "Report the selected room name without reserving it.",
                "Return the name of a selected room.",
                "Return the chosen room's name without making a reservation.",
                "Report the room selected to fit the attendees.",
                "Provide the specified selected room name.",
                "Identify the chosen room without booking it.",
                "Return the room name selected for the group.",
                "Report a fitting room by name without reserving it.",
                "Record the name of the selected fitting room.",
                "Give the name of the chosen room.",
            ),
            parameters=(Parameter(names=("room", "room_name")),),
        ),
        Tool(
            id="calculate_room_spare_seats",
            names=("calculate_room_spare_seats",),
            descriptions=("Return spare seats for one supplied room capacity.",),
            parameters=(
                Parameter(("capacity",)),
                Parameter(("attendance",)),
            ),
        ),
        Tool(
            id="count_undersized_rooms",
            names=("count_undersized_rooms",),
            descriptions=("Count rooms whose capacity is below the headcount.",),
            parameters=(
                Parameter(("rooms",)),
                Parameter(("attendance",)),
            ),
        ),
        Tool(
            id="calculate_room_fill_percent",
            names=("calculate_room_fill_percent",),
            descriptions=("Express the headcount as a share of a room's capacity.",),
            parameters=(
                Parameter(("attendance",)),
                Parameter(("capacity",)),
            ),
        ),
        Tool(
            id="get_room_table_count",
            names=("get_room_table_count",),
            descriptions=("Find the number of tables in a named room.",),
            parameters=(Parameter(("room",)),),
        ),
    ),
    tasks=(
        Task(
            id="fit",
            traces=(
                (
                    User(
                        (
                            "Room capacities are {rooms}. Select the smallest room that fits {attendance} people. Equal capacity is sufficient; break capacity ties alphabetically by room name.",
                            "For {attendance} attendees, choose the lowest-capacity room from {rooms} that can hold everyone, including an exact fit. Break ties alphabetically by room name.",
                            "Choose the smallest adequate room for {attendance} people from {rooms}; exact fits count, and ties go to the alphabetically first room name.",
                            "Given {rooms}, select the lowest-capacity room holding at least {attendance} people. If capacities tie, choose the alphabetically first name.",
                            "Which room in {rooms} has the smallest capacity sufficient for {attendance} attendees? Accept equality and resolve ties alphabetically by room name.",
                            "Find a room for {attendance} people among {rooms}, minimizing capacity. A capacity equal to attendance is enough; use alphabetical room names to break ties.",
                            "From {rooms}, pick the smallest room that accommodates {attendance} people, allowing an exact fit and breaking capacity ties by room name alphabetically.",
                            "Room options: {rooms}. For {attendance} attendees, report the minimum fitting capacity's room; equal capacity fits and alphabetical name wins a tie.",
                            "Select a room from {rooms} for {attendance} people with the least sufficient capacity. Include exact fits and sort tied room names alphabetically.",
                            "For a group of {attendance}, identify the smallest fitting room listed in {rooms}. A room exactly that size qualifies; break capacity ties alphabetically by name.",
                            "Use {rooms} to choose the lowest-capacity room for {attendance} attendees. Capacity may equal attendance; if tied, choose the first room alphabetically.",
                            "Among {rooms}, which room should host {attendance} people if we want the smallest sufficient capacity? Exact fits qualify, with alphabetical room-name tie-breaking.",
                        )
                    ),
                    Call("facilities_smallest_room"),
                    Assistant(
                        ("The selected room is {result}.", "Choose room {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_undersized_rooms",
            traces=(
                (
                    User(
                        (
                            "Given room capacities {rooms}, how many are too small for {attendance} attendees? An exact fit is not too small.",
                            "For a group of {attendance}, tally the rooms in {rooms} whose capacity is strictly below the headcount.",
                        )
                    ),
                    Call("count_undersized_rooms"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_room_spare_seats",
            traces=(
                (
                    User(
                        (
                            "There are {capacity} seats and {attendance} attendees in one room. How many seats are left unused?",
                            "The room can seat {capacity}. After seating {attendance} people, what is the spare seat count?",
                        )
                    ),
                    Call("calculate_room_spare_seats"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_capacity_cases,
        ),
        Task(
            id="calculate_room_fill_percent",
            traces=(
                (
                    User(
                        (
                            "What percentage of a {capacity}-seat room will be occupied by {attendance} people? Give two decimal places.",
                            "Report utilization to two decimal places as a percent: {attendance} attendees in a room with {capacity} seats.",
                        )
                    ),
                    Call("calculate_room_fill_percent"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_capacity_cases,
        ),
        Task(
            id="get_room_table_count",
            traces=(
                (
                    User(
                        (
                            "How many tables does sample room {room} contain?",
                            "Give the table inventory count for {room} in the sample room directory.",
                        )
                    ),
                    Call("get_room_table_count"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_table_cases,
        ),
    ),
)


def resolve(room):
    return room


SIMULATIONS = {
    "facilities_smallest_room": (prepare, resolve),
    "count_undersized_rooms": (direct_case, _count_undersized_rooms),
    "calculate_room_spare_seats": (direct_case, _calculate_room_spare_seats),
    "calculate_room_fill_percent": (direct_case, _calculate_room_fill_percent),
    "get_room_table_count": (direct_case, _get_room_table_count),
}
