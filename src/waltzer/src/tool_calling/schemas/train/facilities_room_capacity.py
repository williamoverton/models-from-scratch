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


CAPACITIES = {
    "Ash": 8,
    "Birch": 12,
    "Cedar": 20,
    "Dogwood": 30,
    "Elm": 45,
    "Fir": 60,
    "Grove": 75,
    "Hazel": 100,
}


def cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(CAPACITIES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


_ROOM_DETAILS = {
    "Ash": (19, "boardroom", 1),
    "Birch": (26, "U-shape", 2),
    "Cedar": (48, "classroom", 1),
    "Dogwood": (65, "cabaret", 2),
    "Elm": (90, "classroom", 3),
    "Fir": (118, "theatre", 3),
    "Grove": (153, "cabaret", 2),
    "Hazel": (190, "theatre", 4),
}


def _row_cases(rng, count):
    for _ in range(count):
        yield {
            "seat_count": str(rng.randint(5, 100)),
            "seats_per_row": str(rng.randint(2, 12)),
        }


def _read_room_layout_style(room):
    return _ROOM_DETAILS[room][1]


def _get_room_floor_area(room):
    return f"{_ROOM_DETAILS[room][0]} m²"


def _estimate_row_count(seat_count, seats_per_row):
    return f"{int(seat_count) // int(seats_per_row)} full rows"


def _find_room_floor_number(room):
    return f"floor {_ROOM_DETAILS[room][2]}"


SCHEMA = Schema(
    id="facilities_room_capacity",
    tools=(
        Tool(
            id="facilities_room_capacity",
            names=(
                "get_room_capacity",
                "room_seating_lookup",
                "lookup_room_capacity",
                "find_sample_room_capacity",
                "retrieve_room_occupancy",
                "get_sample_room_seating",
                "lookup_sample_occupancy",
                "find_room_seating_capacity",
                "read_room_capacity",
                "get_room_maximum_occupancy",
            ),
            descriptions=(
                "Look up the capacity of a room in the sample facilities directory.",
                "Return the sample room's maximum occupancy.",
                "Retrieve the seating capacity for a named room in the sample directory.",
                "Find a sample room's maximum number of occupants.",
                "Get the capacity associated with a room in the sample facilities data.",
                "Return the sample directory's occupancy limit for the named room.",
                "Read a room's seating capacity from the sample directory.",
                "Look up maximum occupancy for a specified sample room.",
                "Find the number of people a sample room holds.",
                "Retrieve the sample capacity for a room by name.",
            ),
            parameters=(Parameter(names=("room", "room_name")),),
        ),
        Tool(
            id="get_room_floor_area",
            names=("get_room_floor_area",),
            descriptions=("Look up a room's area in square metres.",),
            parameters=(Parameter(("room",)),),
        ),
        Tool(
            id="read_room_layout_style",
            names=("read_room_layout_style",),
            descriptions=("Find the default furniture layout for a room.",),
            parameters=(Parameter(("room",)),),
        ),
        Tool(
            id="estimate_row_count",
            names=("estimate_row_count",),
            descriptions=("Count full rows from seat count and seats per row.",),
            parameters=(
                Parameter(("seat_count",)),
                Parameter(("seats_per_row",)),
            ),
        ),
        Tool(
            id="find_room_floor_number",
            names=("find_room_floor_number",),
            descriptions=("Retrieve the floor number for a named room.",),
            parameters=(Parameter(("room",)),),
        ),
    ),
    tasks=(
        Task(
            id="capacity",
            traces=(
                (
                    User(
                        (
                            "What is the capacity of the sample {room} room?",
                            "Look up the maximum occupancy for room {room} in the sample directory.",
                            "How many people can the sample room {room} hold?",
                            "Find the seating capacity of {room} in the sample facilities directory.",
                            "What maximum occupancy is listed for {room} in the sample directory?",
                            "Check the sample capacity for room {room}.",
                            "Retrieve the sample directory's occupancy limit for {room}.",
                            "In the sample facilities data, how many seats does {room} have?",
                            "Give me the listed capacity of sample room {room}.",
                            "Find the maximum number of occupants for {room} in the sample directory.",
                            "What's the sample room {room}'s seating limit?",
                            "Read the capacity entry for {room} from the sample facilities directory.",
                        )
                    ),
                    Call("facilities_room_capacity"),
                    Assistant(
                        (
                            "Room {room} holds {result} people.",
                            "The capacity of {room} is {result} people.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_room_layout_style",
            traces=(
                (
                    User(
                        (
                            "What is {room}’s default furniture layout in the demo directory?",
                            "How is room {room} normally arranged in the sample facilities catalog? Give the style, not its capacity.",
                        )
                    ),
                    Call("read_room_layout_style"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_room_floor_area",
            traces=(
                (
                    User(
                        (
                            "How much floor space does sample room {room} have in square metres?",
                            "Give the footprint of {room} from the demo directory, measured in m².",
                        )
                    ),
                    Call("get_room_floor_area"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="estimate_row_count",
            traces=(
                (
                    User(
                        (
                            "With {seat_count} chairs and {seats_per_row} chairs to a row, how many complete rows can be laid out?",
                            "Arrange {seat_count} seats in rows of {seats_per_row}. Count only rows with every seat filled.",
                        )
                    ),
                    Call("estimate_row_count"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_row_cases,
        ),
        Task(
            id="find_room_floor_number",
            traces=(
                (
                    User(
                        (
                            "Which building level contains {room} in the sample directory?",
                            "Give the numbered storey for sample room {room}.",
                        )
                    ),
                    Call("find_room_floor_number"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
    ),
)


def resolve(room):
    return str(CAPACITIES[room])


SIMULATIONS = {
    "facilities_room_capacity": (prepare, resolve),
    "read_room_layout_style": (direct_case, _read_room_layout_style),
    "get_room_floor_area": (direct_case, _get_room_floor_area),
    "estimate_row_count": (direct_case, _estimate_row_count),
    "find_room_floor_number": (direct_case, _find_room_floor_number),
}
