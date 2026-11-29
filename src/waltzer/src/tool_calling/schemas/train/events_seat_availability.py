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
        capacity = rng.randint(20, 500)
        yield {"capacity": capacity, "reserved": rng.randint(0, capacity)}


def prepare(*, task_id, case):
    return Decision(
        fields=case, arguments={key: str(value) for key, value in case.items()}
    )


def resolve(capacity, reserved):
    return f"{int(capacity) - int(reserved)} seats"


_VENUE_SECTIONS = {
    "Millwick Hall": "Stalls; circle",
    "Greybend Pavilion": "North terrace; south terrace",
    "Foxwell Theatre": "Orchestra; mezzanine; balcony",
    "Northmere Studio": "Floor",
}

_RESERVED_BLOCKS = {
    "BK-25": "A4, A5, A6",
    "BK-38": "D9, D10",
    "BK-61": "B12, C12",
    "BK-90": "E1, E2, E3, E4",
}


def _venue_cases(rng, count):
    for _ in range(count):
        yield {"venue": rng.choice(tuple(_VENUE_SECTIONS))}


def _block_cases(rng, count):
    for _ in range(count):
        yield {"booking_id": rng.choice(tuple(_RESERVED_BLOCKS))}


def _aisle_cases(rng, count):
    for _ in range(count):
        rows = []
        for _ in range(rng.randint(2, 5)):
            row = ["S"] * rng.randint(5, 12)
            for index in rng.sample(range(1, len(row) - 1), rng.randint(1, 3)):
                row[index] = "|"
            rows.append("".join(row))
        yield {"seating_map": "; ".join(rows)}


def _calculate_reserved_seat_ratio(capacity, reserved):
    return f"{int(reserved) / int(capacity):.2%}"


def _lookup_seating_section_map(venue):
    return _VENUE_SECTIONS[venue]


def _get_reserved_seat_block(booking_id):
    return _RESERVED_BLOCKS[booking_id]


def _count_aisle_seats(seating_map):
    total = 0
    for row in seating_map.split("; "):
        total += sum(
            seat == "S"
            and (row[index - 1 : index] == "|" or row[index + 1 : index + 2] == "|")
            for index, seat in enumerate(row)
        )
    return f"{total} seats"


SCHEMA = Schema(
    id="events_seat_availability",
    tools=(
        Tool(
            id="events_seat_availability",
            names=(
                "calculate_available_seats",
                "remaining_event_seats",
                "compute_unreserved_seats",
                "subtract_reserved_seats",
                "find_venue_seat_availability",
                "count_remaining_seats",
                "calculate_open_seats",
                "determine_seats_available",
                "compute_venue_seat_remainder",
                "find_unreserved_capacity",
            ),
            descriptions=(
                "Subtract reserved seats from capacity.",
                "Calculate the number of unreserved seats.",
                "Find available seats as total capacity minus reservations.",
                "Compute how many venue seats remain unreserved.",
                "Subtract the reserved count from the total seat count.",
                "Determine the remaining seats from capacity and reserved seats.",
                "Calculate open seats by removing reservations from capacity.",
                "Find the difference between total seats and reserved seats.",
                "Count available seats using capacity less reserved seats.",
                "Compute the unreserved portion of venue seating.",
            ),
            parameters=(
                Parameter(names=("capacity", "total_seats")),
                Parameter(names=("reserved", "reserved_seats")),
            ),
        ),
        Tool(
            id="calculate_reserved_seat_ratio",
            names=("calculate_reserved_seat_ratio",),
            descriptions=("Return the reserved share of all seats.",),
            parameters=(
                Parameter(("capacity",)),
                Parameter(("reserved",)),
            ),
        ),
        Tool(
            id="lookup_seating_section_map",
            names=("lookup_seating_section_map",),
            descriptions=("Find section labels on a venue seating map.",),
            parameters=(Parameter(("venue",)),),
        ),
        Tool(
            id="get_reserved_seat_block",
            names=("get_reserved_seat_block",),
            descriptions=("List seat numbers assigned to a booking.",),
            parameters=(Parameter(("booking_id",)),),
        ),
        Tool(
            id="count_aisle_seats",
            names=("count_aisle_seats",),
            descriptions=("Count seats beside an aisle on an input seating map.",),
            parameters=(Parameter(("seating_map",)),),
        ),
    ),
    tasks=(
        Task(
            id="availability",
            traces=(
                (
                    User(
                        (
                            "A venue has {capacity} seats, of which {reserved} are reserved. How many are available?",
                            "Calculate available seats as {capacity} total minus {reserved} reserved.",
                            "Of {capacity} venue seats, {reserved} are reserved. How many remain unreserved?",
                            "Find open seats when capacity is {capacity} and {reserved} seats are reserved.",
                            "The venue holds {capacity} people and has {reserved} reserved seats. Calculate the available seats.",
                            "Subtract {reserved} reserved seats from the venue's {capacity} seats. How many are left?",
                            "How many seats are available out of {capacity} if {reserved} are already reserved?",
                            "There are {capacity} seats in total and {reserved} reservations. Determine the unreserved seat count.",
                            "Compute remaining venue capacity in seats: {capacity} total, {reserved} reserved.",
                            "With {reserved} of {capacity} seats reserved, how many seats are still available?",
                            "A venue has capacity for {capacity} seats; {reserved} are reserved. Find the number of open seats.",
                            "What is the number of unreserved seats if the total is {capacity} and the reserved count is {reserved}?",
                        )
                    ),
                    Call("events_seat_availability"),
                    Assistant(("Available: {result}.", "{result} available.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_reserved_seat_ratio",
            traces=(
                (
                    User(
                        (
                            "{reserved} of the venue’s {capacity} seats are reserved. What percentage is that, to two decimal places?",
                            "Compute the occupied-by-reservation share: {capacity} total seats, {reserved} reserved. Give a percent to two decimals.",
                        )
                    ),
                    Call("calculate_reserved_seat_ratio"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="lookup_seating_section_map",
            traces=(
                (
                    User(
                        (
                            "What sections are labeled on the seating plan for sample venue {venue}?",
                            "List the seating section names for {venue} in the demo register.",
                        )
                    ),
                    Call("lookup_seating_section_map"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_venue_cases,
        ),
        Task(
            id="get_reserved_seat_block",
            traces=(
                (
                    User(
                        (
                            "Which individual seats belong to sample reservation {booking_id}?",
                            "List the seat numbers assigned to booking {booking_id} in the demonstration register.",
                        )
                    ),
                    Call("get_reserved_seat_block"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_block_cases,
        ),
        Task(
            id="count_aisle_seats",
            traces=(
                (
                    User(
                        (
                            "Seat map: {seating_map}. Semicolons separate rows, S is a seat, and | is an aisle. Count seats touching an aisle in their own row, counting each seat once.",
                            "For the rows {seating_map}, count each S that has | immediately to its left or right; do not cross semicolons.",
                        )
                    ),
                    Call("count_aisle_seats"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_aisle_cases,
        ),
    ),
)


SIMULATIONS = {
    "events_seat_availability": (prepare, resolve),
    "calculate_reserved_seat_ratio": (prepare, _calculate_reserved_seat_ratio),
    "lookup_seating_section_map": (direct_case, _lookup_seating_section_map),
    "get_reserved_seat_block": (direct_case, _get_reserved_seat_block),
    "count_aisle_seats": (direct_case, _count_aisle_seats),
}
