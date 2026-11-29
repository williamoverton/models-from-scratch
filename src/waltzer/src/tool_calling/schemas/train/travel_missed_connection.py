from datetime import datetime, timedelta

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
        arrival = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 24 * 60))
        minimum = rng.randint(15, 90)
        ids = rng.sample(range(100, 999), 3)
        intervals = [rng.randrange(minimum), minimum, minimum + rng.randint(1, 120)]
        rng.shuffle(intervals)
        entries = list(zip(ids, intervals))
        rng.shuffle(entries)
        yield {
            "arrival": arrival.isoformat(timespec="minutes"),
            "minimum": str(minimum),
            "connections": "; ".join(
                f"C-{connection}={(arrival + timedelta(minutes=interval)).isoformat(timespec='minutes')}"
                for connection, interval in entries
            ),
        }


def prepare(*, task_id, case):
    arrival = datetime.fromisoformat(case["arrival"])
    minimum = timedelta(minutes=int(case["minimum"]))
    entries = [entry.strip().split("=") for entry in case["connections"].split(";")]
    connection = next(
        identifier
        for identifier, departure in entries
        if datetime.fromisoformat(departure) - arrival < minimum
    )
    return Decision(fields=case, arguments={"connection": connection})


def resolve(connection):
    return f"Flagged connection: {connection}"


# Sample walking distances in meters from each gate to a single shared junction.
GATE_DISTANCE = {"A1": 80, "A2": 120, "B1": 200, "B2": 360, "C1": 440}
REBOOKING_RULES = {
    "C-132": "One date change is allowed before departure; pay any fare difference",
    "C-247": "Changes are allowed until two hours before departure for $15 plus any fare difference",
    "C-512": "Voluntary changes are not allowed",
    "C-863": "Change before departure without a fee; a lower replacement fare is not refunded",
}


def ready_time_cases(rng, count):
    for _ in range(count):
        day = datetime(2026, 1, 1) + timedelta(days=rng.randrange(365))
        minute = rng.choice(
            (rng.randrange(6 * 60, 22 * 60), rng.randrange(23 * 60 + 20, 24 * 60))
        )
        arrival = day + timedelta(minutes=minute)
        yield {
            "arrival": arrival.isoformat(timespec="minutes"),
            "minimum": str(rng.randint(15, 90)),
        }


def gate_walk_cases(rng, count):
    for _ in range(count):
        arrival_gate, departure_gate = rng.sample(tuple(GATE_DISTANCE), 2)
        yield {"arrival_gate": arrival_gate, "departure_gate": departure_gate}


def departure_order_cases(rng, count):
    for _ in range(count):
        arrival = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 24 * 60))
        ids = rng.sample(range(100, 999), 3)
        offsets = [
            rng.choice((-rng.randint(1, 90), rng.randint(1, 90))),
            0,
            rng.randint(1, 90),
        ]
        entries = list(zip(ids, offsets))
        rng.shuffle(entries)
        yield {
            "arrival": arrival.isoformat(timespec="minutes"),
            "connections": "; ".join(
                f"C-{identifier}={(arrival + timedelta(minutes=offset)).isoformat(timespec='minutes')}"
                for identifier, offset in entries
            ),
        }


def rebooking_cases(rng, count):
    for _ in range(count):
        yield {"connection": rng.choice(tuple(REBOOKING_RULES))}


def resolve_calculate_transfer_ready_time(arrival, minimum):
    ready = datetime.fromisoformat(arrival) + timedelta(minutes=int(minimum))
    return ready.isoformat(timespec="minutes")


def resolve_preview_connection_gate_walk(arrival_gate, departure_gate):
    distance = GATE_DISTANCE[arrival_gate] + GATE_DISTANCE[departure_gate]
    return f"{(distance + 79) // 80} minutes"


def resolve_flag_departure_before_arrival(arrival, connections):
    entries = (entry.strip().split("=", 1) for entry in connections.split(";"))
    flagged = [identifier for identifier, departure in entries if departure < arrival]
    return ", ".join(flagged) if flagged else "none"


def resolve_list_rebooking_fare_conditions(connection):
    return REBOOKING_RULES[connection]


SCHEMA = Schema(
    id="travel_missed_connection_flag",
    tools=(
        Tool(
            id="travel_missed_connection_flag",
            names=(
                "flag_connection",
                "mark_connection_for_review",
                "flag_connection_for_review",
                "report_flagged_connection",
                "report_connection_review",
                "show_connection_review",
                "flag_selected_connection",
                "return_flagged_connection",
                "show_connection_id",
                "flag_connection_id",
            ),
            descriptions=(
                "Flag the specified connection for review.",
                "Mark a connection identifier for review.",
                "Report the given connection as flagged.",
                "Return a review flag for the supplied connection.",
                "Flag a connection by its identifier.",
                "Mark the selected connection for review.",
                "Identify the supplied connection as flagged for review.",
                "Report the specified connection as needing review.",
                "Report a review flag for a connection identifier.",
                "Flag the provided connection identifier.",
            ),
            parameters=(Parameter(names=("connection", "connection_id")),),
        ),
        Tool(
            id="calculate_transfer_ready_time",
            names=("calculate_transfer_ready_time",),
            descriptions=(
                "Return the earliest feasible onward boarding time without choosing a connection.",
            ),
            parameters=(Parameter(("arrival",)), Parameter(("minimum",))),
        ),
        Tool(
            id="preview_connection_gate_walk",
            names=("preview_connection_gate_walk",),
            descriptions=("Estimate the walk time between two departure gates.",),
            parameters=(Parameter(("arrival_gate",)), Parameter(("departure_gate",))),
        ),
        Tool(
            id="flag_departure_before_arrival",
            names=("flag_departure_before_arrival",),
            descriptions=(
                "Flag an onward departure only if it is scheduled before the incoming arrival.",
            ),
            parameters=(Parameter(("arrival",)), Parameter(("connections",))),
        ),
        Tool(
            id="list_rebooking_fare_conditions",
            names=("list_rebooking_fare_conditions",),
            descriptions=(
                "List the fare rules for voluntary rebooking of a named connection.",
            ),
            parameters=(Parameter(("connection",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Arrival is {arrival}. Flag the connection that cannot be made with a minimum transfer interval of {minimum} minutes. Departures are ID=time: {connections}. All times share a timezone; exactly the minimum is sufficient.",
                            "From departures {connections} (ID=time), flag the one missed after arrival at {arrival}: at least {minimum} minutes must elapse before departure. All times use the same timezone.",
                            "Arrival: {arrival}; minimum transfer: {minimum} minutes. Flag the unmakeable connection among ID=time departures {connections}; all times share a timezone and equality is sufficient.",
                            "Among {connections} (ID=time), flag the connection departing less than {minimum} minutes after {arrival}; all timestamps share a timezone.",
                            "Which connection in {connections} (ID=time) misses the {minimum}-minute minimum after {arrival}? Flag it; times use one timezone and exactly the minimum works.",
                            "Review departures {connections}, formatted ID=time. After arriving at {arrival}, flag the one with under {minimum} minutes to transfer; timezone is common.",
                            "Flag the connection with insufficient transfer time: arrival {arrival}, departures ID=time {connections}, minimum {minimum} minutes inclusive; all times are in the same timezone.",
                            "Using same-timezone times, flag the departure ID from {connections} (ID=time) whose interval after {arrival} is shorter than {minimum} minutes.",
                            "At {arrival} the traveler arrives. From {connections} (ID=time), flag the connection leaving before {minimum} minutes have elapsed; all times share a timezone.",
                            "The transfer minimum is {minimum} minutes, including equality. Flag the missed connection from {connections} (ID=time) after arrival {arrival}; timestamps share a timezone.",
                            "For arrival {arrival}, which ID in {connections} (ID=time) has a transfer shorter than {minimum} minutes? Flag it; all times use the same timezone.",
                            "Identify and flag the connection not meeting a {minimum}-minute transfer from {arrival}, using the same-timezone ID=time departures {connections}; equality meets the requirement.",
                        )
                    ),
                    Call("travel_missed_connection_flag"),
                    Assistant(("{result}.", "Review recorded for {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_transfer_ready_time",
            traces=(
                (
                    User(
                        (
                            "I arrive at {arrival} and need {minimum} minutes to transfer. What is the earliest local date and time I can board onward?",
                            "Add a minimum transfer of {minimum} minutes to arrival at {arrival}. Give the full timestamp, including any change of date.",
                        )
                    ),
                    Call("calculate_transfer_ready_time"),
                    Assistant(
                        (
                            "You can board from {result}.",
                            "Earliest onward boarding timestamp: {result}.",
                        )
                    ),
                ),
            ),
            cases=ready_time_cases,
        ),
        Task(
            id="preview_connection_gate_walk",
            traces=(
                (
                    User(
                        (
                            "Walking via the shared junction at 80 meters per minute, how long would it take to get from gate {arrival_gate} to gate {departure_gate} in the sample terminal? Round up to a whole minute.",
                            "Estimate the walk from {arrival_gate} to {departure_gate} through the sample terminal’s shared junction. Use 80 meters per minute and round up.",
                        )
                    ),
                    Call("preview_connection_gate_walk"),
                    Assistant(
                        (
                            "The estimated walk takes {result}.",
                            "Sample gate-to-gate walk: {result}.",
                        )
                    ),
                ),
            ),
            cases=gate_walk_cases,
        ),
        Task(
            id="flag_departure_before_arrival",
            traces=(
                (
                    User(
                        (
                            "Arrival is {arrival}; onward entries are ID=time: {connections}. Flag only departures strictly before arrival, or say none. Do not apply a transfer buffer.",
                            "Using same-timezone departures {connections}, report any departure ID scheduled before {arrival}. A departure at the arrival time is not the error being checked.",
                        )
                    ),
                    Call("flag_departure_before_arrival"),
                    Assistant(
                        (
                            "Departures flagged for being earlier than arrival: {result}.",
                            "Pre-arrival schedule flags: {result}.",
                        )
                    ),
                ),
            ),
            cases=departure_order_cases,
        ),
        Task(
            id="list_rebooking_fare_conditions",
            traces=(
                (
                    User(
                        (
                            "What rules apply if I voluntarily change sample connection {connection}?",
                            "Give the sample fare conditions for voluntarily rebooking connection {connection}.",
                        )
                    ),
                    Call("list_rebooking_fare_conditions"),
                    Assistant(("Sample rebooking rules: {result}.", "{result}.")),
                ),
            ),
            cases=rebooking_cases,
        ),
    ),
)


SIMULATIONS = {
    "travel_missed_connection_flag": (prepare, resolve),
    "calculate_transfer_ready_time": (
        direct_case,
        resolve_calculate_transfer_ready_time,
    ),
    "preview_connection_gate_walk": (direct_case, resolve_preview_connection_gate_walk),
    "flag_departure_before_arrival": (
        direct_case,
        resolve_flag_departure_before_arrival,
    ),
    "list_rebooking_fare_conditions": (
        direct_case,
        resolve_list_rebooking_fare_conditions,
    ),
}
