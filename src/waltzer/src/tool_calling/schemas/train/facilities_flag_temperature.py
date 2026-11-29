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
        low = rng.randint(17, 20)
        high = rng.randint(23, 26)
        names = rng.sample(("Ash", "Birch", "Cedar", "Elm", "Fir", "Maple"), 3)
        bad = rng.randrange(3)
        readings = [rng.randint(low, high) for _ in names]
        readings[bad] = rng.choice((low - rng.randint(1, 4), high + rng.randint(1, 4)))
        yield {
            "low": str(low),
            "high": str(high),
            "readings": ", ".join(
                f"{name}={value}" for name, value in zip(names, readings)
            ),
        }


def prepare(*, task_id, case):
    readings = (entry.split("=") for entry in case["readings"].split(", "))
    room = next(
        name
        for name, value in readings
        if not int(case["low"]) <= int(value) <= int(case["high"])
    )
    return Decision(fields=case, arguments={"room": room})


def resolve(room):
    return f"Flagged room: {room}."


_SENSOR_TIMESTAMPS = {
    "Ash": "2026-11-02T09:05:00Z",
    "Birch": "2026-11-02T09:10:00Z",
    "Cedar": "2026-11-02T08:50:00Z",
    "Elm": "2026-11-01T18:20:00Z",
}


def _band_cases(rng, count):
    for _ in range(count):
        low = rng.randint(15, 22)
        yield {"low": str(low), "high": str(rng.randint(low + 1, 30))}


def _at_limit_cases(rng, count):
    for case in _band_cases(rng, count):
        low, high = int(case["low"]), int(case["high"])
        names = rng.sample(("Ash", "Birch", "Cedar", "Elm", "Fir", "Maple"), 3)
        values = [
            rng.choice((low, high, rng.randint(low - 3, high + 3))) for _ in names
        ]
        yield {
            **case,
            "readings": ", ".join(
                f"{name}={value}" for name, value in zip(names, values)
            ),
        }


def _fahrenheit_cases(rng, count):
    for _ in range(count):
        yield {"reading_c": str(rng.randint(5, 40))}


def _sensor_cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(_SENSOR_TIMESTAMPS))}


def _count_room_readings_at_limit(readings, low, high):
    limits = {int(low), int(high)}
    count = sum(int(entry.split("=")[1]) in limits for entry in readings.split(", "))
    return f"{count} readings"


def _convert_room_reading_to_fahrenheit(reading_c):
    return f"{int(reading_c) * 9 / 5 + 32:.1f} °F"


def _calculate_comfort_band_width(low, high):
    return f"{int(high) - int(low)} °C"


def _read_room_sensor_timestamp(room):
    return _SENSOR_TIMESTAMPS[room]


SCHEMA = Schema(
    id="facilities_flag_temperature",
    tools=(
        Tool(
            id="facilities_flag_temperature",
            names=(
                "flag_room_temperature",
                "mark_room_for_temperature_review",
                "flag_temperature_review",
                "mark_room_temperature_check",
                "record_temperature_flag",
                "report_room_temperature_flag",
                "flag_room_for_review",
                "register_temperature_review_room",
                "identify_room_for_temperature_check",
                "set_room_temperature_review",
            ),
            descriptions=(
                "Flag a room for temperature review by name.",
                "Mark the specified room for a temperature check.",
                "Record the named room as flagged for temperature review.",
                "Report a room selected for a temperature check.",
                "Flag the supplied room name for temperature review.",
                "Identify the room to be reviewed for temperature.",
                "Mark a named room for temperature-related attention.",
                "Return a temperature-review flag for the specified room.",
                "Register the room name for a temperature check.",
                "Record which room should receive a temperature review.",
            ),
            parameters=(Parameter(names=("room", "room_name")),),
        ),
        Tool(
            id="convert_room_reading_to_fahrenheit",
            names=("convert_room_reading_to_fahrenheit",),
            descriptions=("Convert one Celsius room reading to Fahrenheit.",),
            parameters=(Parameter(("reading_c",)),),
        ),
        Tool(
            id="calculate_comfort_band_width",
            names=("calculate_comfort_band_width",),
            descriptions=("Find the width of the acceptable temperature band.",),
            parameters=(
                Parameter(("low",)),
                Parameter(("high",)),
            ),
        ),
        Tool(
            id="read_room_sensor_timestamp",
            names=("read_room_sensor_timestamp",),
            descriptions=("Find when a room sensor last reported.",),
            parameters=(Parameter(("room",)),),
        ),
        Tool(
            id="count_room_readings_at_limit",
            names=("count_room_readings_at_limit",),
            descriptions=("Count readings equal to either accepted limit.",),
            parameters=(
                Parameter(("readings",)),
                Parameter(("low",)),
                Parameter(("high",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Room temperatures in Celsius: {readings}. The acceptable range is {low} to {high}, inclusive. Flag the room outside that range.",
                            "Flag the room with a temperature below {low} C or above {high} C: {readings}. Both limits are acceptable.",
                            "From Celsius readings {readings}, flag the room outside the inclusive {low} to {high} range.",
                            "Which room should be flagged in {readings}? Temperatures from {low} to {high} Celsius, including both endpoints, are acceptable.",
                            "Review {readings} in Celsius and flag the room below {low} or above {high}; readings exactly at either limit are acceptable.",
                            "Flag the room whose Celsius reading in {readings} lies outside [{low}, {high}], with both limits included.",
                            "Temperatures: {readings} Celsius. Identify and flag the room not within {low}–{high}, inclusive.",
                            "Using {readings} as Celsius temperatures, flag the room outside the acceptable inclusive bounds of {low} and {high}.",
                            "Find the room in {readings} that needs a temperature review: values under {low} or over {high} Celsius are unacceptable, but the limits themselves are fine.",
                            "Given {readings} in Celsius, mark the room whose temperature is not between {low} and {high} inclusive.",
                            "Flag the out-of-range room from {readings}; the allowed Celsius range includes both {low} and {high}.",
                            "For the Celsius room readings {readings}, flag the room below {low} or above {high}. Both boundary temperatures are allowed.",
                        )
                    ),
                    Call("facilities_flag_temperature"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_room_readings_at_limit",
            traces=(
                (
                    User(
                        (
                            "Room readings in Celsius: {readings}. The acceptable range is {low}–{high} °C. How many are exactly at either endpoint? Don’t flag any rooms.",
                            "With limits of {low} and {high} °C, count only the entries in {readings} equal to one of those limits.",
                        )
                    ),
                    Call("count_room_readings_at_limit"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_at_limit_cases,
        ),
        Task(
            id="convert_room_reading_to_fahrenheit",
            traces=(
                (
                    User(
                        (
                            "A room measures {reading_c} °C. What is that in Fahrenheit, to one decimal place?",
                            "Express the {reading_c} °C room reading in °F and round to tenths.",
                        )
                    ),
                    Call("convert_room_reading_to_fahrenheit"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_fahrenheit_cases,
        ),
        Task(
            id="calculate_comfort_band_width",
            traces=(
                (
                    User(
                        (
                            "An acceptable room is between {low} and {high} °C. How wide is that range in degrees?",
                            "Find the span from {low} °C to {high} °C, without classifying any rooms.",
                        )
                    ),
                    Call("calculate_comfort_band_width"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_band_cases,
        ),
        Task(
            id="read_room_sensor_timestamp",
            traces=(
                (
                    User(
                        (
                            "When did {room}’s sensor last produce a reading in the sample log?",
                            "Give the latest report timestamp recorded for {room} in the demo temperature register.",
                        )
                    ),
                    Call("read_room_sensor_timestamp"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_sensor_cases,
        ),
    ),
)


SIMULATIONS = {
    "facilities_flag_temperature": (prepare, resolve),
    "count_room_readings_at_limit": (direct_case, _count_room_readings_at_limit),
    "convert_room_reading_to_fahrenheit": (
        direct_case,
        _convert_room_reading_to_fahrenheit,
    ),
    "calculate_comfort_band_width": (direct_case, _calculate_comfort_band_width),
    "read_room_sensor_timestamp": (direct_case, _read_room_sensor_timestamp),
}
