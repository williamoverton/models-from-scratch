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
        forecast = rng.randint(-5, 5)
        ids = rng.sample(range(10, 99), 3)
        thresholds = [
            forecast + rng.randint(1, 4),
            forecast,
            forecast - rng.randint(1, 4),
        ]
        rng.shuffle(thresholds)
        yield {
            "forecast": str(forecast),
            "beds": "; ".join(
                f"B-{bed}={threshold}" for bed, threshold in zip(ids, thresholds)
            ),
        }


def prepare(*, task_id, case):
    forecast = int(case["forecast"])
    entries = [entry.strip().split("=") for entry in case["beds"].split(";")]
    bed = next(bed for bed, threshold in entries if forecast < int(threshold))
    return Decision(fields=case, arguments={"bed": bed})


def resolve(bed):
    return f"Protection requested for {bed}"


def blanket_area_cases(rng, count):
    for _ in range(count):
        yield {
            "bed_width": f"{rng.randint(8, 30) / 10:g}",
            "bed_length": f"{rng.randint(20, 100) / 10:g}",
        }


def prepare_garden_lookup(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve_blanket_area(bed_width, bed_length):
    from decimal import Decimal

    return format((Decimal(bed_width) * Decimal(bed_length)).normalize(), "f")


GARDEN_LOWS = {
    ("G-18", "2026-03-20"): "-2 °C",
    ("G-18", "2026-03-21"): "1 °C",
    ("G-42", "2026-03-20"): "0 °C",
    ("G-42", "2026-03-21"): "-4 °C",
}


def garden_forecast_cases(rng, count):
    for _ in range(count):
        garden_id, night = rng.choice(tuple(GARDEN_LOWS))
        yield {"garden_id": garden_id, "night": night}


def resolve_garden_forecast(garden_id, night):
    return GARDEN_LOWS[garden_id, night]


COVER_STOCK = {
    ("north shed", "2 m by 3 m"): 7,
    ("north shed", "3 m by 5 m"): 0,
    ("potting room", "2 m by 3 m"): 3,
    ("potting room", "3 m by 5 m"): 5,
}


def cover_stock_cases(rng, count):
    for _ in range(count):
        storage_location, cover_size = rng.choice(tuple(COVER_STOCK))
        yield {"storage_location": storage_location, "cover_size": cover_size}


def resolve_cover_stock(storage_location, cover_size):
    return str(COVER_STOCK[storage_location, cover_size])


SCHEMA = Schema(
    id="agriculture_frost_protection",
    tools=(
        Tool(
            id="agriculture_frost_protection",
            names=(
                "request_frost_cover",
                "protect_crop_bed",
                "submit_frost_cover_request",
                "request_bed_cover",
                "cover_bed_for_frost",
                "flag_bed_for_protection",
                "schedule_bed_frost_cover",
                "send_crop_cover_request",
                "request_protective_bed_cover",
                "mark_bed_for_frost_cover",
            ),
            descriptions=(
                "Request frost protection for the supplied bed ID.",
                "Submit a bed ID for protective covering.",
                "Request a protective cover for the specified crop bed.",
                "Submit a frost-cover request using a bed identifier.",
                "Mark the supplied bed for frost protection.",
                "Send a covering request for the given bed ID.",
                "Register a request to protect the identified bed from frost.",
                "Request frost covering for one selected bed.",
                "Identify a bed to be covered against frost.",
                "Submit the selected crop bed for protective covering.",
            ),
            parameters=(Parameter(names=("bed", "bed_id")),),
        ),
        Tool(
            id="size_frost_blanket",
            names=("size_frost_blanket",),
            descriptions=(
                "Estimate blanket area for a bed from its width and length.",
            ),
            parameters=(
                Parameter(("bed_width",)),
                Parameter(("bed_length",)),
            ),
        ),
        Tool(
            id="read_garden_frost_forecast",
            names=("read_garden_frost_forecast",),
            descriptions=("Show forecast overnight lows for a garden.",),
            parameters=(
                Parameter(("garden_id",)),
                Parameter(("night",)),
            ),
        ),
        Tool(
            id="log_crop_cold_damage",
            names=("log_crop_cold_damage",),
            descriptions=("Record cold damage observed on a bed after a frost.",),
            parameters=(
                Parameter(("bed_id",)),
                Parameter(("damage_notes",)),
            ),
        ),
        Tool(
            id="check_cover_supply",
            names=("check_cover_supply",),
            descriptions=("Count available frost covers in the garden inventory.",),
            parameters=(
                Parameter(("storage_location",)),
                Parameter(("cover_size",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="protect",
            traces=(
                (
                    User(
                        (
                            "Forecast low is {forecast}°C. Cover the one bed where the low is strictly below its protection threshold; equality needs no cover. Beds are ID=threshold °C: {beds}.",
                            "Request cover for the bed whose threshold exceeds the {forecast}°C forecast, not one equal to it. Entries ID=threshold: {beds}.",
                            "Among these beds ({beds}, ID=threshold in °C), request frost cover for the one with a threshold above the forecast of {forecast}°C; equal temperatures do not qualify.",
                            "A low of {forecast}°C is expected. Which bed in {beds} needs a cover request? Each entry gives ID=threshold °C; cover only when the low is strictly less than that threshold.",
                            "Using {beds} as ID=protection threshold in °C, submit a cover request for the bed threatened by a {forecast}°C low. The forecast must be below, not equal to, the threshold.",
                            "Please request protective covering: the forecast is {forecast}°C and {beds} lists bed IDs with their thresholds in °C. Select only the threshold strictly greater than the forecast.",
                            "For the overnight low of {forecast}°C, cover the bed from {beds} whose ID=threshold °C entry has a higher threshold; a match at equality needs no cover.",
                            "One crop bed warrants a frost-cover request. Its threshold in {beds} (ID=threshold °C) exceeds the forecast low of {forecast}°C; equal values are excluded. Request the cover.",
                            "Compare the {forecast}°C forecast against the ID=threshold °C list {beds}. Request a cover for the bed only if the forecast falls strictly below its threshold, never when equal.",
                            "Send a frost cover request for the qualifying bed in {beds}. Entries pair each ID with its threshold in °C; the predicted low is {forecast}°C and must be strictly lower.",
                            "Which bed should be covered? At {forecast}°C, use {beds} (ID=threshold °C), select the threshold above the low rather than equal to it, and request cover.",
                            "The bed thresholds, in °C, are {beds} (ID=threshold). With {forecast}°C forecast, submit a cover request for the one whose threshold is strictly higher; equality does not count.",
                        )
                    ),
                    Call("agriculture_frost_protection"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="blanket_area",
            traces=(
                (
                    User(
                        (
                            "A bed is {bed_width} m wide and {bed_length} m long. What area of blanket covers it without any overhang?",
                            "How many square metres of frost fabric would cover a {bed_width} m by {bed_length} m garden bed edge to edge?",
                        )
                    ),
                    Call("size_frost_blanket"),
                    Assistant(("The blanket needs to cover {result} m².",)),
                ),
            ),
            cases=blanket_area_cases,
        ),
        Task(
            id="garden_forecast",
            traces=(
                (
                    User(
                        (
                            "What overnight low does the sample bulletin give for garden {garden_id} on the night of {night}?",
                            "For the night of {night}, tell me how cold garden {garden_id} is expected to get according to the fictional forecast.",
                        )
                    ),
                    Call("read_garden_frost_forecast"),
                    Assistant(("The forecast low is {result}.",)),
                ),
            ),
            cases=garden_forecast_cases,
        ),
        Task(
            id="cover_stock",
            traces=(
                (
                    User(
                        (
                            "How many {cover_size} frost covers are in {storage_location} according to the sample inventory?",
                            "Check {storage_location} in the fictional garden stock list: how many frost covers of size {cover_size} are available?",
                        )
                    ),
                    Call("check_cover_supply"),
                    Assistant(("{result} covers in stock.",)),
                ),
            ),
            cases=cover_stock_cases,
        ),
    ),
)


SIMULATIONS = {
    "agriculture_frost_protection": (prepare, resolve),
    "size_frost_blanket": (prepare_garden_lookup, resolve_blanket_area),
    "read_garden_frost_forecast": (prepare_garden_lookup, resolve_garden_forecast),
    "check_cover_supply": (prepare_garden_lookup, resolve_cover_stock),
}
