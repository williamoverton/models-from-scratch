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


LOCATIONS = {
    "S-101": "Freezer A, rack 1",
    "S-102": "Freezer B, rack 2",
    "S-103": "Refrigerator C, shelf 1",
    "S-104": "Freezer A, rack 3",
}


def cases(rng, count):
    for _ in range(count):
        yield {"sample": rng.choice(tuple(LOCATIONS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(sample):
    return LOCATIONS[sample]


CONTAINERS = {
    "S-101": "cryobox",
    "S-102": "sealed tube",
    "S-103": "screw-cap vial",
    "S-104": "snap-cap tube",
}
RETENTION_ENDS = {
    "S-101": "2027-03-31",
    "S-102": "2027-05-15",
    "S-103": "2027-07-01",
    "S-104": "2027-11-30",
}
TEMPERATURE_LOGS = {
    ("Freezer A", "2026-11-03"): (-21, -20, -20),
    ("Freezer A", "2026-11-04"): (-20, -19, -21),
    ("Freezer B", "2026-11-03"): (-19, -20, -19),
    ("Refrigerator C", "2026-11-04"): (4, 3, 4),
}
VACANCIES = {
    ("Freezer A", "1"): (2, 4),
    ("Freezer A", "3"): (1, 5, 6),
    ("Freezer B", "2"): (),
}


def container_cases(rng, count):
    for _ in range(count):
        yield {"sample_id": rng.choice(tuple(CONTAINERS))}


def resolve_container(sample_id):
    return CONTAINERS[sample_id]


def resolve_retention(sample_id):
    return RETENTION_ENDS[sample_id]


def temperature_cases(rng, count):
    for _ in range(count):
        unit_id, date = rng.choice(tuple(TEMPERATURE_LOGS))
        yield {"unit_id": unit_id, "date": date}


def resolve_temperature(unit_id, date):
    return ", ".join(f"{value} °C" for value in TEMPERATURE_LOGS[unit_id, date])


def vacancies_cases(rng, count):
    for _ in range(count):
        unit_id, rack_number = rng.choice(tuple(VACANCIES))
        yield {"unit_id": unit_id, "rack_number": rack_number}


def resolve_vacancies(unit_id, rack_number):
    return ", ".join(map(str, VACANCIES[unit_id, rack_number])) or "none"


SCHEMA = Schema(
    id="lab_sample_storage",
    tools=(
        Tool(
            id="lab_sample_storage",
            names=(
                "lookup_sample_storage",
                "find_sample_location",
                "get_sample_storage_location",
                "retrieve_sample_location",
                "lookup_sample_location_by_id",
                "find_recorded_sample_storage",
                "get_recorded_sample_location",
                "locate_lab_sample",
                "lookup_lab_sample_storage",
                "find_sample_storage_by_id",
            ),
            descriptions=(
                "Look up a sample's recorded storage location by sample ID.",
                "Find the recorded storage location for a sample.",
                "Retrieve the storage location associated with a sample ID.",
                "Locate a laboratory sample using its recorded ID.",
                "Get the recorded freezer or refrigerator location for a sample.",
                "Find where a specified lab sample is stored.",
                "Look up the storage record for a sample identifier.",
                "Return the recorded storage location of the selected sample.",
                "Retrieve a sample's recorded freezer rack or refrigerator shelf.",
                "Find the storage location corresponding to a laboratory sample ID.",
            ),
            parameters=(Parameter(names=("sample", "sample_id")),),
        ),
        Tool(
            id="read_storage_temperature_log",
            names=("read_storage_temperature_log",),
            descriptions=(
                "Retrieve recorded temperatures for a storage unit on a date.",
            ),
            parameters=(Parameter(("unit_id",)), Parameter(("date",))),
        ),
        Tool(
            id="lookup_sample_container_type",
            names=("lookup_sample_container_type",),
            descriptions=("Find the container type on file for a sample ID.",),
            parameters=(Parameter(("sample_id",)),),
        ),
        Tool(
            id="list_rack_vacancies",
            names=("list_rack_vacancies",),
            descriptions=("List empty positions in a specified storage rack.",),
            parameters=(Parameter(("unit_id",)), Parameter(("rack_number",))),
        ),
        Tool(
            id="get_sample_retention_date",
            names=("get_sample_retention_date",),
            descriptions=(
                "Read the scheduled retention end date from a sample record.",
            ),
            parameters=(Parameter(("sample_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="location",
            traces=(
                (
                    User(
                        (
                            "Recorded storage: S-101=Freezer A, rack 1; S-102=Freezer B, rack 2; S-103=Refrigerator C, shelf 1; S-104=Freezer A, rack 3. Where is sample {sample}?",
                            "Find the recorded location of {sample}: S-101 Freezer A rack 1; S-102 Freezer B rack 2; S-103 Refrigerator C shelf 1; S-104 Freezer A rack 3.",
                            "Where is {sample} stored? Records: S-101=Freezer A rack 1; S-102=Freezer B rack 2; S-103=Refrigerator C shelf 1; S-104=Freezer A rack 3.",
                            "Locate sample {sample} using S-101=Freezer A rack 1, S-102=Freezer B rack 2, S-103=Refrigerator C shelf 1, and S-104=Freezer A rack 3.",
                            "The storage records are S-101: Freezer A rack 1; S-102: Freezer B rack 2; S-103: Refrigerator C shelf 1; S-104: Freezer A rack 3. Give the location of {sample}.",
                            "For sample {sample}, report its recorded storage: S-101 in Freezer A rack 1; S-102 in Freezer B rack 2; S-103 in Refrigerator C shelf 1; S-104 in Freezer A rack 3.",
                            "Which location corresponds to {sample}? S-101 is Freezer A rack 1, S-102 is Freezer B rack 2, S-103 is Refrigerator C shelf 1, and S-104 is Freezer A rack 3.",
                            "Look up {sample} in these storage mappings: S-101=Freezer A rack 1; S-102=Freezer B rack 2; S-103=Refrigerator C shelf 1; S-104=Freezer A rack 3.",
                            "Sample locations: S-101 at Freezer A rack 1, S-102 at Freezer B rack 2, S-103 at Refrigerator C shelf 1, S-104 at Freezer A rack 3. Find {sample}.",
                            "From S-101=Freezer A rack 1; S-102=Freezer B rack 2; S-103=Refrigerator C shelf 1; S-104=Freezer A rack 3, identify the storage location of {sample}.",
                            "Give the freezer or refrigerator location for {sample} according to these records: S-101 Freezer A rack 1; S-102 Freezer B rack 2; S-103 Refrigerator C shelf 1; S-104 Freezer A rack 3.",
                            "Using S-101 at Freezer A rack 1, S-102 at Freezer B rack 2, S-103 at Refrigerator C shelf 1, and S-104 at Freezer A rack 3, find where {sample} is stored.",
                        )
                    ),
                    Call("lab_sample_storage"),
                    Assistant(
                        ("The sample is at {result}.", "Recorded location: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="container",
            traces=(
                (
                    User(
                        (
                            "What kind of container is listed on the record for sample {sample_id}?",
                            "For {sample_id}, tell me what it was put in, not which shelf holds it.",
                        )
                    ),
                    Call("lookup_sample_container_type"),
                    Assistant(
                        (
                            "Recorded container: {result}.",
                            "The container on file is a {result}.",
                        )
                    ),
                ),
            ),
            cases=container_cases,
        ),
        Task(
            id="retention",
            traces=(
                (
                    User(
                        (
                            "What is the scheduled end of retention for sample {sample_id}?",
                            "Give the date on which the storage record says retention ends for {sample_id}.",
                        )
                    ),
                    Call("get_sample_retention_date"),
                    Assistant(
                        ("Retention ends on {result}.", "Scheduled end date: {result}.")
                    ),
                ),
            ),
            cases=container_cases,
        ),
        Task(
            id="temperature",
            traces=(
                (
                    User(
                        (
                            "What temperatures were recorded for {unit_id} on {date}?",
                            "Read the three archived readings for {unit_id} dated {date}, in log order.",
                        )
                    ),
                    Call("read_storage_temperature_log"),
                    Assistant(
                        ("Recorded temperatures: {result}.", "The log shows {result}.")
                    ),
                ),
            ),
            cases=temperature_cases,
        ),
        Task(
            id="vacancies",
            traces=(
                (
                    User(
                        (
                            "Which positions are open in rack {rack_number} of {unit_id}?",
                            "Check {unit_id}, rack {rack_number}: what slot numbers are empty?",
                        )
                    ),
                    Call("list_rack_vacancies"),
                    Assistant(("Empty positions: {result}.", "Vacancies: {result}.")),
                ),
            ),
            cases=vacancies_cases,
        ),
    ),
)


SIMULATIONS = {
    "lab_sample_storage": (prepare, resolve),
    "lookup_sample_container_type": (direct_case, resolve_container),
    "get_sample_retention_date": (direct_case, resolve_retention),
    "read_storage_temperature_log": (direct_case, resolve_temperature),
    "list_rack_vacancies": (direct_case, resolve_vacancies),
}
