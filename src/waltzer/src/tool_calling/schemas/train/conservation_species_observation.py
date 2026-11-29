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
        species = rng.sample(("heron", "otter", "fox", "badger", "deer"), 3)
        locations = rng.sample(
            ("Marsh", "North Wood", "Riverbank", "Meadow", "Pond"), 3
        )
        dates = rng.sample(tuple(f"2026-04-{day:02d}" for day in range(1, 29)), 3)
        records = "; ".join(
            f"{name}: {location}, {date}"
            for name, location, date in zip(species, locations, dates)
        )
        yield {"species": rng.choice(species), "records": records}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(species, records):
    observations = dict(record.split(": ") for record in records.split("; "))
    return f"{species}: {observations[species]}"


TAXONOMY = {
    "grey heron": "Ardea cinerea (Ardeidae)",
    "Eurasian otter": "Lutra lutra (Mustelidae)",
    "red fox": "Vulpes vulpes (Canidae)",
    "European badger": "Meles meles (Mustelidae)",
    "red deer": "Cervus elaphus (Cervidae)",
}
REVIEW_STATUS = {
    "OBS-104": "verified",
    "OBS-118": "awaiting photo review",
    "OBS-203": "needs a second reviewer",
    "OBS-267": "rejected: duplicate entry",
}


def count_cases(rng, count):
    names = ("heron", "otter", "fox", "badger", "deer")
    locations = ("Marsh", "North Wood", "Riverbank", "Meadow", "Pond")
    for _ in range(count):
        species = rng.choice(names)
        records = "; ".join(
            f"{rng.choice(names)}: {rng.choice(locations)}, 2026-04-{day:02d}"
            for day in rng.sample(range(1, 29), rng.randint(3, 8))
        )
        yield {"species": species, "records": records}


def resolve_count(species, records):
    return str(sum(entry.split(": ", 1)[0] == species for entry in records.split("; ")))


def taxonomy_cases(rng, count):
    for _ in range(count):
        yield {"species": rng.choice(tuple(TAXONOMY))}


def resolve_taxonomy(species):
    return TAXONOMY[species]


def review_cases(rng, count):
    for _ in range(count):
        yield {"observation_id": rng.choice(tuple(REVIEW_STATUS))}


def resolve_review(observation_id):
    return REVIEW_STATUS[observation_id]


SEASONAL_RANGE = {
    "heron": {
        "spring": "shallow water and reed margins",
        "winter": "open water and tidal channels",
    },
    "otter": {
        "spring": "connected rivers and wetlands",
        "winter": "unfrozen river reaches and estuaries",
    },
    "fox": {
        "spring": "woodland edges and hedgerows",
        "winter": "mixed farmland and woodland edges",
    },
    "deer": {
        "spring": "woodland margins and open grassland",
        "winter": "sheltered woods and scrub",
    },
}


def seasonal_cases(rng, count):
    for _ in range(count):
        species = rng.choice(tuple(SEASONAL_RANGE))
        yield {"species": species, "season": rng.choice(tuple(SEASONAL_RANGE[species]))}


def resolve_seasonal_range(species, season):
    return SEASONAL_RANGE[species][season]


SCHEMA = Schema(
    id="conservation_species_observation",
    tools=(
        Tool(
            id="conservation_species_observation",
            names=(
                "lookup_species_observation",
                "get_observation_details",
                "find_species_sighting",
                "retrieve_species_observation",
                "query_observation_records",
                "find_recorded_species_location",
                "lookup_species_sighting_details",
                "get_species_observation_record",
                "resolve_species_observation",
                "find_species_observation_date",
            ),
            descriptions=(
                "Look up the location and date of a species observation.",
                "Find an observation's recorded location and date.",
                "Find the named species in the supplied records and return its location and date.",
                "Retrieve the recorded observation details for the specified species.",
                "Query the supplied species records for the matching location and date.",
                "Return the species and its recorded place and observation date.",
                "Look up a species in the provided observation list.",
                "Identify where and when the named species was observed from the records.",
                "Find the location and date associated with the specified species.",
                "Extract the matching species observation from the supplied records.",
            ),
            parameters=(
                Parameter(names=("species", "species_name")),
                Parameter(names=("records", "observations")),
            ),
        ),
        Tool(
            id="count_species_obs_records",
            names=("count_species_obs_records",),
            descriptions=(
                "Count matching entries without returning their field details.",
            ),
            parameters=(
                Parameter(("species",)),
                Parameter(("records",)),
            ),
        ),
        Tool(
            id="lookup_species_taxonomy",
            names=("lookup_species_taxonomy",),
            descriptions=("Return a species' family and scientific name.",),
            parameters=(Parameter(("species",)),),
        ),
        Tool(
            id="read_species_seasonal_range",
            names=("read_species_seasonal_range",),
            descriptions=(
                "Summarize a species' expected seasonal range, not its recorded sightings.",
            ),
            parameters=(
                Parameter(("species",)),
                Parameter(("season",)),
            ),
        ),
        Tool(
            id="check_observation_review_status",
            names=("check_observation_review_status",),
            descriptions=(
                "Return the verification status of an observation by record ID.",
            ),
            parameters=(Parameter(("observation_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="lookup",
            traces=(
                (
                    User(
                        (
                            "Find the location and date of the {species} observation: {records}.",
                            "Where and when was {species} observed? Records: {records}.",
                            "From the observation records {records}, retrieve the place and date associated with {species}.",
                            "The field log reads {records}. Look up {species} and give its observation location and date.",
                            "Using {records}, identify where and on what date the {species} was recorded.",
                            "Find the entry for {species} in {records}; report both its location and observation date.",
                            "An observation list contains {records}. What location and date does it record for {species}?",
                            "Locate the {species} sighting in these records: {records}. Return where and when it occurred.",
                            "For the species {species}, extract the recorded date and location from {records}.",
                            "Which place and date are paired with {species} in the observation log {records}?",
                            "Consult {records} for the {species} record and provide its observation location and date.",
                            "Report when and where {species} was seen, based on these observation records: {records}.",
                        )
                    ),
                    Call("conservation_species_observation"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count",
            traces=(
                (
                    User(
                        (
                            "How many of these field log entries are for {species}? {records}.",
                            "The log is {records}. Give just the number of {species} sightings in it.",
                        )
                    ),
                    Call("count_species_obs_records"),
                    Assistant(("Matching entries: {result}.",)),
                ),
            ),
            cases=count_cases,
        ),
        Task(
            id="taxonomy",
            traces=(
                (
                    User(
                        (
                            "What scientific name and family should I record for {species}?",
                            "For the reference index, give the Latin binomial and family of {species}.",
                        )
                    ),
                    Call("lookup_species_taxonomy"),
                    Assistant(("The taxonomic entry is {result}.",)),
                ),
            ),
            cases=taxonomy_cases,
        ),
        Task(
            id="review",
            traces=(
                (
                    User(
                        (
                            "Has observation {observation_id} been verified in the sample review log?",
                            "What does the verification log say about record {observation_id}?",
                        )
                    ),
                    Call("check_observation_review_status"),
                    Assistant(("Review status: {result}.",)),
                ),
            ),
            cases=review_cases,
        ),
        Task(
            id="seasonal_range",
            traces=(
                (
                    User(
                        (
                            "What broad habitat does the sample range guide associate with {species} in {season}, without using individual sightings?",
                            "Use the sample reference guide to tell me what habitat types are expected to hold {species} during {season}.",
                        )
                    ),
                    Call("read_species_seasonal_range"),
                    Assistant(("Expected habitat in the guide: {result}.",)),
                ),
            ),
            cases=seasonal_cases,
        ),
    ),
)


SIMULATIONS = {
    "conservation_species_observation": (prepare, resolve),
    "count_species_obs_records": (direct_case, resolve_count),
    "lookup_species_taxonomy": (direct_case, resolve_taxonomy),
    "check_observation_review_status": (direct_case, resolve_review),
    "read_species_seasonal_range": (direct_case, resolve_seasonal_range),
}
