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


LOCATIONS = {
    "P1": "Oak School",
    "P2": "River Hall",
    "P3": "Hill Library",
    "P4": "Pine Center",
}


def cases(rng, count):
    for _ in range(count):
        yield {"precinct": rng.choice(tuple(LOCATIONS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(precinct):
    return LOCATIONS[precinct]


POLLING_HOURS = {
    ("Oak School", "2026-11-03"): "07:00–20:00",
    ("Oak School", "2026-05-12"): "08:00–19:00",
    ("River Hall", "2026-11-03"): "07:30–20:00",
    ("Hill Library", "2026-11-03"): "06:30–19:30",
    ("Pine Center", "2026-05-12"): "08:00–18:00",
}


def polling_hours_cases(rng, count):
    for _ in range(count):
        site_name, election_date = rng.choice(tuple(POLLING_HOURS))
        yield {"site_name": site_name, "election_date": election_date}


def resolve_polling_hours(site_name, election_date):
    return POLLING_HOURS[site_name, election_date]


BALLOT_RACES = {
    ("P1", "spring special election"): "library trustee and school board",
    ("P2", "spring special election"): "school board",
    ("P1", "autumn municipal election"): "mayor and ward council",
    ("P3", "autumn municipal election"): "mayor and park board",
    ("P4", "autumn municipal election"): "mayor, ward council, and park board",
}


def sample_ballot_cases(rng, count):
    for _ in range(count):
        precinct, election = rng.choice(tuple(BALLOT_RACES))
        yield {"precinct": precinct, "election": election}


def resolve_sample_ballot(precinct, election):
    return BALLOT_RACES[precinct, election]


TURNOUT = {
    ("P1", "2022"): 441,
    ("P1", "2024"): 607,
    ("P2", "2022"): 315,
    ("P2", "2024"): 502,
    ("P3", "2022"): 537,
    ("P4", "2024"): 812,
}


def precinct_turnout_cases(rng, count):
    for _ in range(count):
        precinct, election_year = rng.choice(tuple(TURNOUT))
        yield {"precinct": precinct, "election_year": election_year}


def resolve_precinct_turnout(precinct, election_year):
    return str(TURNOUT[precinct, election_year])


BALLOT_DROPBOXES = {
    "Alderbank": "the Alderbank Arts Annex west entrance",
    "Birchmere": "the Birchmere Market Square information kiosk",
    "Cedar Hollow": "the Cedar Hollow Library courtyard",
    "Willow Reach": "the Willow Reach Civic Pavilion lobby",
}


def ballot_dropbox_cases(rng, count):
    for _ in range(count):
        yield {"neighborhood": rng.choice(tuple(BALLOT_DROPBOXES))}


def resolve_ballot_dropbox(neighborhood):
    return BALLOT_DROPBOXES[neighborhood]


SCHEMA = Schema(
    id="civic_polling_location",
    tools=(
        Tool(
            id="civic_polling_location",
            names=(
                "lookup_polling_location",
                "find_precinct_polling_place",
                "get_sample_precinct_location",
                "lookup_precinct_voting_site",
                "find_sample_polling_place",
                "query_precinct_location",
                "resolve_precinct_polling_site",
                "get_polling_place_by_precinct",
                "find_precinct_voting_location",
                "lookup_sample_voting_place",
            ),
            descriptions=(
                "Look up the polling location for a precinct in the sample schedule.",
                "Find a sample precinct's polling place.",
                "Return the polling place assigned to the precinct in the sample mapping.",
                "Query the sample voting locations by precinct ID.",
                "Identify a precinct's polling location from the fixed sample table.",
                "Find the sample voting site for the supplied precinct.",
                "Resolve a precinct identifier to its sample polling place.",
                "Retrieve the polling location mapped to the specified precinct.",
                "Look up where a sample precinct votes.",
                "Find the precinct's location in the sample polling schedule.",
            ),
            parameters=(Parameter(names=("precinct", "precinct_id")),),
        ),
        Tool(
            id="list_precinct_sample_ballot",
            names=("list_precinct_sample_ballot",),
            descriptions=(
                "Return sample races for a precinct, without polling site details.",
            ),
            parameters=(
                Parameter(("precinct",)),
                Parameter(("election",)),
            ),
        ),
        Tool(
            id="lookup_polling_site_hours",
            names=("lookup_polling_site_hours",),
            descriptions=("Return opening hours for a polling site already named.",),
            parameters=(
                Parameter(("site_name",)),
                Parameter(("election_date",)),
            ),
        ),
        Tool(
            id="find_ballot_drop_box",
            names=("find_ballot_drop_box",),
            descriptions=("Find a mail ballot drop box by neighborhood.",),
            parameters=(Parameter(("neighborhood",)),),
        ),
        Tool(
            id="read_precinct_turnout",
            names=("read_precinct_turnout",),
            descriptions=("Return past turnout totals for a precinct.",),
            parameters=(
                Parameter(("precinct",)),
                Parameter(("election_year",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="location",
            traces=(
                (
                    User(
                        (
                            "Sample polling places: P1 Oak School, P2 River Hall, P3 Hill Library, P4 Pine Center. Where does precinct {precinct} vote?",
                            "Find the polling place for {precinct}: P1=Oak School; P2=River Hall; P3=Hill Library; P4=Pine Center.",
                            "A voter belongs to {precinct}. Use the sample assignments P1 to Oak School, P2 to River Hall, P3 to Hill Library, and P4 to Pine Center to identify their polling place.",
                            "Which site serves {precinct}? The sample directory lists Oak School for P1, River Hall for P2, Hill Library for P3, and Pine Center for P4.",
                            "Locate precinct {precinct} in this sample: P4 votes at Pine Center, P3 at Hill Library, P2 at River Hall, and P1 at Oak School. Return its location.",
                            "For the sample precinct {precinct}, give the voting site. Assignments are P1: Oak School; P2: River Hall; P3: Hill Library; P4: Pine Center.",
                            "The sample places Oak School, River Hall, Hill Library, and Pine Center serve P1, P2, P3, and P4 respectively. Where should {precinct} vote?",
                            "Look up {precinct} in the sample polling directory: P1/Oak School, P2/River Hall, P3/Hill Library, P4/Pine Center. Name the assigned place.",
                            "Pine Center is the sample site for P4; Hill Library is for P3; River Hall is for P2; Oak School is for P1. Identify the site for {precinct}.",
                            "A polling-place lookup is needed for {precinct}. Use P1 = Oak School, P2 = River Hall, P3 = Hill Library, and P4 = Pine Center.",
                            "Match {precinct} with its sample location: Oak School (P1), River Hall (P2), Hill Library (P3), Pine Center (P4).",
                            "From the sample voting schedule—P1 at Oak School, P2 at River Hall, P3 at Hill Library, P4 at Pine Center—which location corresponds to {precinct}?",
                            "The precinct is {precinct}. The sample assigns P3 to Hill Library and P4 to Pine Center, while P1 goes to Oak School and P2 to River Hall. Give its polling place.",
                            "Return the sample polling location for {precinct}, using P4: Pine Center; P2: River Hall; P1: Oak School; P3: Hill Library.",
                        )
                    ),
                    Call("civic_polling_location"),
                    Assistant(("The location is {result}.", "Vote at {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="polling_hours",
            traces=(
                (
                    User(
                        (
                            "In the fictional election catalog, what are the opening hours at {site_name} on {election_date}?",
                            "When would {site_name} open and close for the sample election dated {election_date}? I already know the site.",
                        )
                    ),
                    Call("lookup_polling_site_hours"),
                    Assistant(("The sample site is open {result}.",)),
                ),
            ),
            cases=polling_hours_cases,
        ),
        Task(
            id="sample_ballot",
            traces=(
                (
                    User(
                        (
                            "Which races are printed on the fictional {election} sample ballot for precinct {precinct}?",
                            "Read the contest list for {precinct} in the practice ballot for the {election}. I do not need site information.",
                        )
                    ),
                    Call("list_precinct_sample_ballot"),
                    Assistant(("Practice ballot races: {result}.",)),
                ),
            ),
            cases=sample_ballot_cases,
        ),
        Task(
            id="precinct_turnout",
            traces=(
                (
                    User(
                        (
                            "How many ballots were cast in {precinct} in {election_year} according to the fictional election records?",
                            "Find the historical turnout count, not a percentage, for precinct {precinct} in the {election_year} sample election.",
                        )
                    ),
                    Call("read_precinct_turnout"),
                    Assistant(("Recorded turnout: {result} ballots.",)),
                ),
            ),
            cases=precinct_turnout_cases,
        ),
        Task(
            id="ballot_dropbox",
            traces=(
                (
                    User(
                        (
                            "In the fictional election guide, where is the mail ballot drop box for {neighborhood}?",
                            "Read the practice election map for {neighborhood}; I need a sample mail ballot drop-off point, not a polling place.",
                        )
                    ),
                    Call("find_ballot_drop_box"),
                    Assistant(("The fictional drop box is at {result}.",)),
                ),
            ),
            cases=ballot_dropbox_cases,
        ),
    ),
)


SIMULATIONS = {
    "civic_polling_location": (prepare, resolve),
    "lookup_polling_site_hours": (prepare, resolve_polling_hours),
    "list_precinct_sample_ballot": (prepare, resolve_sample_ballot),
    "read_precinct_turnout": (prepare, resolve_precinct_turnout),
    "find_ballot_drop_box": (prepare, resolve_ballot_dropbox),
}
