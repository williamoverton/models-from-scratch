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


CERTIFICATES = {
    "CERT-101": "2027-02-18",
    "CERT-102": "2027-07-09",
    "CERT-103": "2028-01-22",
    "CERT-104": "2028-10-05",
}


def cases(rng, count):
    for _ in range(count):
        yield {"certificate": rng.choice(tuple(CERTIFICATES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(certificate):
    return f"{certificate} expires {CERTIFICATES[certificate]}"


CERTIFICATE_METADATA = {
    "CERT-101": (
        "2026-02-18",
        "Aster Training Authority",
        "Binder A, tab 1",
        "Workshop",
    ),
    "CERT-102": (
        "2025-07-09",
        "Harbor Demo Authority",
        "Binder A, tab 2",
        "Demonstration",
    ),
    "CERT-103": (
        "2027-01-22",
        "Aster Training Authority",
        "Binder B, tab 3",
        "Coursework",
    ),
    "CERT-104": (
        "2026-10-05",
        "Lark Sample Authority",
        "Binder C, tab 1",
        "Exhibition",
    ),
}


def cases_get_certificate_issue_date(rng, count):
    for _ in range(count):
        yield {"certificate_id": rng.choice(tuple(CERTIFICATE_METADATA))}


def get_certificate_issue_date(certificate_id):
    return CERTIFICATE_METADATA[certificate_id][0]


def cases_get_certificate_issuer_name(rng, count):
    for _ in range(count):
        yield {"certificate_id": rng.choice(tuple(CERTIFICATE_METADATA))}


def get_certificate_issuer_name(certificate_id):
    return CERTIFICATE_METADATA[certificate_id][1]


def cases_get_certificate_inventory_location(rng, count):
    for _ in range(count):
        yield {"certificate_id": rng.choice(tuple(CERTIFICATE_METADATA))}


def get_certificate_inventory_location(certificate_id):
    return CERTIFICATE_METADATA[certificate_id][2]


def cases_read_certificate_profile(rng, count):
    for _ in range(count):
        yield {"certificate_id": rng.choice(tuple(CERTIFICATE_METADATA))}


def read_certificate_profile(certificate_id):
    return CERTIFICATE_METADATA[certificate_id][3]


SCHEMA = Schema(
    id="security_certificate_expiry",
    tools=(
        Tool(
            id="security_certificate_expiry",
            names=(
                "get_certificate_expiry",
                "lookup_cert_expiry",
                "find_certificate_expiry",
                "get_cert_expiration_date",
                "lookup_certificate_expiration",
                "retrieve_certificate_expiry",
                "read_cert_expiry_date",
                "find_cert_expiration",
                "get_certificate_expiry_date",
                "lookup_sample_certificate_expiry",
            ),
            descriptions=(
                "Look up a sample certificate's expiry date.",
                "Retrieve a sample certificate expiry.",
                "Find the expiry date of a sample certificate.",
                "Get a certificate's expiration date from the sample registry.",
                "Look up when a registered sample certificate expires.",
                "Read the expiration date for a sample certificate ID.",
                "Retrieve the registered expiry of a certificate.",
                "Find a sample certificate's expiration date by ID.",
                "Return the expiry date for the specified sample certificate.",
                "Check the sample registry for a certificate expiry.",
            ),
            parameters=(Parameter(names=("certificate", "certificate_id")),),
        ),
        Tool(
            id="get_certificate_issue_date",
            names=("get_certificate_issue_date",),
            descriptions=("Read the issuance date for a sample certificate.",),
            parameters=(Parameter(("certificate_id",)),),
        ),
        Tool(
            id="get_certificate_issuer_name",
            names=("get_certificate_issuer_name",),
            descriptions=("Look up the issuer shown in a sample certificate record.",),
            parameters=(Parameter(("certificate_id",)),),
        ),
        Tool(
            id="get_certificate_inventory_location",
            names=("get_certificate_inventory_location",),
            descriptions=("Return the inventory folder for a sample certificate.",),
            parameters=(Parameter(("certificate_id",)),),
        ),
        Tool(
            id="read_certificate_profile",
            names=("read_certificate_profile",),
            descriptions=("Return the profile name assigned to a sample certificate.",),
            parameters=(Parameter(("certificate_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="expiry",
            traces=(
                (
                    User(
                        (
                            "When does certificate {certificate} expire in the sample registry?",
                            "Look up the expiry date for {certificate} in the sample certificate registry.",
                            "Find the sample registry expiration date of {certificate}.",
                            "Check when {certificate} expires according to the sample certificate registry.",
                            "Retrieve the registered expiry for certificate {certificate} from the sample registry.",
                            "What expiry date does the sample registry list for {certificate}?",
                            "Read the expiration date of {certificate} from the sample certificate registry.",
                            "Consult the sample registry for certificate {certificate}'s expiration.",
                            "Give me the sample registry expiry date for {certificate}.",
                            "For certificate {certificate}, find its expiration in the sample registry.",
                            "Which date is registered as the expiry of {certificate} in the sample registry?",
                            "Get {certificate}'s expiry date from the sample certificate registry.",
                        )
                    ),
                    Call("security_certificate_expiry"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_certificate_issue_date",
            traces=(
                (
                    User(
                        (
                            "On what date was {certificate_id} issued according to the sample registry?",
                            "Read the issuance date for {certificate_id}, not the expiry date.",
                        )
                    ),
                    Call("get_certificate_issue_date"),
                    Assistant(("It was issued on {result}.", "{result}")),
                ),
            ),
            cases=cases_get_certificate_issue_date,
        ),
        Task(
            id="get_certificate_issuer_name",
            traces=(
                (
                    User(
                        (
                            "Who is named as issuer in the fictional record for {certificate_id}?",
                            "Read the issuing authority label shown next to {certificate_id} in the sample registry.",
                        )
                    ),
                    Call("get_certificate_issuer_name"),
                    Assistant(("The issuer is {result}.", "{result}")),
                ),
            ),
            cases=cases_get_certificate_issuer_name,
        ),
        Task(
            id="get_certificate_inventory_location",
            traces=(
                (
                    User(
                        (
                            "Where is the paper inventory card for sample certificate {certificate_id} filed?",
                            "Give the archive binder and tab recorded for {certificate_id} in the mock inventory.",
                        )
                    ),
                    Call("get_certificate_inventory_location"),
                    Assistant(("The card is filed in {result}.", "{result}")),
                ),
            ),
            cases=cases_get_certificate_inventory_location,
        ),
        Task(
            id="read_certificate_profile",
            traces=(
                (
                    User(
                        (
                            "What profile name does the fictional registry assign to {certificate_id}?",
                            "Look up the profile label recorded for {certificate_id}, rather than its issuer or expiration.",
                        )
                    ),
                    Call("read_certificate_profile"),
                    Assistant(("The profile is {result}.", "{result}")),
                ),
            ),
            cases=cases_read_certificate_profile,
        ),
    ),
)


SIMULATIONS = {
    "security_certificate_expiry": (prepare, resolve),
    "get_certificate_issue_date": (prepare, get_certificate_issue_date),
    "get_certificate_issuer_name": (prepare, get_certificate_issuer_name),
    "get_certificate_inventory_location": (prepare, get_certificate_inventory_location),
    "read_certificate_profile": (prepare, read_certificate_profile),
}
