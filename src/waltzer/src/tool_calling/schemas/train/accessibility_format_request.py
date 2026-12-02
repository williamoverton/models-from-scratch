from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


FORMATS = ("large print", "tagged PDF", "braille", "audio", "EPUB")
LEAD_DAYS = (2, 3, 8, 6, 4)


def _number(reference):
    return int(reference.split("-")[1])


def _ready(document):
    number = _number(document)
    return (FORMATS[number % len(FORMATS)], FORMATS[(number + 2) % len(FORMATS)])


def _catalog(document):
    return f"Ready to obtain: {', '.join(_ready(document))}."


def _estimate(document, format):
    if format in _ready(document):
        return f"{format} is already available; no production time is needed."
    days = LEAD_DAYS[FORMATS.index(format)] + _number(document) % 3
    return f"About {days} business days from acceptance; no order placed."


def _ticket(document, format, number, batch):
    return f"AF-{_number(document)}-{FORMATS.index(format)}-{number}-{batch}"


def _track(ticket):
    _, document, edition, requester, batch = ticket.split("-")
    phases = (
        "queued",
        "in production",
        "in accessibility review",
        "ready for delivery",
    )
    phase = (
        phases[0]
        if batch == "B"
        else phases[(int(document) + int(requester)) % len(phases)]
    )
    return f"{FORMATS[int(edition)]} for DOC-{document}: {phase}."


def _authorization(requester):
    number = _number(requester)
    if number % 3 == 0:
        return {"status": "not authorized", "approval": "none"}
    return {"status": "authorized", "approval": f"AP-{number}"}


def _submit(document, format, approval):
    if (
        not approval.startswith("AP-")
        or _authorization(f"RQ-{_number(approval)}")["approval"] != approval
    ):
        return "No request filed: production approval is missing."
    if format in _ready(document):
        return f"{format} is already available; no new request filed."
    return f"Production request filed: {_ticket(document, format, _number(approval), 'B')}."


def cases(rng, count):
    for _ in range(count):
        yield {
            "document": f"DOC-{rng.randrange(300, 450)}",
            "format": rng.choice(FORMATS),
            "requester": f"RQ-{rng.randrange(60, 99)}",
        }


def authorized_cases(rng, count):
    for case in cases(rng, count):
        number = _number(case["requester"])
        if number % 3 == 0:
            case["requester"] = f"RQ-{number + 1}"
        yield case


def unapproved_cases(rng, count):
    for case in cases(rng, count):
        number = _number(case["requester"])
        case["requester"] = f"RQ-{number - number % 3}"
        yield case


def ticket_cases(rng, count):
    for case in authorized_cases(rng, count):
        document = case["document"]
        edition = rng.choice(
            tuple(format for format in FORMATS if format not in _ready(document))
        )
        yield {"ticket": _ticket(document, edition, _number(case["requester"]), "A")}


DOCUMENT = Parameter(("document", "item_ref", "publication_id"))
FORMAT = Parameter(("format", "edition", "accessible_type"))
ORDER_REQUEST = User(
    (
        "If {requester} is cleared, put in the order for {document} in {format}.",
        "Please commission {format} for {document} under {requester}; verify permission first.",
        "Check that {requester} can order {document} in {format}, then go ahead if permitted.",
    )
)

SCHEMA = Schema(
    id="accessibility_format_request",
    offer_all_tools=True,
    tools=(
        Tool(
            "catalog",
            (
                "list_ready_editions",
                "read_accessible_catalog",
                "find_available_formats",
            ),
            (
                "List formats already available for a document.",
                "Look up accessible editions ready to obtain.",
                "Read a publication's existing alternate formats.",
            ),
            (DOCUMENT,),
        ),
        Tool(
            "estimate",
            ("estimate_format_queue", "quote_conversion_time", "forecast_edition_lead"),
            (
                "Estimate how long a format would take to produce without ordering it.",
                "Give a read-only lead time for an alternate edition.",
                "Check production time for a format; do not file a request.",
            ),
            (DOCUMENT, FORMAT),
        ),
        Tool(
            "track",
            ("track_conversion_ticket", "read_edition_progress", "get_request_stage"),
            (
                "Read production progress for an existing request ticket.",
                "Look up a filed request by ticket number.",
                "Check which stage an existing accessible edition order is at.",
            ),
            (Parameter(("ticket", "request_id", "tracking_ref")),),
        ),
        Tool(
            "authorization",
            (
                "read_requester_approval",
                "check_submission_rights",
                "lookup_production_permission",
            ),
            (
                "Check permission to order formats and return the approval reference.",
                "Look up whether a requester may commission production.",
                "Read the production authorization recorded for a requester.",
            ),
            (Parameter(("requester", "account_ref", "requester_id")),),
        ),
        Tool(
            "submit",
            (
                "file_format_order",
                "commission_accessible_edition",
                "submit_conversion_request",
            ),
            (
                "File an authorized request if the format is not already available.",
                "Order production using a valid approval reference.",
                "Open a production ticket for a missing edition with an approval code.",
            ),
            (
                DOCUMENT,
                FORMAT,
                Parameter(("approval", "authorization_ref", "approval_code")),
            ),
        ),
    ),
    tasks=(
        Task(
            "ready_editions",
            (
                (
                    User(
                        (
                            "What accessible editions of {document} can I get now?",
                            "I'm looking at {document}. Which formats are ready without commissioning anything?",
                            "List the versions of {document} already on hand besides the standard edition.",
                        )
                    ),
                    Call("catalog", document="{document}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "production_time",
            (
                (
                    User(
                        (
                            "How long would it take to get {document} in {format}? This is just for planning.",
                            "I need a rough turnaround for a {format} edition of {document}, not an order.",
                            "Could {document} be ready in {format} soon? Just give me the lead time.",
                        )
                    ),
                    Call("estimate", document="{document}", format="{format}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "track_existing",
            (
                (
                    User(
                        (
                            "Where is accessible edition request {ticket} in the queue?",
                            "I already requested an alternate format under {ticket}. Any progress?",
                            "Can you tell me what stage {ticket} has reached?",
                        )
                    ),
                    Call("track", ticket="{ticket}"),
                    Assistant(("{ticket} — {result}",)),
                ),
            ),
            ticket_cases,
        ),
        Task(
            "permission_only",
            (
                (
                    User(
                        (
                            "For a possible {format} edition of {document}, check whether {requester} has permission to order production. Don't file anything.",
                            "I may need {document} in {format}. Just check whether {requester} has production approval.",
                            "I'm looking at {format} for {document}, but my question is about {requester}: are they authorized to commission alternate editions?",
                        )
                    ),
                    Call("authorization", requester="{requester}"),
                    Assistant(
                        (
                            "{requester} is {result.status} to order production. Nothing was filed.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "authorized_order",
            (
                (
                    ORDER_REQUEST,
                    Call(
                        "authorization", save_as="permission", requester="{requester}"
                    ),
                    Call(
                        "submit",
                        document="{document}",
                        format="{format}",
                        approval="{permission.approval}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            authorized_cases,
        ),
        Task(
            "blocked_order",
            (
                (
                    ORDER_REQUEST,
                    Call("authorization", requester="{requester}"),
                    Assistant(
                        (
                            "{requester} is {result.status}. I didn't file an order; use a requester with production approval.",
                        )
                    ),
                ),
            ),
            unapproved_cases,
        ),
    ),
)

SIMULATIONS = {
    "catalog": (direct_case, _catalog),
    "estimate": (direct_case, _estimate),
    "track": (direct_case, _track),
    "authorization": (direct_case, _authorization),
    "submit": (direct_case, _submit),
}
