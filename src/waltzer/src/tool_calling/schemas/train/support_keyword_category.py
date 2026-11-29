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


CATEGORY_BY_KEYWORD = {
    "invoice": "Billing",
    "password": "Accounts",
    "crash": "Technical",
    "delivery": "Fulfillment",
}


def cases(rng, count):
    for ticket in rng.sample(range(100000, 1000000), count):
        keyword = rng.choice(tuple(CATEGORY_BY_KEYWORD))
        subject = rng.choice(
            (
                "Please investigate {}",
                "Question about {}",
                "Help needed: {}",
                "Issue involving {}",
            )
        ).format(keyword)
        yield {"subject": subject, "ticket": f"T-{ticket}"}


def prepare(*, task_id, case):
    category = next(
        category
        for keyword, category in CATEGORY_BY_KEYWORD.items()
        if keyword in case["subject"].lower().split()
    )
    return Decision(fields=case, arguments={"category": category})


def resolve(category):
    return f"Selected category: {category}"


_CATEGORY_DEFINITIONS = {
    "Billing": "Charges, payments, refunds, and invoice questions",
    "Accounts": "Sign-in, account recovery, and profile access",
    "Technical": "Errors, crashes, and unexpected product behavior",
    "Fulfillment": "Shipment tracking, delivery, and missing parcels",
}
_TOPIC_TAGS = {
    "invoice": "invoicing",
    "password": "sign-in",
    "crash": "stability",
    "delivery": "shipping",
}
_DOMAIN_LABELS = {
    "studio.example": "studio partner",
    "dispatch.example": "dispatch partner",
    "retail.example": "retail partner",
}


def subject_token_cases(rng, count):
    subjects = (
        "Help needed: {}",
        "URGENT  {} question",
        "Follow-up on {}",
        "{} — can you help?",
        "Reply: {} please check again",
    )
    for _ in range(count):
        yield {
            "subject": rng.choice(subjects).format(
                rng.choice(tuple(CATEGORY_BY_KEYWORD))
            )
        }


def category_definition_cases(rng, count):
    for _ in range(count):
        yield {"category": rng.choice(tuple(_CATEGORY_DEFINITIONS))}


def sender_label_cases(rng, count):
    for _ in range(count):
        yield {
            "ticket": f"T-{rng.randrange(100000, 1000000)}",
            "sender_domain": rng.choice((*_DOMAIN_LABELS, "outside.example")),
        }


def resolve_subject_words(subject):
    return ", ".join(f"{index} {word}" for index, word in enumerate(subject.split(), 1))


def resolve_category_definition(category):
    return _CATEGORY_DEFINITIONS[category]


def resolve_subject_tags(ticket, subject):
    tags = [
        _TOPIC_TAGS[word] for word in subject.lower().split() if word in _TOPIC_TAGS
    ]
    return f"{ticket}: {', '.join(tags) or 'no suggestions'}"


def resolve_sender_domain_label(ticket, sender_domain):
    label = _DOMAIN_LABELS.get(sender_domain)
    return (
        f"{ticket}: added {label}"
        if label
        else f"{ticket}: no label for {sender_domain}"
    )


SCHEMA = Schema(
    id="support_category_by_keyword",
    tools=(
        Tool(
            id="support_category_by_keyword",
            names=(
                "select_ticket_category",
                "record_support_category",
                "report_ticket_category",
                "submit_support_category",
                "confirm_ticket_category",
                "acknowledge_support_category",
                "return_ticket_category",
                "provide_support_category",
                "record_ticket_category",
                "report_support_category",
            ),
            descriptions=(
                "Record the supplied category.",
                "Acknowledge a support category selection.",
                "Report the selected ticket category.",
                "Submit the chosen support category.",
                "Confirm the supplied ticket category.",
                "Return the selected support category.",
                "Provide a category for the ticket.",
                "Record the chosen support category.",
                "Identify the supplied ticket category.",
                "Report a support category selection.",
            ),
            parameters=(Parameter(names=("category", "category_name")),),
        ),
        Tool(
            id="extract_ticket_subject_words",
            names=("extract_ticket_subject_words",),
            descriptions=(
                "Split a subject into words and report their positions without classifying it.",
            ),
            parameters=(Parameter(("subject",)),),
        ),
        Tool(
            id="lookup_category_definition",
            names=("lookup_category_definition",),
            descriptions=(
                "Retrieve the explanation shown for an existing category label.",
            ),
            parameters=(Parameter(("category",)),),
        ),
        Tool(
            id="suggest_subject_tags",
            names=("suggest_subject_tags",),
            descriptions=(
                "Suggest free-form tags for a subject without assigning an official category.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("subject",))),
        ),
        Tool(
            id="apply_sender_domain_label",
            names=("apply_sender_domain_label",),
            descriptions=(
                "Attach a label based on the sender domain, not the ticket subject.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("sender_domain",))),
        ),
    ),
    tasks=(
        Task(
            id="category",
            traces=(
                (
                    User(
                        (
                            'Choose a category for ticket {ticket} with subject "{subject}" using this keyword map: invoice -> Billing; password -> Accounts; crash -> Technical; delivery -> Fulfillment. Match whole words case-insensitively.',
                            'Apply this whole-word, case-insensitive keyword map to ticket {ticket}, subject "{subject}": invoice=Billing, password=Accounts, crash=Technical, delivery=Fulfillment. Select the category.',
                            'Categorize ticket {ticket} with subject "{subject}": invoice goes to Billing, password to Accounts, crash to Technical, delivery to Fulfillment. Match whole words without case sensitivity.',
                            'For ticket {ticket}, subject "{subject}", select the category using whole-word, case-insensitive matches: invoice -> Billing; password -> Accounts; crash -> Technical; delivery -> Fulfillment.',
                            'Which category fits ticket {ticket}, subject "{subject}"? Map invoice to Billing, password to Accounts, crash to Technical, delivery to Fulfillment; match whole words case-insensitively.',
                            'Classify ticket {ticket} based on "{subject}" using case-insensitive whole words: invoice=Billing, password=Accounts, crash=Technical, delivery=Fulfillment.',
                            'Choose the category for {ticket}, subject "{subject}", by matching whole words ignoring case: invoice/Billing, password/Accounts, crash/Technical, delivery/Fulfillment.',
                            'Apply the following case-insensitive whole-word map to ticket {ticket}, subject "{subject}": invoice -> Billing; password -> Accounts; crash -> Technical; delivery -> Fulfillment. Select its category.',
                            'Determine the category of ticket {ticket} with subject "{subject}" from invoice: Billing, password: Accounts, crash: Technical, delivery: Fulfillment. Match whole words, ignoring case.',
                            'Ticket {ticket} has subject "{subject}". Use whole-word case-insensitive matching to select a category: invoice=Billing, password=Accounts, crash=Technical, delivery=Fulfillment.',
                            'For "{subject}" on ticket {ticket}, categorize by whole words without regard to case: invoice to Billing, password to Accounts, crash to Technical, delivery to Fulfillment.',
                            'Select the category for ticket {ticket} ("{subject}"): invoice maps to Billing, password to Accounts, crash to Technical, delivery to Fulfillment. Match whole words case-insensitively.',
                        )
                    ),
                    Call("support_category_by_keyword"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="extract_ticket_subject_words",
            traces=(
                (
                    User(
                        (
                            "List the whitespace-separated words and their one-based positions in “{subject}”. Keep punctuation attached.",
                            "For subject “{subject}”, number the tokens in reading order from 1. Split only at whitespace and do not classify the ticket.",
                        )
                    ),
                    Call("extract_ticket_subject_words"),
                    Assistant(
                        (
                            "Numbered words: {result}.",
                            "The subject tokens are {result}.",
                        )
                    ),
                ),
            ),
            cases=subject_token_cases,
        ),
        Task(
            id="lookup_category_definition",
            traces=(
                (
                    User(
                        (
                            "What types of issue does the {category} category cover in the sample support guide?",
                            "Give me the help text for the existing {category} category, not a classification for a new ticket.",
                        )
                    ),
                    Call("lookup_category_definition"),
                    Assistant(
                        (
                            "Category definition: {result}.",
                            "The guide describes it as: {result}.",
                        )
                    ),
                ),
            ),
            cases=category_definition_cases,
        ),
        Task(
            id="suggest_subject_tags",
            traces=(
                (
                    User(
                        (
                            "Suggest informal tags for {ticket}, which has the subject “{subject}”. Do not assign an official category.",
                            "For ticket {ticket}, propose search tags based on “{subject}” while leaving its category alone.",
                        )
                    ),
                    Call("suggest_subject_tags"),
                    Assistant(("{result}.", "Suggested tags: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="apply_sender_domain_label",
            traces=(
                (
                    User(
                        (
                            "Apply the sample sender-domain label for {sender_domain} to {ticket}, if there is one.",
                            "On {ticket}, use the sender domain {sender_domain} to attach its partner label. Do not use the subject.",
                        )
                    ),
                    Call("apply_sender_domain_label"),
                    Assistant(("{result}.", "Labeling result: {result}.")),
                ),
            ),
            cases=sender_label_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_category_by_keyword": (prepare, resolve),
    "extract_ticket_subject_words": (direct_case, resolve_subject_words),
    "lookup_category_definition": (direct_case, resolve_category_definition),
    "suggest_subject_tags": (direct_case, resolve_subject_tags),
    "apply_sender_domain_label": (direct_case, resolve_sender_domain_label),
}
