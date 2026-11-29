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


DOCUMENTS = {
    "Onboarding Guide": "D-401",
    "Incident Handbook": "D-402",
    "Release Checklist": "D-403",
    "Travel Policy": "D-404",
    "Security Guide": "D-405",
    "Style Manual": "D-406",
    "Support Playbook": "D-407",
    "Research Notes": "D-408",
}


def cases(rng, count):
    for _ in range(count):
        yield {"title": rng.choice(tuple(DOCUMENTS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(title):
    return f"{title}: {DOCUMENTS[title]}"


TITLES_BY_ID = {document_id: title for title, document_id in DOCUMENTS.items()}

TITLE_TOPICS = {
    "Onboarding Guide": "staff orientation",
    "Incident Handbook": "incident response",
    "Release Checklist": "release management",
    "Travel Policy": "business travel",
    "Security Guide": "workplace security",
    "Style Manual": "editorial style",
    "Support Playbook": "customer support",
    "Research Notes": "research",
}

COLLECTIONS = {
    "Launch packet": (
        "The Release Checklist lists the required signoffs.",
        "New copy should follow the Style Manual.",
        "Return to the Release Checklist before publishing.",
    ),
    "New starter pack": (
        "The Onboarding Guide lists the first-week sessions.",
        "Use the Travel Policy when booking an office visit.",
        "The Security Guide explains building access.",
    ),
}


def catalog_title_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(TITLES_BY_ID))}


def title_prefix_cases(rng, count):
    for _ in range(count):
        yield {"prefix": rng.choice(("Re", "S", "On", "Trav", "Inc", "Z"))}


def title_mentions_cases(rng, count):
    for _ in range(count):
        yield {
            "title": rng.choice(tuple(DOCUMENTS)),
            "collection": rng.choice(tuple(COLLECTIONS)),
        }


def resolve_read_catalog_title(document_id):
    return TITLES_BY_ID[document_id]


def resolve_suggest_title_completions(prefix):
    return (
        ", ".join(
            sorted(
                title
                for title in DOCUMENTS
                if title.casefold().startswith(prefix.casefold())
            )
        )
        or "no matching titles"
    )


def resolve_get_title_topic(title):
    return TITLE_TOPICS[title]


def resolve_find_title_mentions(title, collection):
    return (
        " / ".join(
            paragraph for paragraph in COLLECTIONS[collection] if title in paragraph
        )
        or "No matching paragraphs"
    )


SCHEMA = Schema(
    id="docs_lookup_by_title",
    tools=(
        Tool(
            id="docs_lookup_by_title",
            names=(
                "find_document",
                "lookup_document_title",
                "find_document_by_title",
                "get_document_id_by_title",
                "lookup_exact_title",
                "search_document_catalog",
                "find_catalog_document",
                "lookup_title_id",
                "get_catalog_document_id",
                "query_document_by_title",
            ),
            descriptions=(
                "Find the document ID for an exact title in the sample document catalog.",
                "Look up an exact document title in the sample registry.",
                "Find a document ID by exact title in the sample catalog.",
                "Get the sample document ID for an exact title.",
                "Look up an exact title in the sample document catalog.",
                "Search the sample catalog for the exact document title.",
                "Find the sample catalog document ID for the supplied exact title.",
                "Look up the ID associated with an exact sample title.",
                "Get a document ID from the sample catalog by exact title.",
                "Query the sample document registry by exact title.",
            ),
            parameters=(Parameter(names=("title", "document_title", "name")),),
        ),
        Tool(
            id="suggest_title_completions",
            names=("suggest_title_completions",),
            descriptions=("Suggest title text for a catalog prefix.",),
            parameters=(Parameter(("prefix",)),),
        ),
        Tool(
            id="read_catalog_title",
            names=("read_catalog_title",),
            descriptions=("Retrieve the title text for a document ID.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="get_title_topic",
            names=("get_title_topic",),
            descriptions=("Classify supplied title text by topic.",),
            parameters=(Parameter(("title",)),),
        ),
        Tool(
            id="find_title_mentions",
            names=("find_title_mentions",),
            descriptions=("Find paragraphs mentioning the supplied title.",),
            parameters=(
                Parameter(("title",)),
                Parameter(("collection",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="lookup",
            traces=(
                (
                    User(
                        (
                            "Find the document titled '{title}'.",
                            "What is the document ID for '{title}'?",
                            "Look up the document ID for the exact title '{title}'.",
                            "Which document in the sample catalog has the title '{title}'?",
                            "Find the catalog record matching the exact title '{title}'.",
                            "Retrieve the document identifier for '{title}'.",
                            "Search the sample document catalog for the exact title '{title}'.",
                            "What document is listed under the title '{title}'?",
                            "Please find the ID of the document titled '{title}'.",
                            "In the document catalog, look up '{title}' by its exact title.",
                            "Identify the document with the exact title '{title}'.",
                            "Return the sample catalog document ID associated with '{title}'.",
                        )
                    ),
                    Call("docs_lookup_by_title"),
                    Assistant(
                        (
                            "The document record is {result}.",
                            "The catalog lists {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="catalog_title",
            traces=(
                (
                    User(
                        (
                            "What exact title is printed on sample catalog record {document_id}?",
                            "Read the title text for item {document_id} in the sample document catalog.",
                        )
                    ),
                    Call("read_catalog_title"),
                    Assistant(("The catalog title is {result}.",)),
                ),
            ),
            cases=catalog_title_cases,
        ),
        Task(
            id="title_prefix",
            traces=(
                (
                    User(
                        (
                            'Which sample catalog titles begin with "{prefix}"?',
                            'Complete the prefix "{prefix}" with all matching titles from the sample catalog.',
                        )
                    ),
                    Call("suggest_title_completions"),
                    Assistant(("Catalog suggestions: {result}.",)),
                ),
            ),
            cases=title_prefix_cases,
        ),
        Task(
            id="title_topic",
            traces=(
                (
                    User(
                        (
                            'Classify "{title}" by subject using the sample catalog topic labels.',
                            'What subject area does the title "{title}" belong to in this sample catalog?',
                        )
                    ),
                    Call("get_title_topic"),
                    Assistant(("Catalog topic: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="title_mentions",
            traces=(
                (
                    User(
                        (
                            'Which paragraphs in the sample collection "{collection}" mention the exact title "{title}"?',
                            'Locate mentions of "{title}" in "{collection}" and return the matching sample paragraphs.',
                        )
                    ),
                    Call("find_title_mentions"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=title_mentions_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_lookup_by_title": (prepare, resolve),
    "read_catalog_title": (direct_case, resolve_read_catalog_title),
    "suggest_title_completions": (direct_case, resolve_suggest_title_completions),
    "get_title_topic": (prepare, resolve_get_title_topic),
    "find_title_mentions": (direct_case, resolve_find_title_mentions),
}
