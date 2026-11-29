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


OWNERS = {
    "D-301": "Avery Chen",
    "D-302": "Jordan Lee",
    "D-303": "Morgan Shah",
    "D-304": "Riley Diaz",
    "D-305": "Sam Okafor",
    "D-306": "Taylor Kim",
    "D-307": "Casey Patel",
    "D-308": "Alex Silva",
}


def cases(rng, count):
    for _ in range(count):
        yield {"document": rng.choice(tuple(OWNERS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(document):
    return f"{document}: {OWNERS[document]}"


DOCUMENT_METADATA = {
    "D-301": ("Leigh Hart", "Petra Vale", "/operations/playbooks"),
    "D-302": ("Micah Sloan", "Skyler Frost", "/product/checklists"),
    "D-303": ("Drew Wynn", "Petra Vale", "/operations/reference"),
    "D-304": ("Cory Bright", "Shay Marsh", "/learning/onboarding"),
    "D-305": ("Toby Day", "Sam Bell", "/support/runbooks"),
    "D-306": ("Leigh Hart", "Shay Marsh", "/learning/reference"),
    "D-307": ("Micah Sloan", "Skyler Frost", "/product/requests"),
    "D-308": ("Drew Wynn", "Sam Bell", "/support/templates"),
}
DOCUMENT_REVIEWERS = {
    ("D-301", "v2"): ("Drew Wynn", "Micah Sloan"),
    ("D-301", "v3"): ("Cory Bright",),
    ("D-302", "v4"): ("Shay Marsh", "Petra Vale"),
    ("D-304", "v1"): ("Toby Day",),
    ("D-305", "v5"): ("Leigh Hart", "Skyler Frost"),
    ("D-308", "v3"): ("Cory Bright", "Micah Sloan"),
}


def document_id_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(DOCUMENT_METADATA))}


def resolve_editor(document_id):
    return DOCUMENT_METADATA[document_id][0]


def resolve_curator(document_id):
    return DOCUMENT_METADATA[document_id][1]


def resolve_folder(document_id):
    return DOCUMENT_METADATA[document_id][2]


def document_reviewer_cases(rng, count):
    for _ in range(count):
        document, revision = rng.choice(tuple(DOCUMENT_REVIEWERS))
        yield {"document_id": document, "revision": revision}


def resolve_reviewers(document_id, revision):
    return ", ".join(DOCUMENT_REVIEWERS[document_id, revision])


SCHEMA = Schema(
    id="docs_owner_by_id",
    tools=(
        Tool(
            id="docs_owner_by_id",
            names=(
                "get_document_owner",
                "lookup_doc_owner",
                "find_document_owner",
                "get_doc_owner",
                "lookup_registered_document_owner",
                "query_document_owner",
                "retrieve_document_owner",
                "find_doc_owner",
                "get_owner_by_document",
                "lookup_owner_by_document",
            ),
            descriptions=(
                "Look up the owner of a document in the sample document registry.",
                "Find the registered owner for a sample document ID.",
                "Find the owner of a document in the sample registry.",
                "Get the sample registry owner for a document ID.",
                "Look up the registered owner of a sample document.",
                "Query the sample registry for a document owner.",
                "Retrieve the owner associated with a sample document ID.",
                "Find a sample document’s registered owner.",
                "Get the sample owner record for a document ID.",
                "Look up a document ID’s owner in the sample registry.",
            ),
            parameters=(Parameter(names=("document", "document_id", "doc_id")),),
        ),
        Tool(
            id="get_document_editor",
            names=("get_document_editor",),
            descriptions=("Find who last edited the document.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="read_document_curator",
            names=("read_document_curator",),
            descriptions=("Look up the catalog curator for a document.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="list_document_reviewers",
            names=("list_document_reviewers",),
            descriptions=("List reviewers assigned to a revision.",),
            parameters=(
                Parameter(("document_id",)),
                Parameter(("revision",)),
            ),
        ),
        Tool(
            id="lookup_document_folder",
            names=("lookup_document_folder",),
            descriptions=("Find the folder containing a document.",),
            parameters=(Parameter(("document_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="owner",
            traces=(
                (
                    User(
                        (
                            "Who owns document {document}?",
                            "Look up the owner of document {document}.",
                            "Find the registered owner of document {document}.",
                            "Who is listed as the owner of {document} in the document registry?",
                            "Retrieve the owner record for document {document}.",
                            "Which owner is associated with document {document}?",
                            "Please check the document registry for the owner of {document}.",
                            "Identify the owner of document {document}.",
                            "What owner does the registry list for document {document}?",
                            "Get the registered document owner for {document}.",
                            "Can you find who owns the document with ID {document}?",
                            "Consult the sample document registry and return the owner of {document}.",
                        )
                    ),
                    Call("docs_owner_by_id"),
                    Assistant(
                        (
                            "The owner record is {result}.",
                            "The document registry lists {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="latest_editor",
            traces=(
                (
                    User(
                        (
                            "Who last edited document {document_id} in the sample history?",
                            "Look up the author of the latest edit to {document_id}, not the registered owner.",
                        )
                    ),
                    Call("get_document_editor"),
                    Assistant(("Last edited by {result}.",)),
                ),
            ),
            cases=document_id_cases,
        ),
        Task(
            id="catalog_curator",
            traces=(
                (
                    User(
                        (
                            "Who is assigned to curate the catalog entry for {document_id}?",
                            "Give the catalog curator for {document_id}, separate from the document owner.",
                        )
                    ),
                    Call("read_document_curator"),
                    Assistant(("Catalog curator: {result}.",)),
                ),
            ),
            cases=document_id_cases,
        ),
        Task(
            id="revision_reviewers",
            traces=(
                (
                    User(
                        (
                            "Who is assigned to review {document_id} at revision {revision}?",
                            "For revision {revision} of {document_id}, give the named reviewers recorded in the sample catalog.",
                        )
                    ),
                    Call("list_document_reviewers"),
                    Assistant(("Assigned reviewers: {result}.",)),
                ),
            ),
            cases=document_reviewer_cases,
        ),
        Task(
            id="document_folder",
            traces=(
                (
                    User(
                        (
                            "What folder holds sample document {document_id}?",
                            "Give the catalog folder path for {document_id}.",
                        )
                    ),
                    Call("lookup_document_folder"),
                    Assistant(("Folder: {result}.",)),
                ),
            ),
            cases=document_id_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_owner_by_id": (prepare, resolve),
    "get_document_editor": (direct_case, resolve_editor),
    "read_document_curator": (direct_case, resolve_curator),
    "list_document_reviewers": (direct_case, resolve_reviewers),
    "lookup_document_folder": (direct_case, resolve_folder),
}
