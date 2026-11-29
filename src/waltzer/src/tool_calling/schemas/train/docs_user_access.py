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


ACCESS = {
    "D-101": {"Ava": "editor", "Ben": "viewer", "Cara": "none"},
    "D-102": {"Ava": "none", "Ben": "editor", "Cara": "viewer"},
    "D-103": {"Ava": "viewer", "Ben": "none", "Cara": "editor"},
    "D-104": {"Ava": "editor", "Ben": "editor", "Cara": "viewer"},
}


def cases(rng, count):
    for _ in range(count):
        yield {
            "document": rng.choice(tuple(ACCESS)),
            "user": rng.choice(("Ava", "Ben", "Cara")),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(document, user):
    return f"{user} on {document}: {ACCESS[document][user]}"


PENDING_REQUESTS = {
    ("D-101", "Cara"): "viewer request AR-11 is awaiting review",
    ("D-102", "Ava"): "editor request AR-12 is awaiting review",
    ("D-103", "Ben"): "viewer request AR-13 is awaiting review",
}

LINK_VISIBILITY = {
    "D-101": "invited readers only",
    "D-102": "workspace only",
    "D-103": "anyone with the link",
    "D-104": "workspace only",
}

WORKSPACE_ROLES = {
    "Field Notes": {"Ava": "owner", "Ben": "member", "Cara": "guest"},
    "Studio Board": {"Ava": "guest", "Ben": "owner", "Cara": "member"},
}

SHARE_NOTES = {
    ("D-101", "Ben"): "Please read the section on workshop hours.",
    ("D-102", "Cara"): "Here is the draft for our Thursday discussion.",
    ("D-104", "Ava"): "Use this copy to record the final decisions.",
}


def request_cases(rng, count):
    for _ in range(count):
        case = rng.choice(
            tuple(PENDING_REQUESTS)
            + (("D-104", "Cara"), ("D-101", "Ava"), ("D-103", "Cara"))
        )
        yield dict(zip(("document_id", "user"), case))


def visibility_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(LINK_VISIBILITY))}


def role_cases(rng, count):
    for _ in range(count):
        workspace = rng.choice(tuple(WORKSPACE_ROLES))
        yield {
            "workspace": workspace,
            "user": rng.choice(tuple(WORKSPACE_ROLES[workspace])),
        }


def share_note_cases(rng, count):
    for _ in range(count):
        document_id, user = rng.choice(tuple(SHARE_NOTES))
        yield {"document_id": document_id, "user": user}


def resolve_find_pending_access_request(document_id, user):
    return PENDING_REQUESTS.get((document_id, user), "no pending request")


def resolve_lookup_link_visibility(document_id):
    return LINK_VISIBILITY[document_id]


def resolve_get_user_workspace_role(user, workspace):
    return WORKSPACE_ROLES[workspace][user]


def resolve_read_document_share_note(document_id, user):
    return SHARE_NOTES[(document_id, user)]


SCHEMA = Schema(
    id="docs_user_access_lookup",
    tools=(
        Tool(
            id="docs_user_access_lookup",
            names=(
                "get_document_access",
                "lookup_document_permission",
                "find_document_access",
                "get_user_document_access",
                "lookup_user_permission",
                "query_document_access",
                "retrieve_document_permission",
                "check_sample_document_access",
                "find_user_document_permission",
                "get_sample_access",
            ),
            descriptions=(
                "Look up a user's access to a document in the sample registry.",
                "Retrieve the sample document permission for a specified user.",
                "Find a user’s document access in the sample registry.",
                "Get the specified user’s access to a sample document.",
                "Look up a user’s sample permission on a document.",
                "Query the sample registry for a user’s document access.",
                "Retrieve a user’s permission for the specified sample document.",
                "Check the sample registry access for a document and user.",
                "Find the specified user’s sample document permission.",
                "Get a user’s sample access for the given document.",
            ),
            parameters=(
                Parameter(names=("document", "document_id")),
                Parameter(names=("user", "user_name")),
            ),
        ),
        Tool(
            id="lookup_link_visibility",
            names=("lookup_link_visibility",),
            descriptions=("Get the document link's visibility setting.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="get_user_workspace_role",
            names=("get_user_workspace_role",),
            descriptions=("Read a user's workspace-wide role.",),
            parameters=(
                Parameter(("user",)),
                Parameter(("workspace",)),
            ),
        ),
        Tool(
            id="find_pending_access_request",
            names=("find_pending_access_request",),
            descriptions=("Look up an unanswered access request.",),
            parameters=(
                Parameter(("document_id",)),
                Parameter(("user",)),
            ),
        ),
        Tool(
            id="read_document_share_note",
            names=("read_document_share_note",),
            descriptions=("Read the note attached to a document invitation.",),
            parameters=(
                Parameter(("document_id",)),
                Parameter(("user",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="access",
            traces=(
                (
                    User(
                        (
                            "What access does {user} have to document {document} in the sample registry?",
                            "Look up {user}'s sample permission for {document}.",
                            "Check the sample registry for {user}'s access to document {document}.",
                            "Which permission does {user} have on {document} in the sample registry?",
                            "Find the sample document access for user {user} and document {document}.",
                            "Look up the permission for {user} on document {document} in the sample registry.",
                            "Does the sample registry list access for {user} to {document}? Report the permission.",
                            "Retrieve {user}'s registered sample access to document {document}.",
                            "For document {document}, what permission is recorded for {user} in the sample registry?",
                            "Consult the sample registry and report {user}'s access to {document}.",
                            "What is the sample permission of user {user} for document {document}?",
                            "Get the access record for {user} on {document} from the sample registry.",
                        )
                    ),
                    Call("docs_user_access_lookup"),
                    Assistant(("The registry reports {result}.", "Access: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="pending_request",
            traces=(
                (
                    User(
                        (
                            "Is there an unanswered request from {user} for document {document_id} in the sample request queue?",
                            "Check the sample queue for an access request on {document_id} from {user} that is still waiting for a decision.",
                        )
                    ),
                    Call("find_pending_access_request"),
                    Assistant(("Request queue: {result}.",)),
                ),
            ),
            cases=request_cases,
        ),
        Task(
            id="link_visibility",
            traces=(
                (
                    User(
                        (
                            "Who can use the sharing link for sample document {document_id}?",
                            "Tell me the link audience configured on sample document {document_id}, regardless of individual invitations.",
                        )
                    ),
                    Call("lookup_link_visibility"),
                    Assistant(("Link visibility: {result}.",)),
                ),
            ),
            cases=visibility_cases,
        ),
        Task(
            id="workspace_role",
            traces=(
                (
                    User(
                        (
                            "What role does {user} hold across the sample workspace {workspace}?",
                            "Check {user}’s workspace-level membership in {workspace}, not any individual document permission.",
                        )
                    ),
                    Call("get_user_workspace_role"),
                    Assistant(("Their workspace role is {result}.",)),
                ),
            ),
            cases=role_cases,
        ),
        Task(
            id="share_note",
            traces=(
                (
                    User(
                        (
                            "What note was attached when {user} was invited to sample document {document_id}?",
                            "Read the message that accompanied {user}’s invitation to sample document {document_id}.",
                        )
                    ),
                    Call("read_document_share_note"),
                    Assistant(("Invitation note: {result}",)),
                ),
            ),
            cases=share_note_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_user_access_lookup": (prepare, resolve),
    "find_pending_access_request": (direct_case, resolve_find_pending_access_request),
    "lookup_link_visibility": (direct_case, resolve_lookup_link_visibility),
    "get_user_workspace_role": (direct_case, resolve_get_user_workspace_role),
    "read_document_share_note": (direct_case, resolve_read_document_share_note),
}
