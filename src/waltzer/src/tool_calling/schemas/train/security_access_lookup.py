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


ACCESS = {
    "vault": {"Ari": "read", "Bea": "none", "Cal": "write"},
    "portal": {"Ari": "write", "Bea": "read", "Cal": "none"},
    "reports": {"Ari": "none", "Bea": "write", "Cal": "read"},
}


def cases(rng, count):
    for _ in range(count):
        yield {
            "user": rng.choice(("Ari", "Bea", "Cal")),
            "resource": rng.choice(tuple(ACCESS)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(user, resource):
    return f"{user} on {resource}: {ACCESS[resource][user]}"


CATALOG_METADATA = {
    "vault": ("Collections Desk", "archival"),
    "portal": ("Visitor Services", "public"),
    "reports": ("Editorial Desk", "internal"),
}
SAMPLE_TEAMS = {"Ari": "Exhibitions", "Bea": "Collections", "Cal": "Visitor Services"}
SAMPLE_ROLE_LABELS = {
    "reader": ("read",),
    "editor": ("read", "write"),
    "visitor": ("none",),
}


def cases_get_resource_catalog_owner(rng, count):
    for _ in range(count):
        yield {"resource_id": rng.choice(tuple(CATALOG_METADATA))}


def get_resource_catalog_owner(resource_id):
    return CATALOG_METADATA[resource_id][0]


def cases_get_user_sample_team(rng, count):
    for _ in range(count):
        yield {"user_name": rng.choice(tuple(SAMPLE_TEAMS))}


def get_user_sample_team(user_name):
    return SAMPLE_TEAMS[user_name]


def cases_read_resource_classification(rng, count):
    for _ in range(count):
        yield {"resource_id": rng.choice(tuple(CATALOG_METADATA))}


def read_resource_classification(resource_id):
    return CATALOG_METADATA[resource_id][1]


def cases_list_role_permission_labels(rng, count):
    for _ in range(count):
        yield {"role_id": rng.choice(tuple(SAMPLE_ROLE_LABELS))}


def list_role_permission_labels(role_id):
    return ", ".join(SAMPLE_ROLE_LABELS[role_id])


SCHEMA = Schema(
    id="security_access_lookup",
    tools=(
        Tool(
            id="security_access_lookup",
            names=(
                "get_resource_access",
                "lookup_user_access",
                "check_resource_access",
                "retrieve_user_access",
                "find_user_resource_access",
                "get_user_access_level",
                "lookup_resource_permission",
                "read_sample_access",
                "get_access_for_user",
                "find_resource_access_level",
            ),
            descriptions=(
                "Look up sample resource access.",
                "Retrieve a user's sample access level.",
                "Find a user's access to a sample resource.",
                "Check the sample registry for a user's resource access.",
                "Get the registered access level for a user and resource.",
                "Look up a user-resource pair in the sample registry.",
                "Read a user's access level for a resource.",
                "Retrieve resource access for the specified user.",
                "Find the sample access entry for a user and resource.",
                "Return the registered access level for a resource user.",
            ),
            parameters=(
                Parameter(names=("user", "user_name")),
                Parameter(names=("resource", "resource_id")),
            ),
        ),
        Tool(
            id="get_resource_catalog_owner",
            names=("get_resource_catalog_owner",),
            descriptions=("Look up the recorded owner of a sample resource.",),
            parameters=(Parameter(("resource_id",)),),
        ),
        Tool(
            id="get_user_sample_team",
            names=("get_user_sample_team",),
            descriptions=("Return the sample team assigned to a user.",),
            parameters=(Parameter(("user_name",)),),
        ),
        Tool(
            id="read_resource_classification",
            names=("read_resource_classification",),
            descriptions=("Return a sample resource's sensitivity label.",),
            parameters=(Parameter(("resource_id",)),),
        ),
        Tool(
            id="list_role_permission_labels",
            names=("list_role_permission_labels",),
            descriptions=("List the labels attached to a sample role definition.",),
            parameters=(Parameter(("role_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="access",
            traces=(
                (
                    User(
                        (
                            "What access does {user} have to {resource} in the sample access registry?",
                            "Look up {user}'s access to {resource} in the sample registry.",
                            "Check the sample registry: what is {user}'s access level for {resource}?",
                            "Find the registered permission for {user} on {resource}.",
                            "Retrieve {user}'s sample access level to {resource}.",
                            "In the sample access registry, check {resource} for user {user}.",
                            "For user {user} and resource {resource}, return the sample access level.",
                            "Which access level is recorded for {user} on {resource} in the sample registry?",
                            "Consult the sample registry for {user}'s permission on {resource}.",
                            "Read the sample access entry for {resource} and {user}.",
                            "Give the registered access for {user} to {resource} from the sample registry.",
                            "Use the sample access registry to determine {user}'s access to {resource}.",
                        )
                    ),
                    Call("security_access_lookup"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_resource_catalog_owner",
            traces=(
                (
                    User(
                        (
                            "Who is listed as the owner of {resource_id} in the sample catalog? I need to route a catalog correction.",
                            "Which desk is responsible for the {resource_id} catalog record?",
                        )
                    ),
                    Call("get_resource_catalog_owner"),
                    Assistant(("The sample catalog names the {result}.", "{result}")),
                ),
            ),
            cases=cases_get_resource_catalog_owner,
        ),
        Task(
            id="get_user_sample_team",
            traces=(
                (
                    User(
                        (
                            "Which fictional team is {user_name} assigned to in the sample directory?",
                            "Read the team listed next to {user_name} in the sample staff record.",
                        )
                    ),
                    Call("get_user_sample_team"),
                    Assistant(("The listed team is {result}.", "{result}")),
                ),
            ),
            cases=cases_get_user_sample_team,
        ),
        Task(
            id="read_resource_classification",
            traces=(
                (
                    User(
                        (
                            "Which classification label does the fictional catalog give {resource_id}?",
                            "Read the sample sensitivity label for {resource_id}, without checking any user permissions.",
                        )
                    ),
                    Call("read_resource_classification"),
                    Assistant(("The catalog label is {result}.", "{result}")),
                ),
            ),
            cases=cases_read_resource_classification,
        ),
        Task(
            id="list_role_permission_labels",
            traces=(
                (
                    User(
                        (
                            "What permission labels are listed on the fictional {role_id} role definition?",
                            "Read the labels attached to the {role_id} role in the sample training glossary.",
                        )
                    ),
                    Call("list_role_permission_labels"),
                    Assistant(("The role definition lists {result}.", "{result}")),
                ),
            ),
            cases=cases_list_role_permission_labels,
        ),
    ),
)


SIMULATIONS = {
    "security_access_lookup": (prepare, resolve),
    "get_resource_catalog_owner": (prepare, get_resource_catalog_owner),
    "get_user_sample_team": (prepare, get_user_sample_team),
    "read_resource_classification": (prepare, read_resource_classification),
    "list_role_permission_labels": (prepare, list_role_permission_labels),
}
