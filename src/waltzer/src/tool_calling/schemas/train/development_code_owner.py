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
    "auth.py": "Identity",
    "billing.py": "Payments",
    "search.py": "Discovery",
    "catalog.py": "Merchandising",
    "profile.py": "Accounts",
    "deploy.py": "Platform",
}


def cases(rng, count):
    for _ in range(count):
        files = rng.sample(tuple(OWNERS), 3)
        yield {"files": ", ".join(files), "file": rng.choice(files)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"file": case["file"]})


def resolve(file):
    return f"{file}: {OWNERS[file]}"


LAST_EDITORS = {
    "auth.py": "Avery Stone",
    "billing.py": "Rowan Bell",
    "search.py": "Jamie Moss",
    "catalog.py": "Quinn Lake",
    "profile.py": "Robin Reed",
    "deploy.py": "Cameron Finch",
}
REVIEWERS = {
    ("auth.py", "CR-18"): ("Rowan Bell", "Robin Reed"),
    ("billing.py", "CR-23"): ("Jamie Moss", "Quinn Lake"),
    ("search.py", "CR-23"): ("Cameron Finch",),
    ("catalog.py", "CR-30"): ("Avery Stone", "Robin Reed"),
    ("deploy.py", "CR-42"): ("Quinn Lake",),
}
DEFAULT_OWNERS = {
    "sample-shop": "Store Platform",
    "sample-index": "Search Operations",
    "sample-mobile": "Mobile Infrastructure",
}
LICENSES = {
    "auth.py": "Apache-2.0",
    "billing.py": "Apache-2.0",
    "search.py": "MIT",
    "catalog.py": "MIT",
    "profile.py": "BSD-3-Clause",
    "deploy.py": "BSD-3-Clause",
}


def file_path_cases(rng, count):
    for _ in range(count):
        yield {"file_path": rng.choice(tuple(OWNERS))}


def resolve_editor(file_path):
    return LAST_EDITORS[file_path]


def reviewer_cases(rng, count):
    for _ in range(count):
        file_path, change_id = rng.choice(tuple(REVIEWERS))
        yield {"file_path": file_path, "change_id": change_id}


def resolve_reviewers(file_path, change_id):
    return ", ".join(REVIEWERS[file_path, change_id])


def default_owner_cases(rng, count):
    for _ in range(count):
        yield {"repository": rng.choice(tuple(DEFAULT_OWNERS))}


def resolve_default_owner(repository):
    return DEFAULT_OWNERS[repository]


def resolve_license(file_path):
    return LICENSES[file_path]


SCHEMA = Schema(
    id="development_file_code_owner",
    tools=(
        Tool(
            id="development_file_code_owner",
            names=(
                "get_code_owner",
                "lookup_code_owner",
                "find_code_owner",
                "get_file_owner",
                "lookup_file_owner",
                "find_file_owner",
                "retrieve_code_owner",
                "read_owner_registry",
                "identify_file_owner",
                "query_code_owner",
            ),
            descriptions=(
                "Look up the file owner in the sample registry.",
                "Find a file owner in the sample registry.",
                "Find a file’s owner in the sample registry.",
                "Get the registered owner of a sample file.",
                "Look up the supplied file in the sample owner registry.",
                "Find the registered code owner for a file.",
                "Retrieve a file owner from the sample registry.",
                "Read the sample registry owner for a file.",
                "Identify the registered owner of the supplied file.",
                "Query the sample code-owner registry for a file.",
            ),
            parameters=(Parameter(names=("file", "file_path")),),
        ),
        Tool(
            id="lookup_last_file_editor",
            names=("lookup_last_file_editor",),
            descriptions=(
                "Return the author of the latest sample commit touching a file.",
            ),
            parameters=(Parameter(("file_path",)),),
        ),
        Tool(
            id="list_file_reviewers",
            names=("list_file_reviewers",),
            descriptions=("List people who reviewed a file in a particular change.",),
            parameters=(
                Parameter(("file_path",)),
                Parameter(("change_id",)),
            ),
        ),
        Tool(
            id="read_repository_default_owner",
            names=("read_repository_default_owner",),
            descriptions=(
                "Return the repository-wide fallback owner without file overrides.",
            ),
            parameters=(Parameter(("repository",)),),
        ),
        Tool(
            id="lookup_file_license_notice",
            names=("lookup_file_license_notice",),
            descriptions=("Return the license notice listed for a source file.",),
            parameters=(Parameter(("file_path",)),),
        ),
    ),
    tasks=(
        Task(
            id="owner",
            traces=(
                (
                    User(
                        (
                            "Files: {files}. Look up the code owner of {file} in the sample registry.",
                            "From {files}, look up the registered code owner for {file}.",
                            "In the sample owner registry, who owns {file}? The files are {files}.",
                            "Find the registered code owner for {file}; the file list is {files}.",
                            "Look up {file} in the sample code-owner registry. Files: {files}.",
                            "Which owner does the sample registry assign to {file}? Available files: {files}.",
                            "For {file}, retrieve the code owner from the sample registry; files: {files}.",
                            "The files are {files}. Please find the registered owner of {file}.",
                            "Using the sample registry, identify the code owner of {file} among {files}.",
                            "Check the sample owner registry for {file}; the file list is {files}.",
                            "Who is the registered code owner of {file} in the sample registry? Files: {files}.",
                            "From the file list {files}, get the sample registry owner for {file}.",
                        )
                    ),
                    Call("development_file_code_owner"),
                    Assistant(("Owner: {result}.", "The registry lists {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="last_editor",
            traces=(
                (
                    User(
                        (
                            "Who authored the latest sample commit that changed {file_path}?",
                            "For {file_path}, give the most recent commit author rather than its registered ownership team.",
                        )
                    ),
                    Call("lookup_last_file_editor"),
                    Assistant(("Latest author: {result}.",)),
                ),
            ),
            cases=file_path_cases,
        ),
        Task(
            id="reviewers",
            traces=(
                (
                    User(
                        (
                            "Who reviewed {file_path} in sample change {change_id}?",
                            "Give the reviewers recorded for {file_path} on the {change_id} change entry.",
                        )
                    ),
                    Call("list_file_reviewers"),
                    Assistant(("Recorded reviewers: {result}.",)),
                ),
            ),
            cases=reviewer_cases,
        ),
        Task(
            id="repository_default",
            traces=(
                (
                    User(
                        (
                            "Which team owns files by default in {repository} if no path-specific rule applies?",
                            "For {repository}, give the fallback ownership team, ignoring file-level overrides.",
                        )
                    ),
                    Call("read_repository_default_owner"),
                    Assistant(("Fallback team: {result}.",)),
                ),
            ),
            cases=default_owner_cases,
        ),
        Task(
            id="license_notice",
            traces=(
                (
                    User(
                        (
                            "Which SPDX notice is listed for {file_path}?",
                            "Look up the license identifier attached to the sample source file {file_path}.",
                        )
                    ),
                    Call("lookup_file_license_notice"),
                    Assistant(("License notice: {result}.",)),
                ),
            ),
            cases=file_path_cases,
        ),
    ),
)


SIMULATIONS = {
    "development_file_code_owner": (prepare, resolve),
    "lookup_last_file_editor": (direct_case, resolve_editor),
    "list_file_reviewers": (direct_case, resolve_reviewers),
    "read_repository_default_owner": (direct_case, resolve_default_owner),
    "lookup_file_license_notice": (direct_case, resolve_license),
}
