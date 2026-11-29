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
        ids = rng.sample(range(100, 999), 3)
        versions = rng.sample(range(1, 21), 3)
        entries = list(zip(ids, versions))
        rng.shuffle(entries)
        yield {"versions": "; ".join(f"D-{doc}=v{version}" for doc, version in entries)}


def prepare(*, task_id, case):
    entries = [entry.strip().split("=v") for entry in case["versions"].split(";")]
    document = max(entries, key=lambda entry: int(entry[1]))[0]
    return Decision(fields=case, arguments={"document": document})


def resolve(document):
    return f"Selected document: {document}"


REVISIONS = {
    ("D-147", "v9"): ("2026-02-19T09:00Z", "Corrected the equipment checkout steps"),
    ("D-147", "v11"): ("2026-03-03T10:30Z", "Added a return checklist"),
    ("D-392", "v12"): ("2026-02-18T13:00Z", "Added a troubleshooting section"),
    ("D-392", "v14"): ("2026-03-05T08:45Z", "Replaced the obsolete screenshots"),
    ("D-601", "v6"): ("2026-02-23T14:10Z", "Clarified the spelling conventions"),
    ("D-721", "v17"): ("2026-02-25T16:20Z", "Reorganized the release schedule"),
    ("D-801", "v3"): ("2026-02-19T12:00Z", "Fixed the reference URLs"),
}


def notes_cases(rng, count):
    for _ in range(count):
        documents = rng.sample(
            tuple(dict.fromkeys(document for document, _ in REVISIONS)), 3
        )
        entries = [
            rng.choice([key for key in REVISIONS if key[0] == document])
            for document in documents
        ]
        yield {
            "versions": "; ".join(
                f"{document}={version}" for document, version in entries
            )
        }


def prepare_notes(*, task_id, case):
    entries = (entry.split("=") for entry in case["versions"].split("; "))
    document, version = max(entries, key=lambda entry: int(entry[1][1:]))
    return Decision(
        fields=case, arguments={"document_id": document, "version": version}
    )


def resolve_notes(document_id, version):
    return REVISIONS[document_id, version][1]


def timestamp_cases(rng, count):
    for _ in range(count):
        first, second = rng.sample(tuple(REVISIONS), 2)
        yield {"first_revision": " ".join(first), "second_revision": " ".join(second)}


def resolve_later(first_revision, second_revision):
    later = max(
        (first_revision, second_revision),
        key=lambda revision: REVISIONS[tuple(revision.split())][0],
    )
    return f"{later} ({REVISIONS[tuple(later.split())][0]})"


def distinct_version_cases(rng, count):
    for _ in range(count):
        entries = (
            f"D-{doc}=v{rng.randint(1, 4)}"
            for doc in rng.sample(range(100, 999), rng.randint(3, 7))
        )
        yield {"versions": "; ".join(entries)}


def resolve_distinct_versions(versions):
    return str(len({int(entry.split("=v")[1]) for entry in versions.split("; ")}))


def format_cases(rng, count):
    for _ in range(count):
        number = rng.randint(1, 99)
        version = rng.choice(
            (f"v{number}", f"V{number}", f"{number}", f"v{number}.1", f"rev-{number}")
        )
        yield {"version_text": version}


def resolve_validity(version_text):
    valid = (
        version_text.startswith("v")
        and version_text[1:].isascii()
        and version_text[1:].isdigit()
    )
    return "valid" if valid else "invalid"


SCHEMA = Schema(
    id="docs_highest_version_select",
    tools=(
        Tool(
            id="docs_highest_version_select",
            names=(
                "report_version_selection",
                "identify_document_version",
                "report_selected_document",
                "record_document_selection",
                "return_document_selection",
                "identify_selected_document",
                "report_document_id",
                "return_selected_document",
                "select_document_id",
                "register_document_selection",
            ),
            descriptions=(
                "Report the selected document ID.",
                "Return a selected document identifier without changing the document.",
                "Report the supplied selected document ID without changing it.",
                "Record the selected document identifier without changing the document.",
                "Return the given document selection without modifying the document.",
                "Identify the selected document by its supplied ID.",
                "Report a selected document identifier without changing the document.",
                "Return the supplied selected document ID.",
                "Report the specified document as the selection.",
                "Register the supplied document selection without modifying it.",
            ),
            parameters=(Parameter(names=("document", "document_id")),),
        ),
        Tool(
            id="compare_document_revision_timestamps",
            names=("compare_document_revision_timestamps",),
            descriptions=(
                "Determine which of two revisions was edited later using timestamps.",
            ),
            parameters=(
                Parameter(("first_revision",)),
                Parameter(("second_revision",)),
            ),
        ),
        Tool(
            id="count_distinct_document_versions",
            names=("count_distinct_document_versions",),
            descriptions=(
                "Count unique version values without returning document IDs.",
            ),
            parameters=(Parameter(("versions",)),),
        ),
        Tool(
            id="read_document_revision_notes",
            names=("read_document_revision_notes",),
            descriptions=(
                "Retrieve edit notes for a document version already selected.",
            ),
            parameters=(
                Parameter(("document_id",)),
                Parameter(("version",)),
            ),
        ),
        Tool(
            id="validate_document_version_format",
            names=("validate_document_version_format",),
            descriptions=(
                "Check whether one version value follows the numeric format.",
            ),
            parameters=(Parameter(("version_text",)),),
        ),
    ),
    tasks=(
        Task(
            id="highest",
            traces=(
                (
                    User(
                        (
                            "Select the document with the highest numeric version from these ID=version entries: {versions}.",
                            "Which document has the greatest version number? Entries are ID=version: {versions}.",
                            "From {versions} (ID=version), select the document with the largest numeric version.",
                            "Identify the document with the highest numeric version in these ID=version pairs: {versions}.",
                            "Choose the greatest version number numerically and report its document ID: {versions} (ID=version).",
                            "Using {versions} as document ID=version entries, select the document with the maximum numeric version.",
                            "Which document should be selected by highest numeric version? The ID=version list is {versions}.",
                            "Select the highest-version document from {versions}; entries are ID=version and versions are numeric.",
                            "Find the largest numeric version in {versions} (ID=version) and select its document.",
                            "Given document ID=version records {versions}, select the one with the greatest numeric version.",
                            "Report the document whose numeric version is highest in {versions}; these are ID=version entries.",
                            "Please select the document with the maximum numeric version from ID=version entries {versions}.",
                        )
                    ),
                    Call("docs_highest_version_select"),
                    Assistant(("{result}.", "The selection is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="revision_notes",
            traces=(
                (
                    User(
                        (
                            "Given {versions}, what changed in the highest-numbered revision?",
                            "Find the greatest numeric version in {versions} and give its recorded edit notes rather than just the ID.",
                        )
                    ),
                    Call("read_document_revision_notes"),
                    Assistant(("Revision notes: {result}.",)),
                ),
            ),
            cases=notes_cases,
        ),
        Task(
            id="later_revision",
            traces=(
                (
                    User(
                        (
                            "Which sample revision was edited later by timestamp: {first_revision} or {second_revision}?",
                            "Compare the recorded editing times for {first_revision} and {second_revision}. Report the newer edit and its timestamp.",
                        )
                    ),
                    Call("compare_document_revision_timestamps"),
                    Assistant(("Later edit: {result}.",)),
                ),
            ),
            cases=timestamp_cases,
        ),
        Task(
            id="distinct_versions",
            traces=(
                (
                    User(
                        (
                            "How many distinct numeric version values occur in {versions}? Do not list any documents.",
                            "From {versions}, count unique version numbers, counting duplicates only once.",
                        )
                    ),
                    Call("count_distinct_document_versions"),
                    Assistant(("Distinct versions: {result}.",)),
                ),
            ),
            cases=distinct_version_cases,
        ),
        Task(
            id="version_validity",
            traces=(
                (
                    User(
                        (
                            "Does {version_text} match the version syntax of lowercase v followed by one or more ASCII digits?",
                            "Check {version_text} against the version format: it must start with lowercase v and contain only decimal digits after that.",
                        )
                    ),
                    Call("validate_document_version_format"),
                    Assistant(("Version format: {result}.",)),
                ),
            ),
            cases=format_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_highest_version_select": (prepare, resolve),
    "read_document_revision_notes": (prepare_notes, resolve_notes),
    "compare_document_revision_timestamps": (direct_case, resolve_later),
    "count_distinct_document_versions": (direct_case, resolve_distinct_versions),
    "validate_document_version_format": (direct_case, resolve_validity),
}
