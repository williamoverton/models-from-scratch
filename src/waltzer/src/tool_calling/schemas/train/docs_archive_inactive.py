from datetime import date, timedelta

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
        cutoff = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(100, 999), 3)
        offsets = [rng.randint(-60, -1), 0, rng.randint(1, 60)]
        rng.shuffle(offsets)
        entries = list(zip(ids, offsets))
        rng.shuffle(entries)
        yield {
            "cutoff": cutoff.isoformat(),
            "documents": "; ".join(
                f"D-{doc}={(cutoff + timedelta(days=offset)).isoformat()}"
                for doc, offset in entries
            ),
        }


def prepare(*, task_id, case):
    cutoff = date.fromisoformat(case["cutoff"])
    entries = [entry.strip().split("=") for entry in case["documents"].split(";")]
    document = next(doc for doc, last in entries if date.fromisoformat(last) < cutoff)
    return Decision(fields=case, arguments={"document": document})


def resolve(document):
    return f"Archive requested for {document}"


ARCHIVE_METADATA = {
    "D-147": ("/archive/editorial", "Emery Ford"),
    "D-263": ("/archive/operations", "Jules Finch"),
    "D-392": ("/archive/product", "Frankie Mills"),
    "D-537": ("/archive/editorial", "Sam Oak"),
    "D-640": ("/archive/training", "Robyn Lake"),
}
RETENTION_ENDS = {
    "ARC-104": "2027-06-30",
    "ARC-213": "2028-12-31",
    "ARC-502": "2030-03-31",
    "ARC-611": "2029-09-30",
}


def archive_preview_cases(rng, count):
    for _ in range(count):
        cutoff = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        documents = rng.sample(tuple(ARCHIVE_METADATA), 3)
        offsets = [rng.randint(-60, -1), 0, rng.randint(1, 60)]
        rng.shuffle(offsets)
        yield {
            "cutoff": cutoff.isoformat(),
            "documents": "; ".join(
                f"{doc}={(cutoff + timedelta(days=offset)).isoformat()}"
                for doc, offset in zip(documents, offsets)
            ),
        }


def prepare_archive_preview(*, task_id, case):
    document = prepare(task_id=task_id, case=case).arguments["document"]
    return Decision(fields=case, arguments={"document_id": document})


def resolve_archive_preview(document_id):
    return ARCHIVE_METADATA[document_id][0]


def last_editor_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(ARCHIVE_METADATA))}


def resolve_last_editor(document_id):
    return ARCHIVE_METADATA[document_id][1]


def activity_cases(rng, count):
    for _ in range(count):
        week = date(2026, 1, 5) + timedelta(weeks=rng.randrange(50))
        entries = []
        for doc in rng.sample(
            tuple(ARCHIVE_METADATA), rng.randint(3, len(ARCHIVE_METADATA))
        ):
            last_active = week + timedelta(days=rng.randint(-4, 10))
            entries.append(f"{doc}={last_active.isoformat()}")
        yield {"documents": "; ".join(entries), "week_start": week.isoformat()}


def resolve_week_activity(documents, week_start):
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=7)
    return str(
        sum(
            start <= date.fromisoformat(entry.split("=")[1]) < end
            for entry in documents.split("; ")
        )
    )


def retention_cases(rng, count):
    for _ in range(count):
        yield {"archive_entry": rng.choice(tuple(RETENTION_ENDS))}


def resolve_retention(archive_entry):
    return RETENTION_ENDS[archive_entry]


SCHEMA = Schema(
    id="docs_archive_inactivity_cutoff",
    tools=(
        Tool(
            id="docs_archive_inactivity_cutoff",
            names=(
                "archive_document",
                "request_document_archive",
                "submit_document_archive",
                "archive_document_by_id",
                "record_archive_request",
                "request_archive_by_id",
                "submit_archive_request",
                "queue_document_archive",
                "register_document_archive",
                "archive_named_document",
            ),
            descriptions=(
                "Request archival of the specified document.",
                "Submit a document ID for archival.",
                "Submit the specified document ID for archival.",
                "Request archival of a document by ID.",
                "Record an archive request for the given document.",
                "Request an archive for the supplied document identifier.",
                "Submit an archival request for a document.",
                "Queue the specified document for archival.",
                "Register a document archival request.",
                "Request archival of the named document.",
            ),
            parameters=(Parameter(names=("document", "document_id")),),
        ),
        Tool(
            id="preview_document_archive_location",
            names=("preview_document_archive_location",),
            descriptions=(
                "Show the destination folder for an archive move without making the move.",
            ),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="read_document_last_editor",
            names=("read_document_last_editor",),
            descriptions=(
                "Return the last editor of a known document, not the edit date.",
            ),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="count_document_activity_by_week",
            names=("count_document_activity_by_week",),
            descriptions=("Return weekly activity totals without document IDs.",),
            parameters=(
                Parameter(("documents",)),
                Parameter(("week_start",)),
            ),
        ),
        Tool(
            id="lookup_archive_retention_end",
            names=("lookup_archive_retention_end",),
            descriptions=(
                "Return the retention end date for an existing archive entry.",
            ),
            parameters=(Parameter(("archive_entry",)),),
        ),
    ),
    tasks=(
        Task(
            id="archive",
            traces=(
                (
                    User(
                        (
                            "Archive the one document last active strictly before {cutoff}. Entries are ID=last active date: {documents}.",
                            "Using {cutoff} as the inactivity cutoff, archive the document whose last active date is earlier than the cutoff (not equal): {documents}. Entries are ID=date.",
                            "From {documents} (ID=last active date), archive the document last active before {cutoff}, excluding equality.",
                            "Find and archive the document whose last active date precedes {cutoff}, not one equal to it; ID=date entries: {documents}.",
                            "The inactivity cutoff is {cutoff}. Archive the document last active strictly earlier from {documents} (ID=date).",
                            "Which document was last active before {cutoff}? Archive it using {documents} (ID=last active date); equality does not qualify.",
                            "Use the ID=last active date entries {documents} to archive the document inactive since strictly before {cutoff}.",
                            "Archive the document with a last active date less than {cutoff}; {documents} lists ID=date and dates equal to the cutoff are excluded.",
                            "Please archive the one document last active earlier than {cutoff}, not on it. Entries are ID=last active date: {documents}.",
                            "Among {documents} (ID=last active date), archive the document whose last activity predates the exclusive cutoff {cutoff}.",
                            "Identify and archive the document last active strictly before {cutoff}, using {documents} as ID=date pairs.",
                            "For the cutoff {cutoff}, archive the document last active before, but not on, that date; {documents} gives ID=last active date.",
                        )
                    ),
                    Call("docs_archive_inactivity_cutoff"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="archive_preview",
            traces=(
                (
                    User(
                        (
                            "The last-active dates are {documents}. Where would the document active strictly before {cutoff} go if archived? Do not move it.",
                            "Using {documents}, locate the one document whose last activity precedes {cutoff}, not the one equal to it. Show only the proposed archive folder.",
                        )
                    ),
                    Call("preview_document_archive_location"),
                    Assistant(("Proposed archive destination: {result}.",)),
                ),
            ),
            cases=archive_preview_cases,
        ),
        Task(
            id="last_editor",
            traces=(
                (
                    User(
                        (
                            "Who last edited sample document {document_id}? I do not need the date.",
                            "Give the name attached to the most recent edit of {document_id} in the sample document log.",
                        )
                    ),
                    Call("read_document_last_editor"),
                    Assistant(("Last editor: {result}.",)),
                ),
            ),
            cases=last_editor_cases,
        ),
        Task(
            id="activity_total",
            traces=(
                (
                    User(
                        (
                            "These records are document=last active date: {documents}. How many dates fall in the seven days beginning {week_start}?",
                            "Use {documents} to count documents with last activity in the week starting {week_start}, including that Monday, and skip document IDs.",
                        )
                    ),
                    Call("count_document_activity_by_week"),
                    Assistant(("Documents last active that week: {result}.",)),
                ),
            ),
            cases=activity_cases,
        ),
        Task(
            id="retention_end",
            traces=(
                (
                    User(
                        (
                            "When is the retention period scheduled to end for sample archive entry {archive_entry}?",
                            "Look up the final retention date for {archive_entry}, which is already archived.",
                        )
                    ),
                    Call("lookup_archive_retention_end"),
                    Assistant(("Retention end date: {result}.",)),
                ),
            ),
            cases=retention_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_archive_inactivity_cutoff": (prepare, resolve),
    "preview_document_archive_location": (
        prepare_archive_preview,
        resolve_archive_preview,
    ),
    "read_document_last_editor": (direct_case, resolve_last_editor),
    "count_document_activity_by_week": (direct_case, resolve_week_activity),
    "lookup_archive_retention_end": (direct_case, resolve_retention),
}
