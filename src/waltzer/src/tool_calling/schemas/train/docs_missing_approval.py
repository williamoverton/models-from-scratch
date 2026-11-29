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
        flags = ["approved", "approved", "missing"]
        rng.shuffle(flags)
        entries = list(zip(ids, flags))
        rng.shuffle(entries)
        yield {"approvals": "; ".join(f"D-{doc}={flag}" for doc, flag in entries)}


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["approvals"].split(";")]
    document = next(doc for doc, flag in entries if flag == "missing")
    return Decision(fields=case, arguments={"document": document})


def resolve(document):
    return f"Flagged document: {document}"


APPROVAL_DEADLINES = {
    "D-147": "2026-03-11",
    "D-263": "2026-03-18",
    "D-392": "2026-04-02",
    "D-537": "2026-04-29",
    "D-640": "2026-05-12",
}
APPROVER_ROLES = {
    "release notes": "Release manager",
    "expense guide": "Finance lead",
    "style handbook": "Managing editor",
    "training workbook": "Learning coordinator",
    "support playbook": "Support lead",
}
FLAG_REASONS = (
    "the review window expired",
    "the sign-off is missing",
    "the named approver declined",
)


def approval_count_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 999), rng.randint(3, 7))
        states = rng.choices(("approved", "missing"), k=len(ids))
        yield {
            "approvals": "; ".join(
                f"D-{doc}={state}" for doc, state in zip(ids, states)
            )
        }


def resolve_approval_counts(approvals):
    states = [entry.split("=")[1] for entry in approvals.split("; ")]
    return ", ".join(
        f"{state}: {states.count(state)}" for state in ("approved", "missing")
    )


def deadline_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(APPROVAL_DEADLINES))}


def resolve_deadline(document_id):
    return APPROVAL_DEADLINES[document_id]


def approver_cases(rng, count):
    for _ in range(count):
        yield {"document_category": rng.choice(tuple(APPROVER_ROLES))}


def resolve_approver(document_category):
    return APPROVER_ROLES[document_category]


def flag_preview_cases(rng, count):
    for _ in range(count):
        yield {
            "document_id": rng.choice(tuple(APPROVAL_DEADLINES)),
            "flag_reason": rng.choice(FLAG_REASONS),
        }


def resolve_flag_preview(document_id, flag_reason):
    return f"{document_id} needs approval review because {flag_reason}"


SCHEMA = Schema(
    id="docs_missing_approval_flag",
    tools=(
        Tool(
            id="docs_missing_approval_flag",
            names=(
                "flag_document",
                "mark_document_for_review",
                "flag_document_for_review",
                "mark_document_review",
                "record_document_flag",
                "submit_document_flag",
                "request_document_review",
                "flag_document_id",
                "register_document_flag",
                "add_document_review_flag",
            ),
            descriptions=(
                "Flag the specified document for review.",
                "Mark a document identifier for review.",
                "Flag the supplied document ID for review.",
                "Mark the specified document for review.",
                "Record a review flag for the supplied document.",
                "Submit the selected document identifier as flagged.",
                "Request review of the given document ID.",
                "Flag the specified document identifier for review.",
                "Register a review flag for a document.",
                "Add a review flag for the given document ID.",
            ),
            parameters=(Parameter(names=("document", "document_id")),),
        ),
        Tool(
            id="lookup_document_approval_deadline",
            names=("lookup_document_approval_deadline",),
            descriptions=("Return the scheduled approval deadline for a document.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="count_document_approval_states",
            names=("count_document_approval_states",),
            descriptions=(
                "Count documents in each approval state without identifying them.",
            ),
            parameters=(Parameter(("approvals",)),),
        ),
        Tool(
            id="read_document_approver_role",
            names=("read_document_approver_role",),
            descriptions=(
                "Return the role responsible for approving a document category.",
            ),
            parameters=(Parameter(("document_category",)),),
        ),
        Tool(
            id="preview_approval_flag_message",
            names=("preview_approval_flag_message",),
            descriptions=(
                "Render the message for an approval flag without recording it.",
            ),
            parameters=(
                Parameter(("document_id",)),
                Parameter(("flag_reason",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Flag the document whose approval is missing. Entries are document ID=approval status: {approvals}.",
                            "From {approvals}, flag the one document with a missing approval; the values are ID=approval status.",
                            "Flag the document marked with a missing approval in {approvals} (document ID=approval status).",
                            "Which document lacks approval? Flag it using these ID=approval status entries: {approvals}.",
                            "Review {approvals}, where each entry is document ID=approval status, and flag the one missing approval.",
                            "Find and flag the document whose approval status is missing; ID=status records: {approvals}.",
                            "Using {approvals} as document ID=approval status pairs, flag the document without approval.",
                            "Please flag the document with missing approval from the ID=approval status list {approvals}.",
                            "The approval report is {approvals} (document ID=approval status). Flag the document missing approval.",
                            "Identify the document lacking approval in {approvals} (ID=approval status) and flag it.",
                            "From these document ID=approval status values, flag the one with missing approval: {approvals}.",
                            "Check {approvals}, a document ID=approval status report, and flag the document whose approval is missing.",
                        )
                    ),
                    Call("docs_missing_approval_flag"),
                    Assistant(("{result}.", "Review recorded for {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="state_counts",
            traces=(
                (
                    User(
                        (
                            "Count both the approved and missing entries in {approvals}. Give totals only; do not flag anything.",
                            "The review list is {approvals}. How many documents are in each approval state?",
                        )
                    ),
                    Call("count_document_approval_states"),
                    Assistant(("Approval counts: {result}.",)),
                ),
            ),
            cases=approval_count_cases,
        ),
        Task(
            id="approval_deadline",
            traces=(
                (
                    User(
                        (
                            "By what date is approval due for sample document {document_id}?",
                            "Give the approval deadline listed for {document_id}; no flag is needed.",
                        )
                    ),
                    Call("lookup_document_approval_deadline"),
                    Assistant(("Approval due: {result}.",)),
                ),
            ),
            cases=deadline_cases,
        ),
        Task(
            id="approver_role",
            traces=(
                (
                    User(
                        (
                            "Which role signs off on the {document_category} category?",
                            "Give the role, not a person, responsible for approving documents in the {document_category} category.",
                        )
                    ),
                    Call("read_document_approver_role"),
                    Assistant(("Responsible role: {result}.",)),
                ),
            ),
            cases=approver_cases,
        ),
        Task(
            id="flag_preview",
            traces=(
                (
                    User(
                        (
                            "Draft the approval banner for {document_id} because {flag_reason}. Show the text only; do not record the flag.",
                            "What message would appear if {document_id} were flagged because {flag_reason}? Do not flag it.",
                        )
                    ),
                    Call("preview_approval_flag_message"),
                    Assistant(("Preview: “{result}”.",)),
                ),
            ),
            cases=flag_preview_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_missing_approval_flag": (prepare, resolve),
    "count_document_approval_states": (direct_case, resolve_approval_counts),
    "lookup_document_approval_deadline": (direct_case, resolve_deadline),
    "read_document_approver_role": (direct_case, resolve_approver),
    "preview_approval_flag_message": (direct_case, resolve_flag_preview),
}
