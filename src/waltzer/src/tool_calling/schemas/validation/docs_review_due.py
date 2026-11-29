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
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(100, 1000), 3)
        offsets = [
            rng.choice((-30, -1, 0)),
            rng.choice((1, 2, 30)),
            rng.choice((3, 10, 60)),
        ]
        rng.shuffle(offsets)
        documents = "; ".join(
            f"D-{doc}={(today + timedelta(days=offset)).isoformat()}"
            for doc, offset in zip(ids, offsets)
        )
        yield {"documents": documents, "today": today.isoformat()}


def prepare(*, task_id, case):
    today = date.fromisoformat(case["today"])
    entries = [entry.strip().split("=") for entry in case["documents"].split(";")]
    document = next(
        document for document, due in entries if date.fromisoformat(due) <= today
    )
    return Decision(fields=case, arguments={"document": document})


def resolve(document):
    return f"Review-due document: {document}"


def future_review_cases(rng, count):
    for i in range(count):
        as_of = date(2027, 1, 1) + timedelta(days=rng.randrange(365))
        offsets = [0] + [
            rng.randint(1, 75) if j < i % 4 else -rng.randint(1, 75) for j in range(3)
        ]
        rng.shuffle(offsets)
        ids = rng.sample(range(1000, 10000), len(offsets))
        documents = "; ".join(
            f"DV-{doc}={as_of + timedelta(days=offset)}"
            for doc, offset in zip(ids, offsets)
        )
        yield {"documents": documents, "as_of_date": as_of.isoformat()}


def future_reviews(documents, as_of_date):
    as_of = date.fromisoformat(as_of_date)
    entries = [entry.strip().split("=") for entry in documents.split(";")]
    return (
        "; ".join(
            f"{doc}={due}" for doc, due in entries if date.fromisoformat(due) > as_of
        )
        or "none"
    )


def days_until_cases(rng, count):
    for i in range(count):
        as_of = date(2027, 1, 1) + timedelta(days=rng.randrange(365))
        offset = (-1, 0, 1)[i % 3] * rng.randint(1, 90)
        yield {
            "review_date": (as_of + timedelta(days=offset)).isoformat(),
            "as_of_date": as_of.isoformat(),
        }


def days_until_review(review_date, as_of_date):
    return str((date.fromisoformat(review_date) - date.fromisoformat(as_of_date)).days)


REVISIONS = {"DV-1642": 7, "DV-2915": 19, "DV-4863": 3, "DV-6505": 12, "DV-8211": 24}


def revision_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(REVISIONS))}


def document_revision(document_id):
    return str(REVISIONS[document_id])


SCHEMA = Schema(
    id="docs_review_due_flag",
    tools=(
        Tool(
            id="docs_review_due_flag",
            names=(
                "report_review_due_document",
                "acknowledge_due_document",
                "return_review_due_id",
                "report_selected_review_document",
                "show_due_document_id",
                "confirm_review_due_document",
                "echo_due_document_id",
                "report_document_due_flag",
                "return_selected_due_document",
                "acknowledge_review_flag",
            ),
            descriptions=(
                "Report the supplied document ID as due for review.",
                "Return the selected review-due document identifier.",
                "Acknowledge the provided document as due for review.",
                "Show the selected document ID in a review-due report.",
                "Report a review flag for the provided document ID.",
                "Return the given document identifier with a review-due label.",
                "Confirm the supplied document as the review-due selection.",
                "Echo the selected document ID as due for review.",
                "Present the given document as the review-due document.",
                "Output a review-due label for the supplied document identifier.",
            ),
            parameters=(
                Parameter(names=("document", "document_id", "selected_document")),
            ),
        ),
        Tool(
            id="days_until_document_review",
            names=("days_until_document_review",),
            descriptions=(
                "Calculate the signed days until one document's scheduled review.",
            ),
            parameters=(Parameter(("review_date",)), Parameter(("as_of_date",))),
        ),
        Tool(
            id="list_future_document_reviews",
            names=("list_future_document_reviews",),
            descriptions=(
                "List only documents with review dates strictly after the reference date.",
            ),
            parameters=(Parameter(("documents",)), Parameter(("as_of_date",))),
        ),
        Tool(
            id="inspect_document_revision",
            names=("inspect_document_revision",),
            descriptions=("Return the current revision number for a document ID.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="suggest_review_grace_date",
            names=("suggest_review_grace_date",),
            descriptions=(
                "Add a grace period to a scheduled review date and return the revised date.",
            ),
            parameters=(Parameter(("review_date",)), Parameter(("grace_days",))),
        ),
    ),
    tasks=(
        Task(
            id="review",
            traces=(
                (
                    User(
                        (
                            "As of {today}, flag the document due for review from these ID=review date entries: {documents}. A review is due on or after its review date.",
                            "Today is {today}. Select and flag the one document due for review: {documents}. Each entry is ID=review date; the review date itself counts as due.",
                            "Today is {today}; flag the sole document in {documents} whose ID=review date is today or earlier.",
                            "From ID=review date entries {documents}, flag the document due as of {today}, including its review date.",
                            "As of {today}, which document is due for review? Flag it from {documents}, where entries are ID=review date and equality counts.",
                            "Flag the one review-due ID in {documents}; each entry is ID=review date, and dates on or before {today} are due.",
                            "The date is {today}. In {documents}, entries map ID to review date; flag the sole one due today or earlier.",
                            "Select and flag the document due by {today} from {documents} (ID=review date; the date itself counts).",
                            "Compare the ID=review date entries {documents} with {today}; flag the only document due on or before today.",
                            "For {today}, flag the unique due document from {documents}, interpreting entries as ID=review date and including today.",
                            "Which ID should be flagged as review-due on {today}? Use {documents}, formatted ID=review date; the review date is inclusive.",
                            "Given {documents} as ID=review date pairs, flag the one due by {today}, including a review date equal to today.",
                        )
                    ),
                    Call("docs_review_due_flag"),
                    Assistant(("{result}.", "The review flag is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="future_reviews",
            traces=(
                (
                    User(
                        (
                            "As of {as_of_date}, list only the reviews scheduled after today from these ID=date entries: {documents}. Keep input order.",
                            "From the review register ({documents}), copy the ID and date for each review later than {as_of_date}, in listed order. Omit reviews on that date.",
                        )
                    ),
                    Call("list_future_document_reviews"),
                    Assistant(
                        (
                            "Future reviews: {result}.",
                            "Scheduled after the reference date: {result}.",
                        )
                    ),
                ),
            ),
            cases=future_review_cases,
        ),
        Task(
            id="review_offset",
            traces=(
                (
                    User(
                        (
                            "The next documented review date is {review_date}. How many calendar days away is it as of {as_of_date}? Use negative days if it is past.",
                            "Subtract {as_of_date} from the scheduled review date {review_date} and give the signed number of days.",
                        )
                    ),
                    Call("days_until_document_review"),
                    Assistant(
                        (
                            "Review offset: {result} days.",
                            "The signed interval is {result} days.",
                        )
                    ),
                ),
            ),
            cases=days_until_cases,
        ),
        Task(
            id="revision",
            traces=(
                (
                    User(
                        (
                            "What revision number is on file for {document_id} in the sample document register?",
                            "I am citing {document_id}; give me its current revision number from the sample register.",
                        )
                    ),
                    Call("inspect_document_revision"),
                    Assistant(
                        (
                            "The current revision is {result}.",
                            "Revision number: {result}.",
                        )
                    ),
                ),
            ),
            cases=revision_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_review_due_flag": (prepare, resolve),
    "list_future_document_reviews": (direct_case, future_reviews),
    "days_until_document_review": (direct_case, days_until_review),
    "inspect_document_revision": (direct_case, document_revision),
}
