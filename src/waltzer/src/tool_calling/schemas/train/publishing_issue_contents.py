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


ISSUES = {
    "I-101": ("Aster", "Beacon"),
    "I-102": ("Current", "Drift", "Echo"),
    "I-103": ("Folio", "Grove"),
    "I-104": ("Harbor", "Islet", "Juniper"),
}


def cases(rng, count):
    for _ in range(count):
        yield {"issue": rng.choice(tuple(ISSUES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(issue):
    return ", ".join(ISSUES[issue])


ISSUE_DETAILS = {
    "I-101": ("2027-01-14", "Cover by Lark Workshop", 48, ()),
    "I-102": (
        "2027-02-11",
        "Cover photo by Ivo Dane",
        64,
        ("Corrected a name in Drift",),
    ),
    "I-103": (
        "2027-03-18",
        "Cover by Mara Vale",
        56,
        ("Fixed the Folio map key", "Updated the Grove caption"),
    ),
    "I-104": ("2027-04-15", "Cover by North Quay Studio", 72, ()),
}


def cases_get_issue_publication_date(rng, count):
    for _ in range(count):
        yield {"issue_id": rng.choice(tuple(ISSUE_DETAILS))}


def get_issue_publication_date(issue_id):
    return ISSUE_DETAILS[issue_id][0]


def cases_lookup_issue_cover_credit(rng, count):
    for _ in range(count):
        yield {"issue_id": rng.choice(tuple(ISSUE_DETAILS))}


def lookup_issue_cover_credit(issue_id):
    return ISSUE_DETAILS[issue_id][1]


def cases_count_issue_pages(rng, count):
    for _ in range(count):
        yield {"issue_id": rng.choice(tuple(ISSUE_DETAILS))}


def count_issue_pages(issue_id):
    return str(ISSUE_DETAILS[issue_id][2])


def cases_list_issue_corrections(rng, count):
    for _ in range(count):
        yield {"issue_id": rng.choice(tuple(ISSUE_DETAILS))}


def list_issue_corrections(issue_id):
    return "; ".join(ISSUE_DETAILS[issue_id][3]) or "none"


SCHEMA = Schema(
    id="publishing_issue_contents",
    tools=(
        Tool(
            id="publishing_issue_contents",
            names=(
                "get_issue_contents",
                "list_issue_articles",
                "lookup_issue_articles",
                "find_issue_contents",
                "show_issue_articles",
                "retrieve_issue_contents",
                "query_issue_registry",
                "get_assigned_articles",
                "list_articles_in_issue",
                "read_issue_contents",
            ),
            descriptions=(
                "Look up articles assigned to an issue in the sample issue registry.",
                "List the assigned articles for a named issue.",
                "Retrieve the articles recorded for an issue in the sample registry.",
                "Find the contents assigned to the specified issue.",
                "Show the sample registry's article assignments for an issue.",
                "Query the issue registry for its assigned articles.",
                "Return the list of articles belonging to a recorded issue.",
                "Read an issue's article list from the sample registry.",
                "Identify articles assigned to the given issue.",
                "Get the registered article contents of an issue.",
            ),
            parameters=(Parameter(names=("issue", "issue_id")),),
        ),
        Tool(
            id="get_issue_publication_date",
            names=("get_issue_publication_date",),
            descriptions=("Look up an issue's scheduled release date.",),
            parameters=(Parameter(("issue_id",)),),
        ),
        Tool(
            id="lookup_issue_cover_credit",
            names=("lookup_issue_cover_credit",),
            descriptions=("Return the credit line for the issue cover.",),
            parameters=(Parameter(("issue_id",)),),
        ),
        Tool(
            id="count_issue_pages",
            names=("count_issue_pages",),
            descriptions=("Report the final page count of an issue.",),
            parameters=(Parameter(("issue_id",)),),
        ),
        Tool(
            id="list_issue_corrections",
            names=("list_issue_corrections",),
            descriptions=("List correction notices associated with a released issue.",),
            parameters=(Parameter(("issue_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="contents",
            traces=(
                (
                    User(
                        (
                            "Which articles are assigned to issue {issue} in the sample registry?",
                            "Look up the contents of issue {issue} in the sample issue registry.",
                            "List the articles recorded for issue {issue} in the sample registry.",
                            "What articles does the sample issue registry assign to {issue}?",
                            "Retrieve the registered article contents of issue {issue}.",
                            "Check the sample registry for articles assigned to {issue}.",
                            "Show the article list for issue {issue} from the sample registry.",
                            "Find all articles belonging to issue {issue} in the sample registry.",
                            "Query the issue registry for the contents of {issue}.",
                            "Which article titles are listed under {issue} in the sample issue registry?",
                            "Read the assigned articles for issue {issue} from the registry.",
                            "Give the sample registry's contents for issue {issue}.",
                        )
                    ),
                    Call("publishing_issue_contents"),
                    Assistant(("Articles: {result}.", "Assigned articles: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_issue_publication_date",
            traces=(
                (
                    User(
                        (
                            "When is issue {issue_id} scheduled to go live?",
                            "Which publication date should I put on the launch calendar for {issue_id}?",
                        )
                    ),
                    Call("get_issue_publication_date"),
                    Assistant(("It goes live on {result}.", "{result}")),
                ),
            ),
            cases=cases_get_issue_publication_date,
        ),
        Task(
            id="lookup_issue_cover_credit",
            traces=(
                (
                    User(
                        (
                            "What credit should we print for the cover of {issue_id}?",
                            "Quote the cover art credit recorded in the sample registry for issue {issue_id}.",
                        )
                    ),
                    Call("lookup_issue_cover_credit"),
                    Assistant(("Cover credit: {result}", "{result}")),
                ),
            ),
            cases=cases_lookup_issue_cover_credit,
        ),
        Task(
            id="count_issue_pages",
            traces=(
                (
                    User(
                        (
                            "How many pages are in the final layout for issue {issue_id}?",
                            "What final page count is logged for {issue_id} in the sample issue registry?",
                        )
                    ),
                    Call("count_issue_pages"),
                    Assistant(("The final layout has {result} pages.", "{result}")),
                ),
            ),
            cases=cases_count_issue_pages,
        ),
        Task(
            id="list_issue_corrections",
            traces=(
                (
                    User(
                        (
                            "Which corrections, if any, have been logged for issue {issue_id}?",
                            "Read the notices of corrections recorded under {issue_id} in the sample registry.",
                        )
                    ),
                    Call("list_issue_corrections"),
                    Assistant(("Recorded corrections: {result}.", "{result}")),
                ),
            ),
            cases=cases_list_issue_corrections,
        ),
    ),
)


SIMULATIONS = {
    "publishing_issue_contents": (prepare, resolve),
    "get_issue_publication_date": (prepare, get_issue_publication_date),
    "lookup_issue_cover_credit": (prepare, lookup_issue_cover_credit),
    "count_issue_pages": (prepare, count_issue_pages),
    "list_issue_corrections": (prepare, list_issue_corrections),
}
