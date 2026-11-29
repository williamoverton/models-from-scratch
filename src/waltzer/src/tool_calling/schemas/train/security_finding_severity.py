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


SEVERITIES = ("low", "medium", "high", "critical")


def cases(rng, count):
    for _ in range(count):
        ids = rng.sample([f"F-{n}" for n in range(100, 200)], 3)
        levels = rng.sample(SEVERITIES, 3)
        yield {
            "findings": "; ".join(
                f"{identifier}={level}" for identifier, level in zip(ids, levels)
            )
        }


def prepare(*, task_id, case):
    findings = [entry.split("=") for entry in case["findings"].split("; ")]
    identifier, _ = max(findings, key=lambda entry: SEVERITIES.index(entry[1]))
    return Decision(fields=case, arguments={"finding": identifier})


def resolve(finding):
    return f"Prioritized finding: {finding}"


_FINDING_RECORDS = {
    "F-101": ("low", "2026-02-12", "training records"),
    "F-104": ("high", "2026-03-05", "document review"),
    "F-112": ("low", "2026-04-19", "training records"),
    "F-125": ("medium", "2026-06-02", "equipment labels"),
    "F-147": ("critical", "2026-07-23", "document review"),
    "F-158": ("high", "2026-09-09", "equipment labels"),
    "F-173": ("medium", "2026-11-20", "document review"),
}


def severity_counts_cases(rng, count):
    ids = tuple(_FINDING_RECORDS)
    for _ in range(count):
        yield {"finding_ids": ", ".join(rng.sample(ids, rng.randint(2, 5)))}


def resolve_severity_counts(finding_ids):
    levels = [_FINDING_RECORDS[identifier][0] for identifier in finding_ids.split(", ")]
    return "; ".join(f"{level}: {levels.count(level)}" for level in SEVERITIES)


def finding_record_cases(rng, count):
    for _ in range(count):
        yield {"finding_id": rng.choice(tuple(_FINDING_RECORDS))}


def resolve_report_date(finding_id):
    return _FINDING_RECORDS[finding_id][1]


def resolve_category(finding_id):
    return _FINDING_RECORDS[finding_id][2]


_REVIEW_TEAMS = {
    "F-101": "Aster Training",
    "F-104": "Birch Publications",
    "F-112": "Cedar Learning",
    "F-125": "Meadow Inventory",
    "F-147": "Aster Records",
    "F-158": "Birch Facilities",
    "F-173": "Cedar Publications",
}


def resolve_review_owner(finding_id):
    return _REVIEW_TEAMS[finding_id]


SCHEMA = Schema(
    id="security_finding_severity",
    tools=(
        Tool(
            id="security_finding_severity",
            names=(
                "prioritize_finding",
                "mark_security_finding",
                "prioritize_security_finding",
                "flag_finding_for_priority",
                "mark_finding_by_id",
                "prioritize_finding_by_id",
                "set_finding_priority",
                "mark_finding_as_priority",
                "prioritize_specified_finding",
                "select_priority_finding",
            ),
            descriptions=(
                "Prioritize a finding by ID.",
                "Mark a security finding.",
                "Prioritize the specified security finding.",
                "Mark a finding as prioritized.",
                "Set priority for the identified finding.",
                "Prioritize the supplied finding.",
                "Mark the given finding for priority.",
                "Select a security finding for prioritization.",
                "Prioritize a finding using its identifier.",
                "Mark the specified finding as a priority.",
            ),
            parameters=(Parameter(names=("finding", "finding_id")),),
        ),
        Tool(
            id="get_finding_review_owner",
            names=("get_finding_review_owner",),
            descriptions=("Look up who is assigned to review a sample finding.",),
            parameters=(Parameter(("finding_id",)),),
        ),
        Tool(
            id="count_findings_by_severity",
            names=("count_findings_by_severity",),
            descriptions=("Return the number of sample findings at each severity.",),
            parameters=(Parameter(("finding_ids",)),),
        ),
        Tool(
            id="lookup_finding_report_date",
            names=("lookup_finding_report_date",),
            descriptions=("Read the report creation date for a finding.",),
            parameters=(Parameter(("finding_id",)),),
        ),
        Tool(
            id="get_finding_category",
            names=("get_finding_category",),
            descriptions=("Return the finding's sample classification category.",),
            parameters=(Parameter(("finding_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="rank",
            traces=(
                (
                    User(
                        (
                            "Findings: {findings}. Severity from lowest to highest is low, medium, high, critical. Prioritize the highest-severity finding.",
                            "Prioritize the highest-ranked finding in {findings}; severity order from highest to lowest is critical, high, medium, low.",
                            "Given {findings}, prioritize the most severe; low < medium < high < critical.",
                            "Rank {findings} by severity and prioritize the top one: critical > high > medium > low.",
                            "Select and prioritize the finding with maximum severity in {findings}; order: low, medium, high, critical.",
                            "In {findings}, prioritize the finding ranked highest by critical, high, medium, then low.",
                            "Mark the most severe finding among {findings}; severity rises from low to medium to high to critical.",
                            "Use severity order critical > high > medium > low to prioritize one finding from {findings}.",
                            "Which finding in {findings} has the highest severity? Prioritize it, using low < medium < high < critical.",
                            "Prioritize the top-severity ID in {findings}; critical outranks high, which outranks medium, then low.",
                            "From {findings}, prioritize the greatest severity on the scale low, medium, high, critical.",
                            "Apply the ranking low < medium < high < critical to {findings} and prioritize the highest finding.",
                        )
                    ),
                    Call("security_finding_severity"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="severity_counts",
            traces=(
                (
                    User(
                        (
                            "For sample findings {finding_ids}, count how many have each recorded severity. Include all severity levels even when the count is zero.",
                            "Give a tally at low, medium, high, and critical for the fictional entries {finding_ids}, without prioritizing them.",
                        )
                    ),
                    Call("count_findings_by_severity"),
                    Assistant(("Severity totals: {result}.", "The tally is {result}.")),
                ),
            ),
            cases=severity_counts_cases,
        ),
        Task(
            id="report_date",
            traces=(
                (
                    User(
                        (
                            "On what date was the report for fictitious finding {finding_id} created?",
                            "What report date is listed for entry {finding_id} in the sample register?",
                        )
                    ),
                    Call("lookup_finding_report_date"),
                    Assistant(
                        (
                            "Report date: {result}.",
                            "The report was created on {result}.",
                        )
                    ),
                ),
            ),
            cases=finding_record_cases,
        ),
        Task(
            id="category",
            traces=(
                (
                    User(
                        (
                            "Under which category is finding {finding_id} filed in the sample records?",
                            "Which sample classification is assigned to the fictional finding {finding_id}?",
                        )
                    ),
                    Call("get_finding_category"),
                    Assistant(
                        (
                            "Classification: {result}.",
                            "The finding is filed under {result}.",
                        )
                    ),
                ),
            ),
            cases=finding_record_cases,
        ),
        Task(
            id="review_owner",
            traces=(
                (
                    User(
                        (
                            "Which team is assigned to review fictional finding {finding_id}?",
                            "Find the review owner recorded for sample finding {finding_id}. Do not change the assignment.",
                        )
                    ),
                    Call("get_finding_review_owner"),
                    Assistant(
                        (
                            "Assigned review team: {result}.",
                            "The finding is assigned to {result}.",
                        )
                    ),
                ),
            ),
            cases=finding_record_cases,
        ),
    ),
)


SIMULATIONS = {
    "security_finding_severity": (prepare, resolve),
    "count_findings_by_severity": (direct_case, resolve_severity_counts),
    "lookup_finding_report_date": (direct_case, resolve_report_date),
    "get_finding_category": (direct_case, resolve_category),
    "get_finding_review_owner": (direct_case, resolve_review_owner),
}
