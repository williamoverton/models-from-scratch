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
        files = rng.sample(
            [
                "auth.py",
                "billing.py",
                "search.py",
                "profile.py",
                "catalog.py",
                "deploy.py",
            ],
            3,
        )
        errors = rng.sample(range(1, 25), 3)
        yield {
            "report": "; ".join(f"{file}={error}" for file, error in zip(files, errors))
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["report"].split(";")]
    file = max(entries, key=lambda entry: int(entry[1]))[0]
    return Decision(fields=case, arguments={"file": file})


def resolve(file):
    return f"Flagged file: {file}"


LINT_RULES = {
    "auth.py": ("unused-import", "line-too-long"),
    "billing.py": ("missing-docstring", "bare-except"),
    "search.py": ("unused-variable", "redefined-name"),
    "profile.py": ("unused-import",),
    "catalog.py": ("line-too-long", "trailing-whitespace"),
    "deploy.py": ("missing-docstring", "undefined-name"),
}
FLAG_AUTHORS = {
    "LF-103": "Ellis Finch",
    "LF-128": "Drew Rain",
    "LF-211": "Rory Birch",
    "LF-259": "Parker Hall",
}


def resolve_total(report):
    return str(sum(int(entry.split("=")[1]) for entry in report.split("; ")))


def lint_file_cases(rng, count):
    for _ in range(count):
        yield {"file_path": rng.choice(tuple(LINT_RULES))}


def resolve_rules(file_path):
    return ", ".join(LINT_RULES[file_path])


def density_cases(rng, count):
    for _ in range(count):
        yield {
            "error_count": str(rng.randint(0, 30)),
            "line_count": str(rng.randint(75, 3500)),
        }


def resolve_density(error_count, line_count):
    return f"{int(error_count) * 1000 / int(line_count):.2f} errors per 1,000 lines"


def flag_cases(rng, count):
    for _ in range(count):
        yield {"flag_id": rng.choice(tuple(FLAG_AUTHORS))}


def resolve_flag_author(flag_id):
    return FLAG_AUTHORS[flag_id]


SCHEMA = Schema(
    id="development_flag_most_lint_errors",
    tools=(
        Tool(
            id="development_flag_most_lint_errors",
            names=(
                "flag_lint_file",
                "flag_file",
                "mark_lint_file",
                "flag_file_for_lint_review",
                "mark_file_for_lint_review",
                "record_lint_flag",
                "submit_lint_file",
                "flag_lint_review",
                "register_lint_flag",
                "identify_lint_file",
            ),
            descriptions=(
                "Flag the supplied file.",
                "Flag a file for lint review.",
                "Flag the supplied file for lint review.",
                "Mark the given file for lint review.",
                "Flag a file identifier for lint review.",
                "Record a lint-review flag for the supplied file.",
                "Submit the specified file for lint review.",
                "Flag the named file for review of lint errors.",
                "Register a lint flag for the given file.",
                "Identify the supplied file for lint review.",
            ),
            parameters=(Parameter(names=("file", "file_path")),),
        ),
        Tool(
            id="sum_lint_report_errors",
            names=("sum_lint_report_errors",),
            descriptions=("Return the total number of lint errors across the report.",),
            parameters=(Parameter(("report",)),),
        ),
        Tool(
            id="read_file_lint_rule_summary",
            names=("read_file_lint_rule_summary",),
            descriptions=("List configured lint rule names for a file.",),
            parameters=(Parameter(("file_path",)),),
        ),
        Tool(
            id="calculate_normalized_lint_density",
            names=("calculate_normalized_lint_density",),
            descriptions=(
                "Calculate the error count per thousand lines for one file.",
            ),
            parameters=(
                Parameter(("error_count",)),
                Parameter(("line_count",)),
            ),
        ),
        Tool(
            id="lookup_lint_flag_author",
            names=("lookup_lint_flag_author",),
            descriptions=("Return who added an existing lint review flag.",),
            parameters=(Parameter(("flag_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Flag the file with the most lint errors. Report file=error count: {report}.",
                            "From lint counts {report} (file=count), flag the file with the highest count.",
                            "Using {report} as file=lint error count, flag the file with the most errors.",
                            "Which file has the greatest lint error count? Flag it; report file=count: {report}.",
                            "Flag the highest-count file in this lint report, where entries are file=count: {report}.",
                            "Please flag the file with the maximum lint errors in {report} (file=error count).",
                            "The lint report is {report}, with file=error count entries. Flag the file with the most.",
                            "Find and flag the file with the largest lint error count from {report} (file=count).",
                            "For lint counts {report}, given as file=count, flag the file with the highest count.",
                            "Inspect the lint counts {report} (file=error count) and flag the worst file by count.",
                            "Identify and flag the file with the most lint errors; the file=count report is {report}.",
                            "From these file=lint error count entries, flag the file with the greatest count: {report}.",
                        )
                    ),
                    Call("development_flag_most_lint_errors"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="total_errors",
            traces=(
                (
                    User(
                        (
                            "Add up the lint error counts across this report: {report}. Do not flag a file.",
                            "How many lint errors are there altogether in these file=count entries? {report}.",
                        )
                    ),
                    Call("sum_lint_report_errors"),
                    Assistant(("Total lint errors: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="configured_rules",
            traces=(
                (
                    User(
                        (
                            "Which lint rules are configured for {file_path} in the sample project?",
                            "For {file_path}, show the names of the active rules, not how many errors they found.",
                        )
                    ),
                    Call("read_file_lint_rule_summary"),
                    Assistant(("Configured rules: {result}.",)),
                ),
            ),
            cases=lint_file_cases,
        ),
        Task(
            id="error_density",
            traces=(
                (
                    User(
                        (
                            "A source file has {error_count} lint errors and {line_count} lines. Give errors per 1,000 lines to two decimals.",
                            "Normalize {error_count} errors across {line_count} lines to a rate per thousand lines, rounded to two places.",
                        )
                    ),
                    Call("calculate_normalized_lint_density"),
                    Assistant(("Lint density: {result}.",)),
                ),
            ),
            cases=density_cases,
        ),
        Task(
            id="flag_author",
            traces=(
                (
                    User(
                        (
                            "Who added the existing lint review flag {flag_id}?",
                            "Look up the person recorded as the author of flag {flag_id} in the sample lint ledger.",
                        )
                    ),
                    Call("lookup_lint_flag_author"),
                    Assistant(("Flagged by {result}.",)),
                ),
            ),
            cases=flag_cases,
        ),
    ),
)


SIMULATIONS = {
    "development_flag_most_lint_errors": (prepare, resolve),
    "sum_lint_report_errors": (direct_case, resolve_total),
    "read_file_lint_rule_summary": (direct_case, resolve_rules),
    "calculate_normalized_lint_density": (direct_case, resolve_density),
    "lookup_lint_flag_author": (direct_case, resolve_flag_author),
}
