from fractions import Fraction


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
        statuses = ["passed", "passed", "failed"]
        rng.shuffle(statuses)
        yield {
            "report": "; ".join(f"T-{i}={status}" for i, status in zip(ids, statuses))
        }


def prepare(*, task_id, case):
    entries = (entry.strip().split("=") for entry in case["report"].split(";"))
    return Decision(
        fields=case,
        arguments={
            "test_id": next(test for test, status in entries if status == "failed")
        },
    )


def resolve(test_id):
    return f"Inspected test: {test_id}"


TEST_SETTINGS = {
    "T-104": (8, ("sample_cart", "tax_table")),
    "T-218": (15, ("price_catalog",)),
    "T-355": (30, ("demo_customer", "order_history")),
    "T-410": (60, ("seed_inventory", "mock_mailbox")),
    "T-623": (10, ("blank_profile",)),
}
QUARANTINES = {
    "checkout": ("T-104", "T-355"),
    "catalog": ("T-218",),
    "profile": ("T-623",),
    "inventory": (),
}


def rate_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 999), rng.randint(3, 8))
        statuses = ["passed"] * rng.randint(0, len(ids))
        statuses += ["failed"] * (len(ids) - len(statuses))
        rng.shuffle(statuses)
        yield {
            "report": "; ".join(f"T-{i}={status}" for i, status in zip(ids, statuses))
        }


def resolve_rate(report):
    entries = report.split("; ")
    return str(
        Fraction(sum(entry.endswith("=passed") for entry in entries), len(entries))
    )


def test_id_cases(rng, count):
    for _ in range(count):
        yield {"test_id": rng.choice(tuple(TEST_SETTINGS))}


def resolve_test_budget(test_id):
    return f"{TEST_SETTINGS[test_id][0]} seconds"


def resolve_fixture_names(test_id):
    return ", ".join(TEST_SETTINGS[test_id][1])


def suite_cases(rng, count):
    for _ in range(count):
        yield {"suite_id": rng.choice(tuple(QUARANTINES))}


def resolve_quarantines(suite_id):
    return ", ".join(QUARANTINES[suite_id]) or "none"


SCHEMA = Schema(
    id="development_inspect_failing_test",
    tools=(
        Tool(
            id="development_inspect_failing_test",
            names=(
                "inspect_test",
                "view_test",
                "inspect_test_by_id",
                "view_test_by_id",
                "examine_test",
                "open_test_inspection",
                "get_test_inspection",
                "inspect_reported_test",
                "view_reported_test",
                "request_test_inspection",
            ),
            descriptions=(
                "Inspect the supplied test.",
                "View a test by ID.",
                "Inspect the specified test by ID.",
                "View the supplied test identifier.",
                "Examine the given test.",
                "Open an inspection of the supplied test.",
                "Get an inspection of a test by ID.",
                "Inspect the specified reported test.",
                "View the specified reported test.",
                "Request an inspection of the given test.",
            ),
            parameters=(Parameter(names=("test_id", "test")),),
        ),
        Tool(
            id="read_test_suite_pass_rate",
            names=("read_test_suite_pass_rate",),
            descriptions=("Calculate the fraction of test entries marked as passed.",),
            parameters=(Parameter(("report",)),),
        ),
        Tool(
            id="lookup_test_execution_budget",
            names=("lookup_test_execution_budget",),
            descriptions=("Return the configured time allowance for a test ID.",),
            parameters=(Parameter(("test_id",)),),
        ),
        Tool(
            id="list_test_fixture_names",
            names=("list_test_fixture_names",),
            descriptions=("List named fixtures associated with a registered test.",),
            parameters=(Parameter(("test_id",)),),
        ),
        Tool(
            id="read_quarantined_test_list",
            names=("read_quarantined_test_list",),
            descriptions=(
                "Show tests excluded from a particular suite's normal runs.",
            ),
            parameters=(Parameter(("suite_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="inspect",
            traces=(
                (
                    User(
                        (
                            "Inspect the failed test in this report (test ID=status): {report}.",
                            "Report {report} uses test ID=status. Inspect the one failed test.",
                            "Find and inspect the failed test in {report}, where entries are test ID=status.",
                            "Which test failed? Inspect it using this test ID=status report: {report}.",
                            "Please inspect the failed test from {report} (test ID=status).",
                            "The report lists test ID=status: {report}. Inspect the test marked failed.",
                            "Identify the one failed test in {report} and inspect it; entries are test ID=status.",
                            "Using {report} as test ID=status pairs, inspect the failing test.",
                            "Open an inspection of the failed test in this test ID=status report: {report}.",
                            "From test statuses {report} (test ID=status), inspect the one that failed.",
                            "Inspect whichever test is marked failed in {report}; the entries are test ID=status.",
                            "Review {report}, which maps test IDs to statuses, and inspect the failed test.",
                        )
                    ),
                    Call("development_inspect_failing_test"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="pass_fraction",
            traces=(
                (
                    User(
                        (
                            "What fraction of tests passed in this report? {report}. Give the reduced fraction.",
                            "Use these test outcomes, {report}, to give the share that passed as a simplified fraction.",
                        )
                    ),
                    Call("read_test_suite_pass_rate"),
                    Assistant(("Fraction passed: {result}.",)),
                ),
            ),
            cases=rate_cases,
        ),
        Task(
            id="test_budget",
            traces=(
                (
                    User(
                        (
                            "How much execution time is configured for sample test {test_id}?",
                            "Give the time allowance for {test_id} from the test registry, not its most recent runtime.",
                        )
                    ),
                    Call("lookup_test_execution_budget"),
                    Assistant(("Time allowance: {result}.",)),
                ),
            ),
            cases=test_id_cases,
        ),
        Task(
            id="fixture_names",
            traces=(
                (
                    User(
                        (
                            "Which named setup fixtures are linked to sample test {test_id}?",
                            "For test ID {test_id}, give the fixture names recorded in its test settings.",
                        )
                    ),
                    Call("list_test_fixture_names"),
                    Assistant(("Test fixtures: {result}.",)),
                ),
            ),
            cases=test_id_cases,
        ),
        Task(
            id="quarantined_tests",
            traces=(
                (
                    User(
                        (
                            "Which test IDs are quarantined for the {suite_id} suite and omitted from normal runs?",
                            "Give the tests currently excluded by quarantine in the sample suite {suite_id}.",
                        )
                    ),
                    Call("read_quarantined_test_list"),
                    Assistant(("Quarantined tests: {result}.",)),
                ),
            ),
            cases=suite_cases,
        ),
    ),
)


SIMULATIONS = {
    "development_inspect_failing_test": (prepare, resolve),
    "read_test_suite_pass_rate": (direct_case, resolve_rate),
    "lookup_test_execution_budget": (direct_case, resolve_test_budget),
    "list_test_fixture_names": (direct_case, resolve_fixture_names),
    "read_quarantined_test_list": (direct_case, resolve_quarantines),
}
