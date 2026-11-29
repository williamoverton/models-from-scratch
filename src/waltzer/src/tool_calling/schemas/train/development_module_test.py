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
        modules = rng.sample(
            ["auth", "billing", "search", "profile", "catalog", "checkout"], 3
        )
        tests = [f"test_{module}" for module in modules]
        yield {
            "mapping": "; ".join(
                f"{module}={test}" for module, test in zip(modules, tests)
            ),
            "module": rng.choice(modules),
        }


def prepare(*, task_id, case):
    mapping = dict(entry.strip().split("=") for entry in case["mapping"].split(";"))
    return Decision(fields=case, arguments={"test_id": mapping[case["module"]]})


def resolve(test_id):
    return f"Ran test: {test_id}"


MODULE_FIXTURES = {
    "auth": ("test_account", "mock_clock"),
    "billing": ("example_invoice", "sample_tax_table"),
    "search": ("sample_index",),
    "profile": ("blank_profile", "avatar_stub"),
    "catalog": ("product_list",),
    "checkout": ("sample_cart", "mock_receipt"),
}
COVERAGE_SNAPSHOTS = {
    "RUN-204": {
        "auth": 85,
        "billing": 92,
        "search": 76,
        "profile": 80,
        "catalog": 94,
        "checkout": 71,
    },
    "RUN-231": {
        "auth": 87,
        "billing": 91,
        "search": 83,
        "profile": 82,
        "catalog": 94,
        "checkout": 77,
    },
}
RUNNER_TEMPLATES = {
    "pytest": "pytest tests/{module}/test_{module}.py",
    "unittest": "python -m unittest tests.{module}.test_{module}",
}


def resolve_plan(module, mapping):
    tests = dict(entry.split("=") for entry in mapping.split("; "))
    return tests[module]


def coverage_cases(rng, count):
    for _ in range(count):
        yield {
            "module": rng.choice(tuple(MODULE_FIXTURES)),
            "run_id": rng.choice(tuple(COVERAGE_SNAPSHOTS)),
        }


def resolve_coverage(module, run_id):
    return f"{COVERAGE_SNAPSHOTS[run_id][module]}%"


def prerequisite_cases(rng, count):
    for _ in range(count):
        yield {"module": rng.choice(tuple(MODULE_FIXTURES))}


def resolve_prerequisites(module):
    return ", ".join(MODULE_FIXTURES[module])


def command_cases(rng, count):
    for _ in range(count):
        yield {
            "module": rng.choice(tuple(MODULE_FIXTURES)),
            "runner": rng.choice(tuple(RUNNER_TEMPLATES)),
        }


def resolve_template(module, runner):
    return RUNNER_TEMPLATES[runner].format(module=module)


SCHEMA = Schema(
    id="development_run_mapped_test",
    tools=(
        Tool(
            id="development_run_mapped_test",
            names=(
                "run_test",
                "execute_test",
                "run_test_by_id",
                "execute_test_by_id",
                "invoke_test",
                "start_test",
                "run_named_test",
                "execute_named_test",
                "launch_test",
                "run_selected_test",
            ),
            descriptions=(
                "Run the supplied test.",
                "Execute a test by ID.",
                "Run the specified test by ID.",
                "Execute the supplied test identifier.",
                "Invoke the given test.",
                "Start the supplied test.",
                "Run the specified named test.",
                "Execute the given named test.",
                "Launch the supplied test by ID.",
                "Run the selected test identifier.",
            ),
            parameters=(Parameter(names=("test_id", "test")),),
        ),
        Tool(
            id="preview_test_selection_plan",
            names=("preview_test_selection_plan",),
            descriptions=(
                "Show which test the submitted module mapping points to without running it.",
            ),
            parameters=(
                Parameter(("module",)),
                Parameter(("mapping",)),
            ),
        ),
        Tool(
            id="lookup_module_coverage_snapshot",
            names=("lookup_module_coverage_snapshot",),
            descriptions=(
                "Return the module's coverage percentage from a previous run.",
            ),
            parameters=(
                Parameter(("module",)),
                Parameter(("run_id",)),
            ),
        ),
        Tool(
            id="list_module_test_prerequisites",
            names=("list_module_test_prerequisites",),
            descriptions=("List setup fixtures needed for a module's tests.",),
            parameters=(Parameter(("module",)),),
        ),
        Tool(
            id="read_module_test_command_template",
            names=("read_module_test_command_template",),
            descriptions=(
                "Show the command template for a module's test runner without invoking it.",
            ),
            parameters=(
                Parameter(("module",)),
                Parameter(("runner",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="run",
            traces=(
                (
                    User(
                        (
                            "Module {module} changed. Run its test using this module=test mapping: {mapping}.",
                            "Using module=test pairs {mapping}, run the test for changed module {module}.",
                            "Run the test mapped to changed module {module}; module=test pairs: {mapping}.",
                            "The changed module is {module}. Find and execute its test in {mapping} (module=test).",
                            "From the module=test mapping {mapping}, run the test associated with changed module {module}.",
                            "Which test belongs to changed module {module}? Run it using {mapping} (module=test).",
                            "Please execute the test for {module}, the changed module, using the module=test mapping {mapping}.",
                            "A change was made to {module}. Run its mapped test from these module=test pairs: {mapping}.",
                            "Use {mapping} (module=test) to select and run the test for changed module {module}.",
                            "Find the test for changed module {module} in {mapping}, where entries are module=test, and run it.",
                            "Execute the test corresponding to {module}, which changed, according to module=test entries {mapping}.",
                            "The module=test map is {mapping}; run the test assigned to the changed module {module}.",
                        )
                    ),
                    Call("development_run_mapped_test"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="selection_preview",
            traces=(
                (
                    User(
                        (
                            "The {module} module changed and the module=test mapping is {mapping}. Which test would be picked? Do not run it.",
                            "Use {mapping} to show the test planned for {module}, without executing any tests.",
                        )
                    ),
                    Call("preview_test_selection_plan"),
                    Assistant(("Selected test for a future run: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="coverage_snapshot",
            traces=(
                (
                    User(
                        (
                            "What coverage percentage did {module} record in the previous run {run_id}?",
                            "For {module}, read the saved coverage value from sample run {run_id}. Do not rerun the tests.",
                        )
                    ),
                    Call("lookup_module_coverage_snapshot"),
                    Assistant(("Recorded coverage: {result}.",)),
                ),
            ),
            cases=coverage_cases,
        ),
        Task(
            id="prerequisites",
            traces=(
                (
                    User(
                        (
                            "Which setup fixtures should be ready before testing {module}?",
                            "From the sample test setup, give the required fixtures for the {module} module.",
                        )
                    ),
                    Call("list_module_test_prerequisites"),
                    Assistant(("Required fixtures: {result}.",)),
                ),
            ),
            cases=prerequisite_cases,
        ),
        Task(
            id="command_template",
            traces=(
                (
                    User(
                        (
                            "Show the test command template for module {module} using {runner}, without invoking it.",
                            "What command would the sample project form for {module} under the {runner} runner? Print it only.",
                        )
                    ),
                    Call("read_module_test_command_template"),
                    Assistant(("Command: `{result}`.",)),
                ),
            ),
            cases=command_cases,
        ),
    ),
)


SIMULATIONS = {
    "development_run_mapped_test": (prepare, resolve),
    "preview_test_selection_plan": (direct_case, resolve_plan),
    "lookup_module_coverage_snapshot": (direct_case, resolve_coverage),
    "list_module_test_prerequisites": (direct_case, resolve_prerequisites),
    "read_module_test_command_template": (direct_case, resolve_template),
}
