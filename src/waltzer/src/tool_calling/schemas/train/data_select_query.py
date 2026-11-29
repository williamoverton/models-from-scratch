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


QUERIES = {
    "Q-count": ("SELECT COUNT(*) FROM orders", "3"),
    "Q-sum": ("SELECT SUM(total) FROM orders", "60"),
    "Q-max": ("SELECT MAX(total) FROM orders", "30"),
}
REQUIREMENTS = {
    "Q-count": "the number of orders",
    "Q-sum": "the sum of order totals",
    "Q-max": "the largest order total",
}


def cases(rng, count):
    for _ in range(count):
        ids = list(QUERIES)
        rng.shuffle(ids)
        chosen = rng.choice(ids)
        yield {
            "requirement": REQUIREMENTS[chosen],
            "queries": "; ".join(
                f"{identifier}: {QUERIES[identifier][0]}" for identifier in ids
            ),
        }


def prepare(*, task_id, case):
    query = next(
        identifier
        for identifier, requirement in REQUIREMENTS.items()
        if requirement == case["requirement"]
    )
    return Decision(fields=case, arguments={"query": query})


def resolve(query):
    return f"Ran {query}; result: {QUERIES[query][1]}"


QUERY_METADATA = {
    "Q-count": ("Scan orders, then count rows", "count"),
    "Q-sum": ("Scan orders.total, then calculate the sum", "sum"),
    "Q-max": ("Scan orders.total, then find the maximum", "max"),
}
QUERY_RUNS_MS = {
    "2026-02-05": {"Q-count": 4, "Q-sum": 8, "Q-max": 6},
    "2026-02-12": {"Q-count": 3, "Q-sum": 7, "Q-max": 5},
    "2026-02-19": {"Q-count": 5, "Q-sum": 10, "Q-max": 8},
}


def prepare_plan(*, task_id, case):
    query = prepare(task_id=task_id, case=case).arguments["query"]
    return Decision(fields=case, arguments={"query_id": query})


def resolve_plan(query_id):
    return QUERY_METADATA[query_id][0]


def header_cases(rng, count):
    for _ in range(count):
        yield {"query_id": rng.choice(tuple(QUERIES))}


def resolve_headers(query_id):
    return QUERY_METADATA[query_id][1]


def timing_cases(rng, count):
    for _ in range(count):
        yield {
            "query_id": rng.choice(tuple(QUERIES)),
            "run_date": rng.choice(tuple(QUERY_RUNS_MS)),
        }


def resolve_timing(query_id, run_date):
    return f"{QUERY_RUNS_MS[run_date][query_id]} ms"


ORDER_TABLE_FIELDS = {
    "orders": ("order_id", "customer_id", "total"),
    "orders_daily": ("order_date", "order_count", "total_amount"),
    "orders_archive": ("order_id", "customer_id", "total", "closed_date"),
}


def field_cases(rng, count):
    for _ in range(count):
        yield {"table_name": rng.choice(tuple(ORDER_TABLE_FIELDS))}


def resolve_order_fields(table_name):
    return ", ".join(ORDER_TABLE_FIELDS[table_name])


SCHEMA = Schema(
    id="data_query_selection_run",
    tools=(
        Tool(
            id="data_query_selection_run",
            names=(
                "run_sample_query",
                "execute_sample_query",
                "run_orders_query",
                "execute_orders_query",
                "run_query_by_id",
                "execute_query_id",
                "invoke_sample_query",
                "run_fixed_query",
                "execute_fixed_orders_query",
                "query_sample_orders",
            ),
            descriptions=(
                "Run a named query against the fixed sample orders table.",
                "Execute a query ID on sample orders with totals 10, 20, and 30.",
                "Run the specified query ID on the fixed sample orders table.",
                "Execute the named query against sample orders with totals 10, 20, and 30.",
                "Run a query by ID on the fixed orders sample.",
                "Execute a supplied query ID on the sample orders table.",
                "Invoke a named query against the fixed orders sample.",
                "Run the selected fixed query on sample orders.",
                "Execute the selected query against the fixed orders data.",
                "Query the sample orders table using the given query ID.",
            ),
            parameters=(Parameter(names=("query", "query_id")),),
        ),
        Tool(
            id="preview_sample_query_plan",
            names=("preview_sample_query_plan",),
            descriptions=("Show the plan for a known query without running it.",),
            parameters=(Parameter(("query_id",)),),
        ),
        Tool(
            id="lookup_query_result_headers",
            names=("lookup_query_result_headers",),
            descriptions=(
                "Return expected column labels for a saved query, not result values.",
            ),
            parameters=(Parameter(("query_id",)),),
        ),
        Tool(
            id="read_sample_query_timing",
            names=("read_sample_query_timing",),
            descriptions=(
                "Return recorded runtime statistics for a previous execution.",
            ),
            parameters=(
                Parameter(("query_id",)),
                Parameter(("run_date",)),
            ),
        ),
        Tool(
            id="list_sample_order_fields",
            names=("list_sample_order_fields",),
            descriptions=("List available fields in the sample orders table.",),
            parameters=(Parameter(("table_name",)),),
        ),
    ),
    tasks=(
        Task(
            id="run",
            traces=(
                (
                    User(
                        (
                            "The sample orders table has three rows with totals 10, 20, and 30. Select and run the query returning {requirement}: {queries}.",
                            "Run the query for {requirement} from {queries}. The sample orders table contains totals 10, 20, and 30, one per row.",
                            "Choose and execute the query for {requirement} from {queries}; sample orders has three rows with totals 10, 20, and 30.",
                            "The sample orders rows have totals 10, 20, and 30. Which query in {queries} returns {requirement}? Run it.",
                            "Using the three sample orders with totals 10, 20, and 30, run the query in {queries} that returns {requirement}.",
                            "Select the query for {requirement} from {queries} and execute it on sample orders, whose three row totals are 10, 20, and 30.",
                            "Sample orders contains three rows, totaling 10, 20, and 30 respectively. Run the query among {queries} returning {requirement}.",
                            "From {queries}, execute the query yielding {requirement}; the three sample order totals are 10, 20, and 30.",
                            "Run the appropriate query for {requirement} from {queries}. Sample orders has one row each with totals 10, 20, and 30.",
                            "Given sample orders with three row totals of 10, 20, and 30, select and run the {requirement} query from {queries}.",
                            "Find the query in {queries} returning {requirement} and run it against the sample orders table: three rows with totals 10, 20, and 30.",
                            "The three sample orders have totals 10, 20, and 30. Execute whichever query in {queries} returns {requirement}.",
                        )
                    ),
                    Call("data_query_selection_run"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="preview_plan",
            traces=(
                (
                    User(
                        (
                            "These are the saved queries: {queries}. Which execution steps are planned for the query returning {requirement}? Do not run it.",
                            "Find the saved query for {requirement} in {queries} and show its plan without executing it.",
                        )
                    ),
                    Call("preview_sample_query_plan"),
                    Assistant(("Planned steps: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="query_headers",
            traces=(
                (
                    User(
                        (
                            "What output column label should I expect from saved orders query {query_id}, without running it?",
                            "I am setting up a result grid for {query_id}. What header should it display instead of any actual result?",
                        )
                    ),
                    Call("lookup_query_result_headers"),
                    Assistant(("Expected header: {result}.",)),
                ),
            ),
            cases=header_cases,
        ),
        Task(
            id="run_timing",
            traces=(
                (
                    User(
                        (
                            "How long did the saved query {query_id} take in the recorded run on {run_date}?",
                            "Look up the elapsed runtime for {query_id} on {run_date} in the sample run log. Do not rerun it.",
                        )
                    ),
                    Call("read_sample_query_timing"),
                    Assistant(("Recorded runtime: {result}.",)),
                ),
            ),
            cases=timing_cases,
        ),
        Task(
            id="order_fields",
            traces=(
                (
                    User(
                        (
                            "Which fields are available in the sample orders table named {table_name}?",
                            "I am writing an orders query against {table_name}. List the fields I can reference, without running a query.",
                        )
                    ),
                    Call("list_sample_order_fields"),
                    Assistant(("Available fields: {result}.",)),
                ),
            ),
            cases=field_cases,
        ),
    ),
)


SIMULATIONS = {
    "data_query_selection_run": (prepare, resolve),
    "preview_sample_query_plan": (prepare_plan, resolve_plan),
    "lookup_query_result_headers": (direct_case, resolve_headers),
    "read_sample_query_timing": (direct_case, resolve_timing),
    "list_sample_order_fields": (direct_case, resolve_order_fields),
}
