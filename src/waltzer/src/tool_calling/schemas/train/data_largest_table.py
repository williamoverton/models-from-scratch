from statistics import median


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
        tables = rng.sample(
            ("orders", "events", "customers", "products", "sessions", "logs"), 3
        )
        sizes = rng.sample(range(1, 1000), 3)
        entries = list(zip(tables, sizes))
        rng.shuffle(entries)
        yield {"tables": "; ".join(f"{name}={size} GB" for name, size in entries)}


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["tables"].split(";")]
    table = max(entries, key=lambda entry: int(entry[1].split()[0]))[0]
    return Decision(fields=case, arguments={"table": table})


def resolve(table):
    return f"Inspection requested for {table}"


TABLE_INVENTORY = {
    "orders": (24, 1_920_000),
    "events": (60, 11_480_000),
    "customers": (4, 293_500),
    "products": (2, 18_450),
    "sessions": (30, 4_560_000),
    "logs": (90, 28_650_000),
}
INDEX_SNAPSHOTS = {
    "2026-01-01": {
        "orders": 22,
        "events": 41,
        "customers": 6,
        "products": 3,
        "sessions": 17,
        "logs": 54,
    },
    "2026-02-01": {
        "orders": 24,
        "events": 48,
        "customers": 7,
        "products": 3,
        "sessions": 19,
        "logs": 62,
    },
}


def size_cases(rng, count):
    for case in cases(rng, count):
        yield {"table_sizes": case["tables"]}


def resolve_median(table_sizes):
    sizes = [int(entry.split("=")[1].split()[0]) for entry in table_sizes.split("; ")]
    return f"{median(sizes):g} GB"


def partition_cases(rng, count):
    for _ in range(count):
        yield {"table_name": rng.choice(tuple(TABLE_INVENTORY))}


def resolve_partitions(table_name):
    return str(TABLE_INVENTORY[table_name][0])


def row_cases(rng, count):
    for _ in range(count):
        first, second = rng.sample(tuple(TABLE_INVENTORY), 2)
        yield {"first_table": first, "second_table": second}


def resolve_rows(first_table, second_table):
    tables = sorted(
        (first_table, second_table),
        key=lambda table: TABLE_INVENTORY[table][1],
        reverse=True,
    )
    return "; ".join(f"{table}: {TABLE_INVENTORY[table][1]:,} rows" for table in tables)


def index_cases(rng, count):
    for _ in range(count):
        yield {
            "table_name": rng.choice(tuple(TABLE_INVENTORY)),
            "snapshot_date": rng.choice(tuple(INDEX_SNAPSHOTS)),
        }


def resolve_index(table_name, snapshot_date):
    return f"{INDEX_SNAPSHOTS[snapshot_date][table_name]} GB"


SCHEMA = Schema(
    id="data_largest_table_inspect",
    tools=(
        Tool(
            id="data_largest_table_inspect",
            names=(
                "inspect_sample_table",
                "request_table_inspection",
                "inspect_catalog_table",
                "submit_table_inspection",
                "inspect_table_by_name",
                "record_table_inspection",
                "request_sample_table_inspection",
                "flag_table_for_inspection",
                "register_table_inspection",
                "review_sample_table",
            ),
            descriptions=(
                "Request inspection of a named sample table.",
                "Record a table inspection request.",
                "Request inspection of the specified sample table.",
                "Submit the named table for inspection.",
                "Record an inspection request for a sample table.",
                "Register a request to inspect the supplied table.",
                "Request an inspection of the named sample table.",
                "Mark the given sample table for inspection.",
                "Register a table inspection request.",
                "Request review of the specified sample table.",
            ),
            parameters=(Parameter(names=("table", "table_name")),),
        ),
        Tool(
            id="summarize_table_size_distribution",
            names=("summarize_table_size_distribution",),
            descriptions=("Return the median of the listed table sizes.",),
            parameters=(Parameter(("table_sizes",)),),
        ),
        Tool(
            id="lookup_table_partition_count",
            names=("lookup_table_partition_count",),
            descriptions=("Return the number of partitions for a known table.",),
            parameters=(Parameter(("table_name",)),),
        ),
        Tool(
            id="compare_table_row_counts",
            names=("compare_table_row_counts",),
            descriptions=("Compare the recorded row counts of two sample tables.",),
            parameters=(
                Parameter(("first_table",)),
                Parameter(("second_table",)),
            ),
        ),
        Tool(
            id="estimate_table_index_overhead",
            names=("estimate_table_index_overhead",),
            descriptions=(
                "Estimate how much of a table's footprint is allocated to indexes.",
            ),
            parameters=(
                Parameter(("table_name",)),
                Parameter(("snapshot_date",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="inspect",
            traces=(
                (
                    User(
                        (
                            "Inspect the largest table by size. Entries are table=size: {tables}.",
                            "From {tables} (table=size), request inspection of the table with the greatest size.",
                            "Request inspection of the largest table in {tables}, where entries are table=size.",
                            "Which table is largest? Inspect it using these table=size entries: {tables}.",
                            "Using {tables} as table=size pairs, inspect the table with the maximum size.",
                            "Find the greatest size in {tables} (table=size) and request inspection of that table.",
                            "Please inspect the largest table listed in these table=size records: {tables}.",
                            "Select the table with the highest size from {tables} (table=size) and inspect it.",
                            "For {tables}, which gives table=size, request an inspection of the biggest table.",
                            "Inspect the table whose size is greatest among the table=size entries {tables}.",
                            "The table sizes are {tables} (table=size). Request inspection of the largest.",
                            "From these table=size values, identify the largest table and inspect it: {tables}.",
                        )
                    ),
                    Call("data_largest_table_inspect"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="median_size",
            traces=(
                (
                    User(
                        (
                            "What is the median size in GB for these tables? {table_sizes}.",
                            "Given these table sizes, {table_sizes}, give the middle size rather than selecting a table for inspection.",
                        )
                    ),
                    Call("summarize_table_size_distribution"),
                    Assistant(("Median size: {result}.",)),
                ),
            ),
            cases=size_cases,
        ),
        Task(
            id="partitions",
            traces=(
                (
                    User(
                        (
                            "How many partitions does the sample inventory show for {table_name}?",
                            "Look up {table_name} and tell me its recorded partition total.",
                        )
                    ),
                    Call("lookup_table_partition_count"),
                    Assistant(("Partition count: {result}.",)),
                ),
            ),
            cases=partition_cases,
        ),
        Task(
            id="row_counts",
            traces=(
                (
                    User(
                        (
                            "Compare the recorded row counts for {first_table} and {second_table}, largest count first.",
                            "Which of {first_table} and {second_table} has more rows according to the sample catalog? Give both counts.",
                        )
                    ),
                    Call("compare_table_row_counts"),
                    Assistant(("Row count comparison: {result}.",)),
                ),
            ),
            cases=row_cases,
        ),
        Task(
            id="index_space",
            traces=(
                (
                    User(
                        (
                            "In the snapshot dated {snapshot_date}, how many GB of {table_name} belong to indexes?",
                            "Use the {snapshot_date} snapshot to estimate the index-only storage footprint for {table_name}.",
                        )
                    ),
                    Call("estimate_table_index_overhead"),
                    Assistant(("Index footprint: {result}.",)),
                ),
            ),
            cases=index_cases,
        ),
    ),
)


SIMULATIONS = {
    "data_largest_table_inspect": (prepare, resolve),
    "summarize_table_size_distribution": (direct_case, resolve_median),
    "lookup_table_partition_count": (direct_case, resolve_partitions),
    "compare_table_row_counts": (direct_case, resolve_rows),
    "estimate_table_index_overhead": (direct_case, resolve_index),
}
