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


TABLES = {
    "customers": "customer_id INT, name TEXT",
    "orders": "order_id INT, customer_id INT, total DECIMAL",
    "products": "product_id INT, price DECIMAL",
    "events": "event_id INT, event_time TIMESTAMP",
}


def cases(rng, count):
    for _ in range(count):
        yield {"table": rng.choice(tuple(TABLES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"table": case["table"]})


def resolve(table):
    return f"{table}: {TABLES[table]}"


TABLE_USAGE = {
    "customers": "Name lookup for a known customer ID",
    "orders": "Sales totals and links from orders to customers",
    "products": "Current unit price by product ID",
    "events": "Chronological reporting on application events",
}
TYPE_RULES = {
    "INT": "Whole numbers with no fractional part",
    "TEXT": "Unicode character strings",
    "DECIMAL": "Exact base-10 values suitable for monetary amounts",
    "TIMESTAMP": "Date and time values",
}


def column_cases(rng, count):
    columns = sorted(
        {item.split()[0] for layout in TABLES.values() for item in layout.split(", ")}
        | {"discount_code"}
    )
    for _ in range(count):
        yield {"column_name": rng.choice(columns)}


def resolve_column(column_name):
    matches = (
        table
        for table, layout in TABLES.items()
        if any(item.split()[0] == column_name for item in layout.split(", "))
    )
    return ", ".join(matches) or "none"


def table_name_cases(rng, count):
    for _ in range(count):
        yield {"table_name": rng.choice(tuple(TABLES))}


def resolve_column_count(table_name):
    return str(len(TABLES[table_name].split(", ")))


def resolve_usage(table_name):
    return TABLE_USAGE[table_name]


def type_cases(rng, count):
    for _ in range(count):
        yield {"data_type": rng.choice(tuple(TYPE_RULES))}


def resolve_type_rule(data_type):
    return TYPE_RULES[data_type]


SCHEMA = Schema(
    id="data_table_description_lookup",
    tools=(
        Tool(
            id="data_table_description_lookup",
            names=(
                "describe_sample_table",
                "get_sample_table_columns",
                "describe_catalog_table",
                "list_sample_table_columns",
                "lookup_table_description",
                "get_table_schema",
                "describe_table_columns",
                "fetch_sample_schema",
                "show_catalog_columns",
                "lookup_sample_table_schema",
            ),
            descriptions=(
                "Look up columns and types in the sample table catalog.",
                "Describe a named table from the sample catalog.",
                "Describe columns and types for a named sample table.",
                "List the named sample table’s columns and types.",
                "Look up a table description in the sample catalog.",
                "Retrieve column names and types for a sample table.",
                "Describe the supplied table’s catalog columns.",
                "Fetch the schema of a named sample table.",
                "Show columns and types from the sample catalog.",
                "Find the named table schema in the sample catalog.",
            ),
            parameters=(Parameter(names=("table", "table_name")),),
        ),
        Tool(
            id="lookup_table_column_count",
            names=("lookup_table_column_count",),
            descriptions=(
                "Return the number of cataloged columns without names or types.",
            ),
            parameters=(Parameter(("table_name",)),),
        ),
        Tool(
            id="read_table_usage_notes",
            names=("read_table_usage_notes",),
            descriptions=(
                "Look up the sample catalog's intended-use notes for a table.",
            ),
            parameters=(Parameter(("table_name",)),),
        ),
        Tool(
            id="find_tables_with_column",
            names=("find_tables_with_column",),
            descriptions=("List table names that have a specified column.",),
            parameters=(Parameter(("column_name",)),),
        ),
        Tool(
            id="lookup_catalog_type_rules",
            names=("lookup_catalog_type_rules",),
            descriptions=(
                "Describe the stored value format for a type already named.",
            ),
            parameters=(Parameter(("data_type",)),),
        ),
    ),
    tasks=(
        Task(
            id="describe",
            traces=(
                (
                    User(
                        (
                            "Describe the columns and types of {table} in the sample table catalog.",
                            "What columns and types does the sample catalog list for {table}?",
                            "Look up the column names and types for {table} in the sample catalog.",
                            "Show the sample catalog schema for table {table}, including column types.",
                            "Which columns and types are recorded for {table} in the sample table catalog?",
                            "Give me the columns and their types for {table} from the sample catalog.",
                            "Describe {table} using its columns and types in the sample catalog.",
                            "Retrieve the sample table catalog description of {table}: column names and types.",
                            "For sample table {table}, list its cataloged columns and data types.",
                            "What is the column-and-type schema of {table} in the sample catalog?",
                            "Consult the sample catalog and describe the columns and types of {table}.",
                            "Please provide the column names and types listed for {table} in the sample table catalog.",
                        )
                    ),
                    Call("data_table_description_lookup"),
                    Assistant(("{result}.", "Description: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_column",
            traces=(
                (
                    User(
                        (
                            "Which tables in the sample catalog contain the exact column {column_name}?",
                            "Search the catalog for {column_name} and give only the matching table names.",
                        )
                    ),
                    Call("find_tables_with_column"),
                    Assistant(("Matching tables: {result}.",)),
                ),
            ),
            cases=column_cases,
        ),
        Task(
            id="column_count",
            traces=(
                (
                    User(
                        (
                            "How many columns are in the sample definition of {table_name}? Skip their names and types.",
                            "Give the number of columns the catalog lists for {table_name}, not a full schema.",
                        )
                    ),
                    Call("lookup_table_column_count"),
                    Assistant(("Number of columns: {result}.",)),
                ),
            ),
            cases=table_name_cases,
        ),
        Task(
            id="usage",
            traces=(
                (
                    User(
                        (
                            "According to the catalog notes, what is {table_name} intended to be used for?",
                            "What does the sample catalog say about the purpose of {table_name}?",
                        )
                    ),
                    Call("read_table_usage_notes"),
                    Assistant(("Intended use: {result}.",)),
                ),
            ),
            cases=table_name_cases,
        ),
        Task(
            id="type_rule",
            traces=(
                (
                    User(
                        (
                            "What kind of values does the catalog say a {data_type} column holds?",
                            "Give the stored value format for {data_type} in this sample catalog.",
                        )
                    ),
                    Call("lookup_catalog_type_rules"),
                    Assistant(("Stored value format: {result}.",)),
                ),
            ),
            cases=type_cases,
        ),
    ),
)


SIMULATIONS = {
    "data_table_description_lookup": (prepare, resolve),
    "find_tables_with_column": (direct_case, resolve_column),
    "lookup_table_column_count": (direct_case, resolve_column_count),
    "read_table_usage_notes": (direct_case, resolve_usage),
    "lookup_catalog_type_rules": (direct_case, resolve_type_rule),
}
