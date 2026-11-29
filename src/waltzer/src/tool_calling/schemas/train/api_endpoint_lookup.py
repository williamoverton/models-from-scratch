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


ENDPOINTS = {
    "users": "/v1/users",
    "orders": "/v1/orders",
    "products": "/v1/products",
    "invoices": "/v1/invoices",
}


def cases(rng, count):
    for _ in range(count):
        yield {"resource": rng.choice(tuple(ENDPOINTS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(resource):
    return f"{resource}: {ENDPOINTS[resource]}"


RESOURCE_METHODS = {
    "users": "GET, POST, PATCH",
    "orders": "GET, POST",
    "products": "GET, HEAD",
    "invoices": "GET",
}


def resolve_resource_methods(resource):
    return RESOURCE_METHODS[resource]


RESPONSE_FIELDS = {
    "/v1/users": "user_id, display_name, created_at",
    "/v1/orders": "order_id, status, total_cents",
    "/v1/products": "product_id, title, in_stock",
    "/v1/invoices": "invoice_id, due_on, balance_cents, currency",
}


def response_fields_cases(rng, count):
    for _ in range(count):
        yield {"endpoint_path": rng.choice(tuple(ENDPOINTS.values()))}


def resolve_response_fields(endpoint_path):
    return RESPONSE_FIELDS[endpoint_path]


ENVIRONMENT_HOSTS = {
    "integration": "api.integration.example.test",
    "preview": "api.preview.example.test",
    "demo": "api.demo.example.test",
    "sandbox": "api.sandbox.example.test",
}


def environment_host_cases(rng, count):
    for _ in range(count):
        yield {"environment": rng.choice(tuple(ENVIRONMENT_HOSTS))}


def resolve_environment_host(environment):
    return ENVIRONMENT_HOSTS[environment]


OPERATION_SCOPES = {
    ("users", "read"): "users:read",
    ("users", "update"): "users:update",
    ("orders", "read"): "orders:view",
    ("orders", "create"): "orders:submit",
    ("products", "read"): "catalog:view",
    ("invoices", "read"): "billing:invoices:view",
}


def operation_scope_cases(rng, count):
    for _ in range(count):
        resource, operation = rng.choice(tuple(OPERATION_SCOPES))
        yield {"resource": resource, "operation": operation}


def resolve_operation_scope(resource, operation):
    return OPERATION_SCOPES[resource, operation]


SCHEMA = Schema(
    id="api_endpoint_lookup",
    tools=(
        Tool(
            id="api_endpoint_lookup",
            names=(
                "lookup_api_endpoint",
                "get_resource_endpoint",
                "find_sample_resource_endpoint",
                "read_api_registry_endpoint",
                "retrieve_resource_path",
                "query_sample_api_endpoint",
                "resolve_resource_endpoint",
                "get_registry_resource_path",
                "find_endpoint_by_resource",
                "lookup_sample_resource_path",
            ),
            descriptions=(
                "Look up a resource endpoint in the sample API registry.",
                "Find the endpoint for a sample resource.",
                "Return the registered sample endpoint for the named resource.",
                "Retrieve a resource and its path from the sample registry.",
                "Query the sample endpoint mapping by resource name.",
                "Find the API path associated with a sample resource.",
                "Resolve the supplied resource to its sample endpoint.",
                "Read the endpoint associated with a resource in the sample registry.",
                "Look up the named resource in the fixed sample endpoint table.",
                "Return the sample registry entry for a resource and its endpoint.",
            ),
            parameters=(Parameter(names=("resource", "resource_name")),),
        ),
        Tool(
            id="list_resource_http_methods",
            names=("list_resource_http_methods",),
            descriptions=("List supported HTTP methods for the sample resource.",),
            parameters=(Parameter(("resource",)),),
        ),
        Tool(
            id="describe_endpoint_fields",
            names=("describe_endpoint_fields",),
            descriptions=(
                "List response field names for an endpoint path already known.",
            ),
            parameters=(Parameter(("endpoint_path",)),),
        ),
        Tool(
            id="lookup_api_environment_host",
            names=("lookup_api_environment_host",),
            descriptions=("Return only the host for a named sample environment.",),
            parameters=(Parameter(("environment",)),),
        ),
        Tool(
            id="read_resource_auth_scope",
            names=("read_resource_auth_scope",),
            descriptions=(
                "Look up the example scope required for a resource operation.",
            ),
            parameters=(
                Parameter(("resource",)),
                Parameter(("operation",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="endpoint",
            traces=(
                (
                    User(
                        (
                            "What is the sample API endpoint for {resource}?",
                            "Look up the endpoint for the {resource} resource in the sample API.",
                            "Resource: {resource}. Look up its sample API endpoint?",
                            "Resource: {resource}. What is its endpoint in the sample API?",
                            "Resource: {resource}. Find the sample endpoint for this resource?",
                            "Resource: {resource}. Identify the resource’s sample API endpoint?",
                            "Resource: {resource}. Give the sample API endpoint for the resource?",
                            "Resource: {resource}. Retrieve the endpoint associated with this resource in the sample API?",
                            "Resource: {resource}. Which sample API endpoint belongs to this resource?",
                            "Resource: {resource}. Determine the sample endpoint for the named resource?",
                            "Resource: {resource}. Report the resource endpoint from the sample API?",
                            "Resource: {resource}. Locate the sample API endpoint for this resource?",
                        )
                    ),
                    Call("api_endpoint_lookup"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="resource_methods",
            traces=(
                (
                    User(
                        (
                            "The path is already known. Which HTTP methods are recorded for {resource} in the sample registry?",
                            "For the fictional {resource} resource, list the supported HTTP verbs rather than the URL.",
                        )
                    ),
                    Call("list_resource_http_methods"),
                    Assistant(("Supported methods: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="response_fields",
            traces=(
                (
                    User(
                        (
                            "Which field names appear in the sample response body for {endpoint_path}?",
                            "I already have the route {endpoint_path}. Read the response field list from the fictional endpoint catalog.",
                        )
                    ),
                    Call("describe_endpoint_fields"),
                    Assistant(("Response fields: {result}.",)),
                ),
            ),
            cases=response_fields_cases,
        ),
        Task(
            id="environment_host",
            traces=(
                (
                    User(
                        (
                            "What hostname does the fictional API registry give for {environment}? Return the host alone, not a route.",
                            "I am configuring a mock client for {environment}. Which sample hostname should that environment use?",
                        )
                    ),
                    Call("lookup_api_environment_host"),
                    Assistant(("Sample host: {result}.",)),
                ),
            ),
            cases=environment_host_cases,
        ),
        Task(
            id="operation_scope",
            traces=(
                (
                    User(
                        (
                            "Which example authorization scope does the fictional API document for {operation} on {resource}?",
                            "I am reading the sample permissions reference. What scope name is listed for the {operation} operation on {resource}?",
                        )
                    ),
                    Call("read_resource_auth_scope"),
                    Assistant(("Example scope: {result}.",)),
                ),
            ),
            cases=operation_scope_cases,
        ),
    ),
)


SIMULATIONS = {
    "api_endpoint_lookup": (prepare, resolve),
    "list_resource_http_methods": (prepare, resolve_resource_methods),
    "describe_endpoint_fields": (prepare, resolve_response_fields),
    "lookup_api_environment_host": (prepare, resolve_environment_host),
    "read_resource_auth_scope": (prepare, resolve_operation_scope),
}
