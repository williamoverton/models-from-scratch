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


VERSIONS = {"billing": "v2", "catalog": "v3", "identity": "v1", "shipping": "v2"}


def cases(rng, count):
    for _ in range(count):
        yield {"service": rng.choice(tuple(VERSIONS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(service):
    return f"{service}: {VERSIONS[service]}"


VERSION_SELECTORS = {
    "billing": "the API-Version request header",
    "catalog": "the first URL path segment",
    "identity": "the version query parameter",
    "shipping": "the version parameter of the Accept media type",
}


def resolve_version_selector(service):
    return VERSION_SELECTORS[service]


DEPRECATED_FIELDS = {
    ("billing", "v1"): "tax_id",
    ("billing", "v2"): "tax_id and invoice_note",
    ("catalog", "v3"): "legacy_category",
    ("identity", "v1"): "none",
    ("shipping", "v1"): "address_line_3 and carrier_code",
    ("shipping", "v2"): "carrier_code",
}


def deprecated_fields_cases(rng, count):
    for _ in range(count):
        service, api_version = rng.choice(tuple(DEPRECATED_FIELDS))
        yield {"service": service, "api_version": api_version}


def resolve_deprecated_fields(service, api_version):
    return DEPRECATED_FIELDS[service, api_version]


SDK_RELEASES = {
    ("billing-client", "Python"): "v2.7.1",
    ("billing-client", "JavaScript"): "v2.5.0",
    ("catalog-client", "Python"): "v3.4.2",
    ("catalog-client", "Go"): "v3.6.0",
    ("shipping-client", "Go"): "v1.8.3",
    ("shipping-client", "JavaScript"): "v2.0.1",
}


def sdk_release_cases(rng, count):
    for _ in range(count):
        sdk_package, language = rng.choice(tuple(SDK_RELEASES))
        yield {"sdk_package": sdk_package, "language": language}


def resolve_sdk_release(sdk_package, language):
    return SDK_RELEASES[sdk_package, language]


SERVICE_BUILDS = {
    "billing": ("af31e22", "2026-05-21"),
    "catalog": ("a6c842f", "2026-05-25"),
    "identity": ("e731114", "2026-05-19"),
    "shipping": ("d85b6f2", "2026-06-02"),
}


def resolve_build_metadata(service):
    commit, built = SERVICE_BUILDS[service]
    return f"commit {commit}, built {built}"


SCHEMA = Schema(
    id="api_version_lookup",
    tools=(
        Tool(
            id="api_version_lookup",
            names=(
                "lookup_api_version",
                "get_service_api_version",
                "find_sample_service_version",
                "read_api_registry_version",
                "retrieve_service_version",
                "query_sample_api_version",
                "resolve_service_api_version",
                "get_registry_service_version",
                "find_api_version_by_service",
                "lookup_sample_service_version",
            ),
            descriptions=(
                "Look up a service version in the sample API registry.",
                "Find the sample API version for a service.",
                "Return the registered sample API version for the named service.",
                "Retrieve a service and its version from the sample registry.",
                "Query the sample version mapping by service name.",
                "Find which API version a sample service uses.",
                "Resolve the supplied service to its sample API version.",
                "Read the version associated with a service in the sample registry.",
                "Look up the named service in the fixed sample version table.",
                "Return the sample registry entry for a service and its API version.",
            ),
            parameters=(Parameter(names=("service", "service_name")),),
        ),
        Tool(
            id="lookup_sdk_release",
            names=("lookup_sdk_release",),
            descriptions=("Return the package release tag for a language SDK.",),
            parameters=(
                Parameter(("sdk_package",)),
                Parameter(("language",)),
            ),
        ),
        Tool(
            id="read_service_build_metadata",
            names=("read_service_build_metadata",),
            descriptions=(
                "Return the sample service deployment's commit hash and build date.",
            ),
            parameters=(Parameter(("service",)),),
        ),
        Tool(
            id="list_deprecated_service_fields",
            names=("list_deprecated_service_fields",),
            descriptions=(
                "List fields marked deprecated for an API version already supplied.",
            ),
            parameters=(
                Parameter(("service",)),
                Parameter(("api_version",)),
            ),
        ),
        Tool(
            id="detect_version_selector",
            names=("detect_version_selector",),
            descriptions=(
                "Describe how a sample service's API version is passed in requests.",
            ),
            parameters=(Parameter(("service",)),),
        ),
    ),
    tasks=(
        Task(
            id="version",
            traces=(
                (
                    User(
                        (
                            "What API version does the sample {service} service use?",
                            "Look up the sample API version for {service}.",
                            "Service: {service}. Look up its sample API version?",
                            "Service: {service}. What API version does this sample service use?",
                            "Service: {service}. Find the sample API version for this service?",
                            "Service: {service}. Identify the service’s sample API version?",
                            "Service: {service}. Give the API version used by the sample service?",
                            "Service: {service}. Retrieve the sample version associated with this service?",
                            "Service: {service}. Which API version belongs to this sample service?",
                            "Service: {service}. Determine the sample API version for the named service?",
                            "Service: {service}. Report the sample service’s API version?",
                            "Service: {service}. Locate the API version for this sample service?",
                        )
                    ),
                    Call("api_version_lookup"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="version_selector",
            traces=(
                (
                    User(
                        (
                            "Where in a request does the sample {service} API expect the version selector? I need its placement, not the current version number.",
                            "Tell me how to specify an API version when sending a request to the fictional {service} service.",
                        )
                    ),
                    Call("detect_version_selector"),
                    Assistant(("Use {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="deprecated_fields",
            traces=(
                (
                    User(
                        (
                            "For version {api_version} of the sample {service} API, which fields are marked deprecated?",
                            "I have selected {service} at {api_version}. List only the fields its fictional schema marks for retirement.",
                        )
                    ),
                    Call("list_deprecated_service_fields"),
                    Assistant(("Deprecated fields: {result}.",)),
                ),
            ),
            cases=deprecated_fields_cases,
        ),
        Task(
            id="sdk_release",
            traces=(
                (
                    User(
                        (
                            "Which release tag is registered for the {language} package {sdk_package} in the sample SDK catalog?",
                            "I need the fictional package release for {sdk_package} targeting {language}, not the service API version.",
                        )
                    ),
                    Call("lookup_sdk_release"),
                    Assistant(("SDK package tag: {result}.",)),
                ),
            ),
            cases=sdk_release_cases,
        ),
        Task(
            id="build_metadata",
            traces=(
                (
                    User(
                        (
                            "Which commit and build date does the sample deployment manifest record for {service}?",
                            "Tell me the build date and revision identifier of the deployed fictional {service} service, not its public API version.",
                        )
                    ),
                    Call("read_service_build_metadata"),
                    Assistant(("Deployment build: {result}.",)),
                ),
            ),
            cases=cases,
        ),
    ),
)


SIMULATIONS = {
    "api_version_lookup": (prepare, resolve),
    "detect_version_selector": (prepare, resolve_version_selector),
    "list_deprecated_service_fields": (prepare, resolve_deprecated_fields),
    "lookup_sdk_release": (prepare, resolve_sdk_release),
    "read_service_build_metadata": (prepare, resolve_build_metadata),
}
