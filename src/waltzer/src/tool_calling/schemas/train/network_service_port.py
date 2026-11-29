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


PORTS = {"http": "80/tcp", "https": "443/tcp", "ssh": "22/tcp", "dns": "53/udp"}


def cases(rng, count):
    for _ in range(count):
        yield {"service": rng.choice(tuple(PORTS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"service": case["service"]})


def resolve(service):
    return f"{service}: {PORTS[service]}"


DISPLAY_ALIASES = {
    "http": "Hypertext Transfer Protocol",
    "https": "Secure Web",
    "ssh": "Secure Shell",
    "dns": "Domain Name System",
}
SERVICE_CATEGORIES = {
    "http": "web delivery",
    "https": "web delivery",
    "ssh": "remote administration",
    "dns": "name resolution",
}
CATALOG_TRANSPORTS = {
    "sample services": tuple(sorted({entry.split("/")[1] for entry in PORTS.values()})),
    "stream demo": ("tcp",),
    "datagram demo": ("udp",),
    "message demo": ("sctp", "tcp"),
}


def display_alias_cases(rng, count):
    for case in cases(rng, count):
        yield {"service_name": case["service"]}


def resolve_display_alias(service_name):
    return DISPLAY_ALIASES[service_name]


def resolve_service_category(service_name):
    return SERVICE_CATEGORIES[service_name]


def transport_types_cases(rng, count):
    for _ in range(count):
        yield {"catalog_name": rng.choice(tuple(CATALOG_TRANSPORTS))}


def resolve_transport_types(catalog_name):
    return ", ".join(CATALOG_TRANSPORTS[catalog_name])


def socket_label_cases(rng, count):
    for _ in range(count):
        yield {
            "port": str(rng.randint(49152, 65535)),
            "transport": rng.choice(("TCP", "UDP", "SCTP")),
        }


def resolve_socket_label(port, transport):
    return f"{int(port)}/{transport.lower()}"


SCHEMA = Schema(
    id="network_service_port_lookup",
    tools=(
        Tool(
            id="network_service_port_lookup",
            names=(
                "lookup_sample_service_port",
                "get_sample_service_port",
                "find_sample_service_port",
                "retrieve_sample_service_transport",
                "lookup_catalog_service_port",
                "get_catalog_port_and_transport",
                "query_sample_service_port",
                "find_sample_port_and_protocol",
                "retrieve_catalog_service_port",
                "lookup_sample_port_and_transport",
            ),
            descriptions=(
                "Look up a service port in the sample catalog.",
                "Get the sample port and transport for a service.",
                "Retrieve a service's port and transport from the sample catalog.",
                "Find the cataloged port and transport for the named sample service.",
                "Query the sample service catalog for the specified service's port and transport.",
                "Return the sample catalog's port and transport for a service name.",
                "Look up the named service in the sample port and transport catalog.",
                "Get the port and transport associated with a service in the sample catalog.",
                "Retrieve the sample catalog entry for a service's port and transport.",
                "Find the sample service's cataloged port number and transport.",
            ),
            parameters=(Parameter(names=("service", "service_name")),),
        ),
        Tool(
            id="lookup_service_display_alias",
            names=("lookup_service_display_alias",),
            descriptions=("Retrieve the display alias for a service name.",),
            parameters=(Parameter(("service_name",)),),
        ),
        Tool(
            id="list_sample_transport_types",
            names=("list_sample_transport_types",),
            descriptions=(
                "List transport types in the sample catalog without service mappings.",
            ),
            parameters=(Parameter(("catalog_name",)),),
        ),
        Tool(
            id="format_service_socket_label",
            names=("format_service_socket_label",),
            descriptions=("Format a known port and transport as a socket label.",),
            parameters=(Parameter(("port",)), Parameter(("transport",))),
        ),
        Tool(
            id="read_catalog_service_category",
            names=("read_catalog_service_category",),
            descriptions=("Retrieve the catalog category assigned to a service.",),
            parameters=(Parameter(("service_name",)),),
        ),
    ),
    tasks=(
        Task(
            id="port",
            traces=(
                (
                    User(
                        (
                            "Look up the port and transport for {service} in the sample service catalog.",
                            "What port and transport does the sample catalog list for {service}?",
                            "In the sample catalog, find the port number and transport used by {service}.",
                            "Which port and transport are recorded for {service} in the sample service catalog?",
                            "Give me the sample catalog's port and transport entry for {service}.",
                            "For {service}, retrieve its port and transport from the sample catalog.",
                            "What does the sample catalog say the port and transport for {service} are?",
                            "Find the sample service catalog entry identifying {service}'s port and transport.",
                            "According to the sample service catalog, which transport and port correspond to {service}?",
                            "Report the cataloged transport and port for {service} using the sample catalog.",
                            "I need the port together with the transport for {service} from the sample catalog.",
                            "Consult the sample service catalog and return the port and transport associated with {service}.",
                        )
                    ),
                    Call("network_service_port_lookup"),
                    Assistant(("{result}.", "Port: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="display_alias",
            traces=(
                (
                    User(
                        (
                            "What display name does the sample catalog use for {service_name}?",
                            "Give the human-readable name saved for {service_name}, not its port or transport.",
                        )
                    ),
                    Call("lookup_service_display_alias"),
                    Assistant(
                        ("The display name is {result}.", "Catalog label: {result}.")
                    ),
                ),
            ),
            cases=display_alias_cases,
        ),
        Task(
            id="service_category",
            traces=(
                (
                    User(
                        (
                            "Which category is {service_name} filed under in the sample service catalog?",
                            "What kind of service does the catalog classify {service_name} as? Use the recorded category.",
                        )
                    ),
                    Call("read_catalog_service_category"),
                    Assistant(
                        ("Service category: {result}.", "It is filed under {result}.")
                    ),
                ),
            ),
            cases=display_alias_cases,
        ),
        Task(
            id="transport_types",
            traces=(
                (
                    User(
                        (
                            "List the distinct transport protocols used anywhere in the {catalog_name} catalog. Do not list the services.",
                            "What set of transport types occurs in {catalog_name}? I only want the transport names.",
                        )
                    ),
                    Call("list_sample_transport_types"),
                    Assistant(
                        (
                            "Available transport types: {result}.",
                            "The catalog contains {result}.",
                        )
                    ),
                ),
            ),
            cases=transport_types_cases,
        ),
        Task(
            id="socket_label",
            traces=(
                (
                    User(
                        (
                            "For a glossary example, format port {port} and transport {transport} as a lowercase port/transport label.",
                            "I already know the values are {transport} and port {port}. Write the label with the port number first, followed by a slash and the lowercase transport.",
                        )
                    ),
                    Call("format_service_socket_label"),
                    Assistant(
                        ("Socket label: {result}.", "Use {result} in the glossary.")
                    ),
                ),
            ),
            cases=socket_label_cases,
        ),
    ),
)


SIMULATIONS = {
    "network_service_port_lookup": (prepare, resolve),
    "lookup_service_display_alias": (direct_case, resolve_display_alias),
    "read_catalog_service_category": (direct_case, resolve_service_category),
    "list_sample_transport_types": (direct_case, resolve_transport_types),
    "format_service_socket_label": (direct_case, resolve_socket_label),
}
