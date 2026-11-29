from ipaddress import IPv4Address, IPv4Network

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
        a, b, c = rng.randint(1, 223), rng.randint(0, 255), rng.randint(0, 254)
        ids = rng.sample(range(100, 999), 3)
        octets = [c, c + 1, (c + 2) % 256]
        rng.shuffle(octets)
        entries = list(zip(ids, octets))
        rng.shuffle(entries)
        yield {
            "subnet": f"{a}.{b}.{c}.0/24",
            "addresses": "; ".join(
                f"A-{i}={a}.{b}.{octet}.{rng.randint(1, 254)}" for i, octet in entries
            ),
        }


def prepare(*, task_id, case):
    prefix = case["subnet"].split(".")[:3]
    entries = [entry.strip().split("=") for entry in case["addresses"].split(";")]
    address = next(
        identifier for identifier, ip in entries if ip.split(".")[:3] == prefix
    )
    return Decision(fields=case, arguments={"address": address})


def resolve(address):
    return f"Selected address {address}"


EXAMPLE_BLOCKS = ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
INVENTORY_LABELS = {
    "A-101": "Demo media player",
    "A-102": "Classroom simulator",
    "A-103": "Diagram printer",
    "A-104": "Sample time source",
}


def broadcast_cases(rng, count):
    for _ in range(count):
        parent = IPv4Network(rng.choice(EXAMPLE_BLOCKS))
        prefix = rng.randint(24, 30)
        base = int(parent.network_address) + rng.randrange(1 << (prefix - 24)) * (
            1 << (32 - prefix)
        )
        yield {"subnet": str(IPv4Network((base, prefix)))}


def resolve_broadcast(subnet):
    return str(IPv4Network(subnet).broadcast_address)


def validate_text_cases(rng, count):
    for _ in range(count):
        parent = IPv4Network(rng.choice(EXAMPLE_BLOCKS))
        base = str(parent.network_address).rsplit(".", 1)[0]
        octet = rng.randint(0, 255)
        address = rng.choice(
            (f"{base}.{octet}", f"{base}.{octet + 256}", f"{base}", f"{base}.{octet}.0")
        )
        yield {"address": address}


def resolve_validate_text(address):
    try:
        IPv4Address(address)
    except ValueError:
        return "invalid"
    return "valid"


def assignable_cases(rng, count):
    for _ in range(count):
        yield {"prefix_length": str(rng.randint(16, 30))}


def resolve_assignable(prefix_length):
    return str((1 << (32 - int(prefix_length))) - 2)


def inventory_label_cases(rng, count):
    for _ in range(count):
        yield {"address_id": rng.choice(tuple(INVENTORY_LABELS))}


def resolve_inventory_label(address_id):
    return INVENTORY_LABELS[address_id]


SCHEMA = Schema(
    id="network_address_in_subnet",
    tools=(
        Tool(
            id="network_address_in_subnet",
            names=(
                "select_subnet_address",
                "report_subnet_address",
                "record_selected_address_id",
                "report_selected_address_id",
                "record_subnet_address_selection",
                "report_address_identifier",
                "record_address_identifier",
                "report_chosen_subnet_address",
                "record_chosen_address_id",
                "return_selected_address_id",
            ),
            descriptions=(
                "Report the selected address ID.",
                "Record the selected address identifier.",
                "Return the identifier of the selected address.",
                "Report the chosen address by its ID.",
                "Record the selected address ID without changing network configuration.",
                "Return the supplied address identifier as the selection.",
                "Report an address selection using its identifier.",
                "Record the ID of the address selected for the subnet.",
                "Return the selected address ID, not the IPv4 address.",
                "Report the supplied identifier as the selected address.",
            ),
            parameters=(Parameter(names=("address", "address_id")),),
        ),
        Tool(
            id="validate_ipv4_address_text",
            names=("validate_ipv4_address_text",),
            descriptions=("Check whether a string is a well-formed IPv4 address.",),
            parameters=(Parameter(("address",)),),
        ),
        Tool(
            id="count_assignable_addresses",
            names=("count_assignable_addresses",),
            descriptions=("Return the number of usable host addresses in a prefix.",),
            parameters=(Parameter(("prefix_length",)),),
        ),
        Tool(
            id="get_subnet_broadcast_address",
            names=("get_subnet_broadcast_address",),
            descriptions=("Return the broadcast address for the specified subnet.",),
            parameters=(Parameter(("subnet",)),),
        ),
        Tool(
            id="read_address_inventory_label",
            names=("read_address_inventory_label",),
            descriptions=(
                "Get the display label assigned to an address inventory entry.",
            ),
            parameters=(Parameter(("address_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="subnet",
            traces=(
                (
                    User(
                        (
                            "Select the address in {subnet} from {addresses}. Entries are ID=IPv4 address; for /24, membership means matching the first three octets.",
                            "Which ID in {addresses} belongs to {subnet}? For this /24 subnet, match the first three IPv4 octets; entries are ID=address.",
                            "Find the address ID in {addresses} that belongs to {subnet}. Entries are ID=IPv4 address, and /24 membership requires matching the first three octets.",
                            "From {addresses} (ID=IPv4 address), select the ID in {subnet} by matching the first three octets of this /24 subnet.",
                            "Which address identifier matches {subnet}? Check {addresses}, where entries are ID=IPv4 address and /24 membership means the first three octets match.",
                            "For {subnet}, pick the matching ID from {addresses}. Each entry is ID=IPv4 address; compare the first three octets for this /24.",
                            "Identify the ID of the IPv4 address in {subnet} among {addresses}. Entries use ID=IPv4 address, and /24 means matching the first three octets.",
                            "Using the first three octets to determine /24 membership, select the ID in {subnet} from {addresses}, formatted ID=IPv4 address.",
                            "Look at {addresses}, listed as ID=IPv4 address. Which ID belongs to {subnet}, matching its first three octets for /24?",
                            "Choose the address identifier whose IPv4 address is in {subnet} from {addresses}; entries are ID=IPv4 address and /24 requires the first three octets to match.",
                            "Report the ID in {addresses} that matches the first three octets of the /24 subnet {subnet}; entries are ID=IPv4 address.",
                            "Among the ID=IPv4 address entries {addresses}, find the one in {subnet}, using the first three octets to check /24 membership.",
                        )
                    ),
                    Call("network_address_in_subnet"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="broadcast",
            traces=(
                (
                    User(
                        (
                            "For the diagram, which IPv4 broadcast address belongs to the example subnet {subnet}?",
                            "I am labeling {subnet} in a textbook diagram. What should the broadcast address label say?",
                        )
                    ),
                    Call("get_subnet_broadcast_address"),
                    Assistant(
                        (
                            "Broadcast address: {result}.",
                            "Label the broadcast address {result}.",
                        )
                    ),
                ),
            ),
            cases=broadcast_cases,
        ),
        Task(
            id="validate_text",
            traces=(
                (
                    User(
                        (
                            "Is `{address}` a syntactically valid dotted-decimal IPv4 address? Do not test network reachability.",
                            "Validate just the IPv4 text `{address}`; tell me whether the notation is well formed.",
                        )
                    ),
                    Call("validate_ipv4_address_text"),
                    Assistant(
                        ("IPv4 syntax: {result}.", "The address text is {result}.")
                    ),
                ),
            ),
            cases=validate_text_cases,
        ),
        Task(
            id="assignable",
            traces=(
                (
                    User(
                        (
                            "In a textbook IPv4 /{prefix_length} subnet, how many host addresses are usable after reserving the network and broadcast addresses?",
                            "For IPv4 prefix length /{prefix_length}, give the address capacity excluding the all-zero and all-one host addresses.",
                        )
                    ),
                    Call("count_assignable_addresses"),
                    Assistant(
                        (
                            "Usable host addresses: {result}.",
                            "The subnet has {result} assignable addresses.",
                        )
                    ),
                ),
            ),
            cases=assignable_cases,
        ),
        Task(
            id="inventory_label",
            traces=(
                (
                    User(
                        (
                            "What display label was entered for {address_id} in the sample address inventory?",
                            "In the example inventory, what should the diagram call entry {address_id}? I only need its saved label.",
                        )
                    ),
                    Call("read_address_inventory_label"),
                    Assistant(
                        ("Inventory label: {result}.", "The saved label is {result}.")
                    ),
                ),
            ),
            cases=inventory_label_cases,
        ),
    ),
)


SIMULATIONS = {
    "network_address_in_subnet": (prepare, resolve),
    "get_subnet_broadcast_address": (direct_case, resolve_broadcast),
    "validate_ipv4_address_text": (direct_case, resolve_validate_text),
    "count_assignable_addresses": (direct_case, resolve_assignable),
    "read_address_inventory_label": (direct_case, resolve_inventory_label),
}
