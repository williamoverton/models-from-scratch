"""Fulfill a reading-list request using one suitable edition or hand off the shortage."""

from functools import partial
from hashlib import sha256

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _reading(item):
    required, approval = sha256(item.encode()).digest()[:2]
    family = f"CAT-{item}"
    edition = 3 + required % 4
    return {
        "family": family,
        "required": f"{family}-{edition}",
        "previous": f"{family}-{edition - 1}",
        "policy": "previous edition approved"
        if approval % 3
        else "required edition only",
    }


def _stock(family):
    # The shelf and reserve registers are independent of the reading-list policy.
    exact, previous, desk_only = sha256(f"stock:{family}".encode()).digest()[:3]
    return {
        "required_eligible": exact % 7,
        "previous_eligible": previous % 9,
        "desk_only": 1 + desk_only % 5,
    }


def _returns(edition):
    day, quantity = sha256(f"loans:{edition}".encode()).digest()[:2]
    pending = quantity % 6
    return {
        "checked_out": pending,
        "next_due": f"2027-01-{4 + day % 24:02d}" if pending else "none",
    }


def _route(item, copies):
    reading = _reading(item)
    stock = _stock(reading["family"])
    if stock["required_eligible"] >= int(copies):
        return 0
    if reading["policy"] == "previous edition approved" and stock[
        "previous_eligible"
    ] >= int(copies):
        return 1
    return 2


def _reserve(edition, copies):
    family, _ = edition.rsplit("-", 1)
    item = family.removeprefix("CAT-")
    reading = _reading(item)
    route = _route(item, copies)
    if route == 2 or edition != reading[("required", "previous")[route]]:
        return {"status": "not reserved"}
    return {"hold": f"H-{edition}", "edition": edition, "copies": copies}


def _shortage(item, copies):
    if _route(item, copies) != 2:
        return {"status": "eligible copies available"}
    return {
        "ticket": f"RQ-{item}",
        "copies_requested": copies,
        "desk": "course reserves",
    }


def _cases(rng, count, *, branch=None):
    for _ in range(count):
        while True:
            item = (
                f"{rng.choice(('ARC', 'ENV', 'PHL', 'SOC'))}{rng.randrange(100, 999)}"
            )
            copies = str(rng.randrange(2, 9))
            reading = _reading(item)
            if branch is None or _route(item, copies) == branch:
                yield {
                    "item": item,
                    "copies": copies,
                    "family": reading["family"],
                    "edition": rng.choice((reading["required"], reading["previous"])),
                }
                break


ITEM = Parameter(("item", "reading_ref"))
COPIES = Parameter(("copies", "quantity"))
EDITION = Parameter(("edition", "edition_ref"))
FULFILL = User(
    (
        "Reserve {copies} copies for reading {item}, all one edition. Prefer the required edition. Use the previous edition only if the list allows it and enough copies qualify. Otherwise send the request to course reserves as a shortage.",
        "Can you fill the {copies}-copy request for {item}? Use a full set of eligible required copies first, then a full set of an approved previous edition. If neither works, hand off the shortage; don't mix editions.",
        "For {item}, place a hold for {copies} suitable copies of one edition. Required comes first, then the previous edition if approved. If neither eligible set is large enough, file a shortage for the full request.",
    )
)
READING = Call("reading", item="{item}", save_as="list_entry")
STOCK = Call("stock", family="{list_entry.family}", save_as="inventory")

SCHEMA = Schema(
    id="education_library_reading_list_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "reading",
            ("read_course_reading", "lookup_edition_rule"),
            (
                "Read the required edition, preceding edition, and whether substitution is approved.",
                "Look up the list entry's catalog family and edition policy.",
            ),
            (ITEM,),
        ),
        Tool(
            "stock",
            ("count_reserve_eligible", "read_suitable_copy_counts"),
            (
                "Count eligible on-hand copies by edition for the catalog family; count desk-only copies separately.",
                "Read current reserve inventory for the required and previous editions, excluding desk-only stock from eligible counts.",
            ),
            (Parameter(("family", "catalog_family")),),
        ),
        Tool(
            "returns",
            ("read_loan_due_dates", "forecast_edition_returns"),
            (
                "Find how many copies of one edition are checked out and the earliest scheduled due date.",
                "Look up scheduled returns for an edition, not current reserve stock.",
            ),
            (EDITION,),
        ),
        Tool(
            "reserve",
            ("hold_reading_copies", "allocate_course_copies"),
            (
                "Reserve a quantity of eligible copies from one edition for the reading list.",
                "Place a course hold on the given edition and quantity without mixing editions.",
            ),
            (EDITION, COPIES),
        ),
        Tool(
            "shortage",
            ("refer_copy_shortage", "send_unfilled_reading_request"),
            (
                "Hand off the unfilled reading request and its full requested quantity to course reserves.",
                "Open a shortage ticket without putting a hold on any copies.",
            ),
            (ITEM, COPIES),
        ),
    ),
    tasks=(
        Task(
            "fulfill_a",
            (
                (
                    FULFILL,
                    READING,
                    STOCK,
                    Call("reserve", edition="{list_entry.required}", copies="{copies}"),
                    Assistant(
                        (
                            "I reserved {result.copies} eligible copies of the required edition {result.edition} ({result.hold}).",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=0),
        ),
        Task(
            "fulfill_b",
            (
                (
                    FULFILL,
                    READING,
                    STOCK,
                    Call("reserve", edition="{list_entry.previous}", copies="{copies}"),
                    Assistant(
                        (
                            "Only {inventory.required_eligible} required copies qualified. The list approves the previous edition; I reserved {result.copies} copies of {result.edition} ({result.hold}).",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=1),
        ),
        Task(
            "fulfill_c",
            (
                (
                    FULFILL,
                    READING,
                    STOCK,
                    Call("shortage", item="{item}", copies="{copies}"),
                    Assistant(
                        (
                            "I placed no hold. Eligible copies: {inventory.required_eligible} required, {inventory.previous_eligible} previous. Policy: {list_entry.policy}. I sent the {result.copies_requested}-copy request to {result.desk} ({result.ticket}).",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
        Task(
            "quantity_needed",
            (
                (
                    User(
                        (
                            "I need course reserves for {item} but don't know how many students are coming. Which edition should I request? Don't place a hold yet.",
                            "Which edition can we use for {item}? Class size is unconfirmed, so don't reserve copies or open a shortage.",
                            "Check the edition rule for {item} while we wait for enrollment. I'll give you the number before we make any booking.",
                        )
                    ),
                    READING,
                    Assistant(
                        (
                            "The required edition is {list_entry.required}; policy: {list_entry.policy}. Send the copy count when you have it. No hold placed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory_only",
            (
                (
                    User(
                        (
                            "Count currently eligible reserve copies for both editions in {family}. Include the desk-only count; no holds.",
                            "How many required and previous copies qualify right now for {family}, and how many are desk-only? Just report.",
                            "Read the current reserve inventory for catalog family {family}, separating eligible copies from desk-only stock.",
                        )
                    ),
                    Call("stock", family="{family}"),
                    Assistant(
                        (
                            "Eligible: {result.required_eligible} required and {result.previous_eligible} previous. Desk-only: {result.desk_only}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "return_timing",
            (
                (
                    User(
                        (
                            "When is the next checked-out copy of {edition} due back, and how many are out? No holds yet.",
                            "Read loan due dates for {edition}. I only need the earliest scheduled due date and the number on loan.",
                            "For {edition}, report how many are checked out and when the first copy is due back. Don't count shelf copies.",
                        )
                    ),
                    Call("returns", edition="{edition}"),
                    Assistant(
                        (
                            "Checked out: {result.checked_out}. Next scheduled due date: {result.next_due}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "reading": (direct_case, _reading),
    "stock": (direct_case, _stock),
    "returns": (direct_case, _returns),
    "reserve": (direct_case, _reserve),
    "shortage": (direct_case, _shortage),
}
