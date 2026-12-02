"""Plan fair craft-material shares without issuing stock or splitting whole kits."""

from fractions import Fraction
from random import Random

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


DIVISIBLE = ("cord", "ribbon", "yarn", "twine", "felt")
WHOLE = ("hoops", "stamps", "frames", "trays", "spools")


def _workshops():
    rng = Random(82824)
    for number in rng.sample(range(10000, 99000), 360):
        materials = {}
        for kind, choices in (("divisible", DIVISIBLE), ("whole", WHOLE)):
            minima = tuple(rng.randint(1, 5) for _ in range(3))
            recorded = sum(minima) + rng.randint(-4, 8)
            observed = max(0, recorded + rng.choice((-3, -1, 0, 0, 1, 3)))
            materials[rng.choice(choices)] = (kind, max(0, recorded), minima, observed)
        yield f"W{number}", materials


WORKSHOPS = dict(_workshops())


def _stock(workshop, material):
    kind, count, _, _ = WORKSHOPS[workshop][material]
    return {"kind": kind, "count": count}


def _minimums(workshop, material):
    return {"minimums": "/".join(map(str, WORKSHOPS[workshop][material][2]))}


def _gap(count, minimums):
    required = sum(map(int, minimums.split("/")))
    return {"required": required, "shortfall": max(0, required - int(count))}


def _split(kind, count, minimums):
    needs = tuple(map(int, minimums.split("/")))
    surplus = int(count) - sum(needs)
    if surplus < 0:
        return {"plan": f"No split meets all minima; short by {-surplus} units"}
    if kind == "divisible":
        share, reserve = Fraction(surplus, len(needs)), 0
    else:
        share, reserve = divmod(surplus, len(needs))
    allotments = ", ".join(
        f"Team {team}: {need + share} units"
        for team, need in zip("ABC", needs, strict=True)
    )
    return {"plan": f"{allotments}; {reserve} units unassigned"}


def _reconcile(book, counted):
    delta = int(counted) - int(book)
    finding = (
        f"physical stock is {abs(delta)} {'over' if delta > 0 else 'under'} the ledger"
        if delta
        else "physical count agrees with the ledger"
    )
    return {"finding": finding}


def _cases(rng, count):
    for workshop in rng.sample(tuple(WORKSHOPS), count):
        material = rng.choice(tuple(WORKSHOPS[workshop]))
        kind, stock, minima, observed = WORKSHOPS[workshop][material]
        yield {
            "workshop": workshop,
            "material": material,
            "kind": kind,
            "stock": stock,
            "minimums": "/".join(map(str, minima)),
            "observed": observed,
        }


WORKSHOP = Parameter(("workshop", "session_ref"))
MATERIAL = Parameter(("material", "supply_name"))
KIND = Parameter(("kind", "divisibility"))
COUNT = Parameter(("count", "available_units"))
MINIMUMS = Parameter(("minimums", "minimums_abc"))
STOCK = Call("stock", save_as="stockroom", workshop="{workshop}", material="{material}")
NEEDS = Call("minimums", workshop="{workshop}", material="{material}")
SPLIT = "Meet minima first, split any excess equally; leave any leftover whole units unassigned."

SCHEMA = Schema(
    id="club_workshop_material_sharing",
    offer_all_tools=True,
    tools=(
        Tool(
            "stock",
            ("read_material_stock", "workshop_supply_ledger"),
            (
                "Read stock units and whether the supply is divisible or whole.",
                "Get recorded quantity and sharing type for one material.",
            ),
            (WORKSHOP, MATERIAL),
        ),
        Tool(
            "minimums",
            ("read_team_minimums", "workshop_supply_needs"),
            (
                "Read minimum units by team in A/B/C order.",
                "Look up material minima for teams A, B and C.",
            ),
            (WORKSHOP, MATERIAL),
        ),
        Tool(
            "gap",
            ("check_minimum_shortfall", "test_stock_for_minima"),
            (
                "Report total minimum and deficit, without splitting stock.",
                "Compare available units to the sum of A/B/C minima.",
            ),
            (COUNT, MINIMUMS),
        ),
        Tool(
            "split",
            ("plan_material_shares", "divide_workshop_supply"),
            (
                "Meet A/B/C minima, split excess evenly and reserve indivisible remainder; proposal only.",
                "For divisible or whole stock, top up minima equally; don't cut whole units or issue stock.",
            ),
            (KIND, COUNT, MINIMUMS),
        ),
        Tool(
            "reconcile",
            ("compare_workshop_counts", "check_physical_stock"),
            (
                "Compare ledger stock to a separate physical count.",
                "Report any difference between ledger and hand-counted units.",
            ),
            (
                Parameter(("book", "ledger_units")),
                Parameter(("counted", "physical_units")),
            ),
        ),
    ),
    tasks=(
        Task(
            "catalog_quantity",
            (
                (
                    User(
                        (
                            "How many units of {material} does {workshop} list, and are they divisible? Don't allocate anything.",
                            "Check {workshop}'s stock ledger for {material}. I need the quantity and whether units can be split.",
                            "Before we talk shares, read the listed count and sharing type for {material} at {workshop}.",
                        )
                    ),
                    STOCK,
                    Assistant(
                        ("Ledger: {stockroom.count} units; type: {stockroom.kind}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "minimums_only",
            (
                (
                    User(
                        (
                            "For {material} at {workshop}, read the individual minimums for teams A, B and C. No stock check.",
                            "What were the three team minima for {material} in {workshop}, in A/B/C order?",
                            "Read {workshop}'s required minimum units of {material} by team, not the available quantity.",
                        )
                    ),
                    NEEDS,
                    Assistant(("Minimum units for A/B/C: {result.minimums}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "shortfall_only",
            (
                (
                    User(
                        (
                            "Available {material}: {stock} units. Minimum units for teams A/B/C: {minimums}. Tell me any shortage, without making shares.",
                            "Do {stock} units of {material} cover team minima {minimums} (A/B/C)? Give total needed and shortfall only.",
                            "With A/B/C requiring {minimums} and {stock} units on hand, what's the total minimum and how many units of {material} are we short?",
                        )
                    ),
                    Call("gap", count="{stock}", minimums="{minimums}"),
                    Assistant(
                        (
                            "Total minimum: {result.required} units. Shortfall: {result.shortfall}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "supplied_share_plan",
            (
                (
                    User(
                        (
                            "Propose shares for {stock} units of {material}, type {kind}; minima A/B/C {minimums}. "
                            + SPLIT,
                            "A/B/C need at least {minimums} units. We have {stock} units of {material} ({kind}). "
                            + SPLIT
                            + " Plan only.",
                            "Can you draft a sharing plan for {material}? Type: {kind}; stock: {stock}; minima A/B/C: {minimums}. "
                            + SPLIT,
                        )
                    ),
                    Call(
                        "split", kind="{kind}", count="{stock}", minimums="{minimums}"
                    ),
                    Assistant(("Proposal: {result.plan}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ledger_share_plan",
            (
                (
                    User(
                        (
                            "Look up {material} stock and team needs for {workshop}; draft shares. "
                            + SPLIT
                            + " Don't issue anything.",
                            "From {workshop}'s ledger and team minima, propose a {material} allocation. "
                            + SPLIT,
                            "For {workshop}, use the recorded amount, sharing type and minimums to plan {material} shares. "
                            + SPLIT,
                        )
                    ),
                    STOCK,
                    NEEDS,
                    Call(
                        "split",
                        save_as="proposal",
                        kind="{stockroom.kind}",
                        count="{stockroom.count}",
                        minimums="{result.minimums}",
                    ),
                    Assistant(("Proposal: {proposal.plan}. Nothing issued.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "shelf_audit",
            (
                (
                    User(
                        (
                            "I counted {observed} units of {material} at {workshop}. Compare to the ledger, no changes.",
                            "Check {workshop}'s ledger for {material} against my hand count of {observed} units. Any discrepancy?",
                            "Shelf count for {material} at {workshop} is {observed} units. Verify against the book without correcting it.",
                        )
                    ),
                    STOCK,
                    Call("reconcile", book="{stockroom.count}", counted="{observed}"),
                    Assistant(
                        (
                            "Ledger: {stockroom.count}. Physical count: {observed}. Finding: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "await_team_minima",
            (
                (
                    User(
                        (
                            "Read the stock of {material} at {workshop}. We haven't approved the teams' minimums yet; don't assign shares.",
                            "How much {material} is listed at {workshop}? We're still waiting to sign off on the team minima, so no allocation.",
                            "The team minima are still provisional. Pull up only the {workshop} stock record for {material} so we can plan later.",
                        )
                    ),
                    STOCK,
                    Assistant(
                        (
                            "Ledger: {stockroom.count} units ({stockroom.kind}). Confirm team minima before planning shares.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "stock": (direct_case, _stock),
    "minimums": (direct_case, _minimums),
    "gap": (direct_case, _gap),
    "split": (direct_case, _split),
    "reconcile": (direct_case, _reconcile),
}
