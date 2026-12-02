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


SUPPLIES = ("tape rolls", "packing pads", "marker packs", "glove boxes")


def _index(hub, supply):
    return int(hub[2:]) + SUPPLIES.index(supply)


def _stock(hub, supply):
    index = _index(hub, supply)
    oak_reserve = 6 + index % 11
    pine_reserve = 9 + index % 8
    return {
        "Oak": {"on_hand": oak_reserve + 3 + index % 7, "reserve": oak_reserve},
        "Pine": {
            "on_hand": pine_reserve + 4 + (index // 5) % 5,
            "reserve": pine_reserve,
        },
    }


def _route(hub, supply):
    index = _index(hub, supply)
    return {"Oak": 3 + index % 4, "Pine": 4 + index % 5}


def _capacity(hub, supply):
    stock = _stock(hub, supply)
    limits = _route(hub, supply)
    return {
        crew: min(limits[crew], entry["on_hand"] - entry["reserve"])
        for crew, entry in stock.items()
    }


def _draft(hub, supply, units):
    needed = int(units)
    capacity = _capacity(hub, supply)
    amounts = []
    for crew in ("Oak", "Pine"):
        amount = min(needed, capacity[crew])
        amounts.append(amount)
        needed -= amount
    return {"allocation": f"{amounts[0]}/{amounts[1]}", "unfilled": needed}


def _verify(hub, supply, units, allocation):
    stock = _stock(hub, supply)
    limits = _route(hub, supply)
    amounts = tuple(int(amount) for amount in allocation.split("/"))
    for crew, outgoing in zip(("Oak", "Pine"), amounts, strict=True):
        if outgoing < 0 or stock[crew]["on_hand"] - outgoing < stock[crew]["reserve"]:
            return {
                "finding": f"{crew} would breach its reserve of {stock[crew]['reserve']}."
            }
        if outgoing > limits[crew]:
            return {
                "finding": f"{crew} would send {outgoing}, above its current cap of {limits[crew]}."
            }
    if sum(amounts) != int(units):
        return {
            "finding": f"The draft supplies {sum(amounts)} of {units}; full staging requires all {units}."
        }
    return {
        "finding": "Fills the request within reserves and caps.",
        "approval": f"{hub}|{supply}|{units}|{allocation}",
    }


def _stage(approval):
    hub, supply, units, allocation = approval.split("|")
    if _verify(hub, supply, units, allocation).get("approval") != approval:
        return "Not staged: the allocation did not pass verification."
    return f"Staged a pick list for {units} {supply} to Ridge at {hub}. No stock moved."


def _sample(rng, count, offsets):
    for _ in range(count):
        hub = f"H-{rng.randrange(100, 900)}"
        supply = rng.choice(SUPPLIES)
        units = sum(_capacity(hub, supply).values()) + rng.choice(offsets)
        oak = rng.randrange(units + 1)
        yield {
            "hub": hub,
            "supply": supply,
            "units": str(units),
            "oak": str(oak),
            "pine": str(units - oak),
        }


def _cases(rng, count):
    return _sample(rng, count, (-2, 0, 2, 5))


def _review_cases(rng, count):
    return _sample(rng, count, (-2, -1, 0))


def _stage_cases(rng, count):
    return _sample(rng, count, (-1, 0))


def _hold_cases(rng, count):
    return _sample(rng, count, (1, 2, 4))


HUB = Parameter(("hub", "base_ref"))
SUPPLY = Parameter(("supply", "stock_item"))
UNITS = Parameter(("units", "requested_qty"))
ALLOCATION = Parameter(("allocation", "oak_then_pine"))
DRAFT = Call(
    "draft", save_as="proposal", hub="{hub}", supply="{supply}", units="{units}"
)
VERIFY = Call(
    "verify",
    save_as="check",
    hub="{hub}",
    supply="{supply}",
    units="{units}",
    allocation="{proposal.allocation}",
)
STAGE_IF_FIT = User(
    (
        "Plan {units} {supply} for Ridge at {hub}. Stage a pick list only if current caps and reserves allow the full amount.",
        "At {hub}, Ridge needs {units} {supply}. Draft and verify a transfer; stage it only if it fills the request within both limits.",
        "Prepare a pick list for {units} {supply} to Ridge at {hub}, but only after verifying the draft covers all units and respects reserves and route caps.",
    )
)

SCHEMA = Schema(
    id="field_supply_redistribution_plan",
    offer_all_tools=True,
    tools=(
        Tool(
            "stock",
            ("read_crew_reserves", "get_available_stock"),
            (
                "Read Oak and Pine on-hand stock and protected reserves.",
                "Show donor inventories and minimum retained units.",
            ),
            (HUB, SUPPLY),
        ),
        Tool(
            "route",
            ("read_transfer_caps", "lookup_dispatch_limits"),
            (
                "Read current Oak and Pine route caps to Ridge.",
                "Check how many units each donor may send to Ridge today.",
            ),
            (HUB, SUPPLY),
        ),
        Tool(
            "draft",
            ("draft_ridge_allocation", "plan_crew_redistribution"),
            (
                "Propose an Oak/Pine allocation to Ridge within reserve and route limits.",
                "Draft how many units each donor sends; show any shortage.",
            ),
            (HUB, SUPPLY, UNITS),
        ),
        Tool(
            "verify",
            ("verify_ridge_transfer", "check_allocation_limits"),
            (
                "Check Oak/Pine units against current stock, route caps and exact demand.",
                "Validate an Oak/Pine allocation against dispatch and reserve records.",
            ),
            (HUB, SUPPLY, UNITS, ALLOCATION),
        ),
        Tool(
            "stage",
            ("stage_verified_pick_list", "prepare_ridge_pick_list"),
            (
                "Stage a verified pick list using approval; do not ship.",
                "Queue a pick list from a verified allocation without moving stock.",
            ),
            (Parameter(("approval", "verified_plan_ref")),),
        ),
    ),
    tasks=(
        Task(
            "inventory_review",
            (
                (
                    User(
                        (
                            "For {supply} at {hub}, what do Oak and Pine have on hand and what must each keep?",
                            "Before planning anything at {hub}, show stock and reserves for {supply}.",
                            "Pull the stock counts and protected minimums for the two donors at {hub}, item {supply}.",
                        )
                    ),
                    Call("stock", hub="{hub}", supply="{supply}"),
                    Assistant(
                        (
                            "Oak: {result.Oak.on_hand} on hand, keep {result.Oak.reserve}. Pine: {result.Pine.on_hand} on hand, keep {result.Pine.reserve}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dispatch_review",
            (
                (
                    User(
                        (
                            "Before we move any {supply} to Ridge, what are the route caps at {hub}?",
                            "How many {supply} can Oak and Pine each send to Ridge at {hub}, according to dispatch?",
                            "Check current transfer limits for {supply} into Ridge at {hub}; not stock counts.",
                        )
                    ),
                    Call("route", hub="{hub}", supply="{supply}"),
                    Assistant(
                        (
                            "The caps to Ridge are {result.Oak} from Oak and {result.Pine} from Pine.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "allocation_preview",
            (
                (
                    User(
                        (
                            "Draft a split for {units} {supply} to Ridge at {hub}; don't stage it.",
                            "What could Oak and Pine contribute to Ridge's need for {units} {supply} at {hub}? Just draft it.",
                            "Give me a proposed allocation for {units} {supply} to Ridge at {hub}, including any shortfall.",
                        )
                    ),
                    DRAFT,
                    Assistant(
                        (
                            "Proposed Oak/Pine quantities: {proposal.allocation}. Unfilled: {proposal.unfilled}. This is a draft; nothing was staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_existing",
            (
                (
                    User(
                        (
                            "Audit my plan for {units} {supply} to Ridge at {hub}: Oak {oak}, Pine {pine}. Don't stage it.",
                            "Can Ridge receive {units} {supply} at {hub} with {oak} from Oak and {pine} from Pine without breaching either limit?",
                            "Check the reserves and current caps for this allocation of {units} {supply} at {hub}: Oak {oak}, Pine {pine}.",
                        )
                    ),
                    Call(
                        "verify",
                        hub="{hub}",
                        supply="{supply}",
                        units="{units}",
                        allocation="{oak}/{pine}",
                    ),
                    Assistant(("{result.finding} Nothing was staged.",)),
                ),
            ),
            _review_cases,
        ),
        Task(
            "conditional_a",
            (
                (
                    STAGE_IF_FIT,
                    DRAFT,
                    VERIFY,
                    Call("stage", approval="{check.approval}"),
                    Assistant(
                        ("{result} Oak/Pine quantities: {proposal.allocation}.",)
                    ),
                ),
            ),
            _stage_cases,
        ),
        Task(
            "conditional_b",
            (
                (
                    STAGE_IF_FIT,
                    DRAFT,
                    VERIFY,
                    Assistant(
                        (
                            "I didn't stage a pick list. {check.finding} The feasible partial split is {proposal.allocation} from Oak/Pine.",
                        )
                    ),
                ),
            ),
            _hold_cases,
        ),
        Task(
            "clarify_quantity",
            (
                (
                    User(
                        (
                            "Ridge is running low on {supply} at {hub}. I'm not sure how many they need; can you see what the other crews have?",
                            "Start with the donor stocks for {supply} at {hub}. Ridge hasn't given me a quantity yet.",
                            "We may need to redistribute {supply} to Ridge at {hub}. Check the donors' stock and minimums before I confirm a quantity.",
                        )
                    ),
                    Call("stock", hub="{hub}", supply="{supply}"),
                    Assistant(
                        (
                            "Oak has {result.Oak.on_hand} and must keep {result.Oak.reserve}; Pine has {result.Pine.on_hand} and must keep {result.Pine.reserve}. How many does Ridge need? I haven't staged anything.",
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
    "route": (direct_case, _route),
    "draft": (direct_case, _draft),
    "verify": (direct_case, _verify),
    "stage": (direct_case, _stage),
}
