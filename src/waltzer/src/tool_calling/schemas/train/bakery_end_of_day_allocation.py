from functools import partial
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


ITEMS = ("rye", "bagels", "scones", "rolls", "muffins", "brioche")
RECIPIENTS = ("Elm Pantry", "Harbor Kitchen", "West Hall", "Juniper Shelf")


def _closing_records():
    refs, data = Random(6218), Random(541)
    for number in refs.sample(range(10000, 100000), 2048):
        item, recipient = data.choice(ITEMS), data.choice(RECIPIENTS)
        baked = data.randint(10, 23)
        floor_count = baked + data.choice((0, 0, 0, 0, -1, 1))
        ledger_count = baked + data.choice((0, 0, 0, 0, -2, 1, 3))
        promised = data.randint(3, baked)
        limit = data.choice(("unknown", 0, 3, 5, 8, 12))
        yield (
            f"B{number}",
            (item, recipient, ledger_count, floor_count, promised, limit),
        )


CLOSINGS = dict(_closing_records())


def _stock(close):
    item, _, ledger, _, _, _ = CLOSINGS[close]
    return {"item": item, "units": ledger}


def _pickups(close):
    item, _, _, _, promised, _ = CLOSINGS[close]
    return {"item": item, "promised": promised}


def _capacity(close, recipient):
    _, expected, _, _, _, limit = CLOSINGS[close]
    return {"limit": limit if recipient == expected else "unknown"}


def _allocate(ledger_units, floor_units, promised, limit):
    commitments = int(promised)
    physical = int(floor_units)
    reserved = min(commitments, physical)
    shortfall = commitments - reserved
    surplus = physical - reserved
    offer = 0
    if int(ledger_units) != physical:
        reason = "ledger and floor counts disagree"
    elif shortfall:
        reason = "physical stock cannot cover all promised pickups"
    elif surplus == 0:
        reason = "no surplus after promised pickups"
    elif limit == "unknown":
        reason = "recipient capacity is unconfirmed"
    elif int(limit) == 0:
        reason = "recipient confirmed zero capacity"
    else:
        reason = "counts agree and recipient capacity is confirmed"
        offer = min(surplus, int(limit))
    return {
        "promised": commitments,
        "reserve": reserved,
        "shortfall": shortfall,
        "provisional": offer,
        "reason": reason,
    }


def _draft(recipient, item, units):
    return {
        "draft": f"{recipient}: provisionally offering {units} {item}",
        "delivery": "not sent",
    }


def _cases(rng, count, *, ready=None):
    candidates = []
    for close, (item, recipient, ledger, floor, promised, limit) in CLOSINGS.items():
        values = tuple(map(str, (ledger, floor, promised, limit)))
        if ready is not None and bool(_allocate(*values)["provisional"]) != ready:
            continue
        candidates.append((close, item, recipient, values))
    for close, item, recipient, (ledger, floor, promised, limit) in rng.sample(
        candidates, count
    ):
        yield {
            "close": close,
            "item": item,
            "recipient": recipient,
            "ledger": ledger,
            "floor": floor,
            "promised": promised,
            "limit": limit,
        }


CLOSE = Parameter(("close", "closing_sheet"))
RECIPIENT = Parameter(("recipient", "donation_partner"))
STOCK = User(
    (
        "Pull the closing stock count on {close}. I'm looking for the ledger, not the pickup list.",
        "What product and quantity did the closing sheet {close} record on hand? Read only.",
        "Show me the closing ledger count for {close}, before subtracting pickups.",
    )
)
PICKUPS = User(
    (
        "How many units are already promised for pickup on {close}? Don't release or reassign them.",
        "Look up the pickup commitments for {close}. I need the item and protected quantity only.",
        "Read the confirmed pickup list on {close}. How many of which item must stay reserved?",
    )
)
CAPACITY = User(
    (
        "Check what capacity {recipient} actually confirmed for {close}. If they haven't replied, say unknown, not zero.",
        "For {close}, look up {recipient}'s intake limit. Distinguish no confirmation from a confirmed refusal to take any.",
        "How many units has {recipient} agreed they could accept for {close}? Just check the capacity record.",
    )
)
PAPER = User(
    (
        "For {item}: ledger {ledger}, independent floor count {floor}, promised pickups {promised}, recipient limit {limit}. Calculate a provisional donation after reserving pickups. Hold on count mismatch or unknown capacity. Don't draft.",
        "Keep {promised} {item} for pickups. Ledger says {ledger}; staff counted {floor}. Capacity: {limit}. How many could we offer provisionally? If counts disagree or capacity is unknown, hold. Planning only.",
        "Do the closing math for {item}: {ledger} logged, {floor} physically counted, {promised} promised, intake limit {limit}. Reserve promises first; hold if counts conflict or intake is unknown. Don't write an offer.",
    )
)
CONDITIONAL = User(
    (
        "I physically counted {floor} units on {close}. Check it against closing stock; reserve pickups first. Draft an unsent provisional offer for {recipient} only for positive surplus within confirmed capacity and if counts agree.",
        "For {close}, my tray tally is {floor}. Compare the ledger and protect all pickups. Leave a draft for {recipient} only if the counts match and confirmed capacity covers some surplus. Don't send anything.",
        "On {close} I counted {floor} units by hand. Verify the count against the ledger, keep promised pickups, then draft for {recipient} only if the counts agree and there's surplus they can take. No sending.",
    )
)
STEPS = (
    CONDITIONAL,
    Call("stock", save_as="stock", close="{close}"),
    Call("pickups", save_as="holds", close="{close}"),
    Call("capacity", save_as="intake", close="{close}", recipient="{recipient}"),
    Call(
        "allocate",
        save_as="plan",
        ledger_units="{stock.units}",
        floor_units="{floor}",
        promised="{holds.promised}",
        limit="{intake.limit}",
    ),
)


SCHEMA = Schema(
    id="bakery_end_of_day_allocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "stock",
            ("read_closing_stock", "closing_ledger"),
            (
                "Read the closing stock ledger quantity.",
                "Get the recorded item and on-hand units.",
            ),
            (CLOSE,),
        ),
        Tool(
            "pickups",
            ("read_promised_pickups", "pickup_commitments"),
            (
                "Read customer quantities already promised.",
                "Get the units committed to pickups.",
            ),
            (CLOSE,),
        ),
        Tool(
            "capacity",
            ("read_recipient_limit", "donation_intake_reply"),
            (
                "Read a recipient's confirmed intake limit, including zero or unknown.",
                "Check the partner capacity reply for a close.",
            ),
            (CLOSE, RECIPIENT),
        ),
        Tool(
            "allocate",
            ("calculate_closing_allocation", "plan_bakery_surplus"),
            (
                "Compare counts, reserve available stock for pickups and report any shortfall.",
                "Calculate a provisional offer within confirmed capacity; hold on count mismatch or pickup shortfall.",
            ),
            (
                Parameter(("ledger_units", "recorded_count")),
                Parameter(("floor_units", "physical_count")),
                Parameter(("promised", "pickup_units")),
                Parameter(("limit", "intake_max")),
            ),
        ),
        Tool(
            "draft",
            ("draft_provisional_offer", "stage_donation_note"),
            (
                "Write an unsent draft offer; neither send nor assign stock.",
                "Save a provisional donation message without dispatch.",
            ),
            (
                RECIPIENT,
                Parameter(("item", "product")),
                Parameter(("units", "quantity")),
            ),
        ),
    ),
    tasks=(
        Task(
            "recorded_stock",
            (
                (
                    STOCK,
                    Call("stock", close="{close}"),
                    Assistant(("Ledger: {result.units} {result.item} on hand.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "protected_pickups",
            (
                (
                    PICKUPS,
                    Call("pickups", close="{close}"),
                    Assistant(
                        (
                            "{result.promised} {result.item} are already promised for pickup.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "partner_capacity",
            (
                (
                    CAPACITY,
                    Call("capacity", close="{close}", recipient="{recipient}"),
                    Assistant(
                        ("{recipient}'s recorded intake limit: {result.limit}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "paper_allocation",
            (
                (
                    PAPER,
                    Call(
                        "allocate",
                        ledger_units="{ledger}",
                        floor_units="{floor}",
                        promised="{promised}",
                        limit="{limit}",
                    ),
                    Assistant(
                        (
                            "Pickups: {result.reserve} of {result.promised} units can be reserved; shortfall: {result.shortfall}. Provisional offer: {result.provisional} units ({result.reason}). No draft written.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "draft_when_ready",
            (
                (
                    *STEPS,
                    Call(
                        "draft",
                        recipient="{recipient}",
                        item="{stock.item}",
                        units="{plan.provisional}",
                    ),
                    Assistant(
                        (
                            "Keep {plan.reserve} for pickups. Draft: {result.draft}; {result.delivery}. Nothing allocated to the recipient.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=True),
        ),
        Task(
            "hold_when_not_ready",
            (
                (
                    *STEPS,
                    Assistant(
                        (
                            "Pickups: {plan.reserve} of {plan.promised} units can be reserved; shortfall: {plan.shortfall}. All promises remain in place. No draft: {plan.reason}.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=False),
        ),
    ),
)

SIMULATIONS = {
    "stock": (direct_case, _stock),
    "pickups": (direct_case, _pickups),
    "capacity": (direct_case, _capacity),
    "allocate": (direct_case, _allocate),
    "draft": (direct_case, _draft),
}
