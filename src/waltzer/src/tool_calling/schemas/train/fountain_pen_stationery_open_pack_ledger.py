"""Count opened stationery as loose stock, never again as sealed packs."""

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


_OUTCOMES = ("ready", "held", "short", "seal_disagrees", "allocation_disagrees")
_STOCK = (
    "blotting cards",
    "ink test cards",
    "laid envelopes",
    "pen sleeves",
    "letter sheets",
    "sample tags",
)


def _fixtures():
    rng = Random(818032)
    outcomes = list(_OUTCOMES) * 224
    rng.shuffle(outcomes)
    ids = iter(rng.sample(range(0x100000, 0x1000000), 4 * len(outcomes)))
    for outcome in outcomes:
        batch, pickup, permit, receipt = (f"{next(ids):06X}" for _ in range(4))
        received = rng.randint(10, 30)
        opened = rng.randint(1, received - 2)
        size = rng.choice((6, 8, 10, 12, 15, 20, 24))
        sealed = received - opened
        allocated = rng.randrange(opened * size)
        released = rng.randint(0, opened * size // 2)
        free = opened * size - allocated
        quantity = max(
            1,
            free
            + (rng.randint(1, 6) if outcome == "short" else -rng.randint(0, free - 1)),
        )
        counted = free
        if outcome == "seal_disagrees":
            sealed += rng.choice((-2, -1, 1, 2))
        elif outcome == "allocation_disagrees":
            counted += rng.choice((-min(2, free), -1, 1, 2))
        seals = {"stock": rng.choice(_STOCK), "received": received, "sealed": sealed}
        journal = {"opened": opened, "per_pack": size}
        allocations = {
            "reserved": allocated + released,
            "released": released,
            "loose_count": counted,
        }
        hold = (
            rng.choice(
                ("ticket frozen", "counter transfer pending", "pickup window closed")
            )
            if outcome == "held"
            else None
        )
        yield (
            batch,
            (
                seals,
                journal,
                allocations,
                pickup,
                quantity,
                hold,
                permit,
                receipt,
                outcome,
            ),
        )


_BATCHES = dict(_fixtures())
_PERMITS = {row[6]: batch for batch, row in _BATCHES.items()}


def _seals(batch):
    return _BATCHES[batch][0]


def _opening(batch):
    return _BATCHES[batch][1]


def _allocations(batch):
    return _BATCHES[batch][2]


def _balances(seals, opening, allocations):
    sealed = seals["received"] - opening["opened"]
    free = (
        opening["opened"] * opening["per_pack"]
        - allocations["reserved"]
        + allocations["released"]
    )
    return sealed, free


def _preview(batch, pickup, quantity):
    seals, opening, allocations, expected_pickup, amount, hold, permit, _, _ = _BATCHES[
        batch
    ]
    if pickup != expected_pickup or quantity != str(amount):
        return {"status": "not the pickup request on file"}
    sealed, free = _balances(seals, opening, allocations)
    if sealed != seals["sealed"] or free != allocations["loose_count"]:
        return {"status": "counts disagree"}
    if amount > free:
        return {"status": "insufficient loose stock"}
    if hold:
        return {"status": "held", "reason": hold}
    return {"status": "eligible", "permit": permit}


def _allocate(permit):
    batch = _PERMITS.get(permit)
    if batch is None:
        return {"status": "refused"}
    seals, opening, allocations, pickup, quantity, _, _, receipt, _ = _BATCHES[batch]
    if _preview(batch, pickup, str(quantity)).get("permit") != permit:
        return {"status": "refused"}
    _, free = _balances(seals, opening, allocations)
    return {"allocated": quantity, "loose_left": free - quantity, "receipt": receipt}


def _cases(rng, count, *, outcome=None):
    pool = [
        batch
        for batch, row in _BATCHES.items()
        if outcome is None or row[-1] == outcome
    ]
    for batch in rng.sample(pool, count):
        seals, opening, allocations, pickup, quantity, *_ = _BATCHES[batch]
        sealed, free = _balances(seals, opening, allocations)
        yield {
            "batch": batch,
            "pickup": pickup,
            "quantity": str(quantity),
            "sealed_expected": sealed,
            "free_expected": free,
        }


SEALS = Call("seals", batch="{batch}", save_as="counts")
OPENING = Call("opening", batch="{batch}", save_as="opens")
ALLOCATIONS = Call("allocations", batch="{batch}", save_as="loose")
PREVIEW = Call(
    "preview", batch="{batch}", pickup="{pickup}", quantity="{quantity}", save_as="gate"
)
RESERVE = User(
    (
        "Reserve {quantity} loose pieces from batch {batch} for pickup {pickup} only if the opening and allocation books reconcile to the sealed and loose counts, and the preview clears. Don't open packs.",
        "For {pickup}, allocate {quantity} from already open packs in {batch}. Check both counts against the books first; save only if they agree, loose stock covers it, and preview permits.",
        "Can {pickup} get {quantity} loose pieces from {batch}? Make the reservation only with matching book and counted balances and an eligible preview. Keep sealed packs sealed.",
    )
)


def _reserve(outcome):
    steps = (RESERVE, SEALS, OPENING, ALLOCATIONS)
    if outcome == "seal_disagrees":
        reply = "No reservation. Receipts less openings give {sealed_expected} sealed packs, but the count is {counts.sealed}."
    elif outcome == "allocation_disagrees":
        reply = "No reservation. Opened pieces less net allocations give {free_expected} free, but the loose count is {loose.loose_count}."
    elif outcome == "short":
        reply = "Counts reconcile, but only {loose.loose_count} loose pieces are free against {quantity} requested. No reservation or pack opening."
    else:
        steps += (PREVIEW,)
        if outcome == "held":
            reply = "The counts reconcile and {loose.loose_count} are free, but the preview reports {gate.reason}. Nothing changed."
        else:
            steps += (Call("allocate", permit="{gate.permit}"),)
            reply = "Reserved {result.allocated} for {pickup}. {result.loose_left} loose pieces remain free. Receipt {result.receipt}; sealed packs untouched."
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task_id, prompts, call, reply):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), _cases)


BATCH = Parameter(("batch", "stock_ref"))
SCHEMA = Schema(
    id="fountain_pen_stationery_open_pack_ledger",
    offer_all_tools=True,
    tools=(
        Tool(
            "seals",
            ("read_sealed_count", "pack_receipts_and_count"),
            (
                "Read packs received and independently counted sealed.",
                "Read intake packs and current sealed count for a batch.",
            ),
            (BATCH,),
        ),
        Tool(
            "opening",
            ("read_opening_journal", "opened_pack_log"),
            (
                "Read packs opened and pieces per pack.",
                "Get the batch's open-pack entries and pack size.",
            ),
            (BATCH,),
        ),
        Tool(
            "allocations",
            ("read_loose_ledger", "loose_allocations_and_count"),
            (
                "Read reservations, releases and physically free loose pieces.",
                "Read the allocation totals and independent loose count.",
            ),
            (BATCH,),
        ),
        Tool(
            "preview",
            ("preview_loose_reservation", "check_pickup_allocation"),
            (
                "Dry-run a reservation of loose pieces for a pickup.",
                "Check an exact batch, pickup and quantity without reserving.",
            ),
            (
                BATCH,
                Parameter(("pickup", "pickup_ref")),
                Parameter(("quantity", "pieces")),
            ),
        ),
        Tool(
            "allocate",
            ("reserve_open_stock", "apply_loose_reservation"),
            (
                "Reserve only the loose pieces bound to the preview permit.",
                "Post an eligible pickup reservation; do not open packs.",
            ),
            (Parameter(("permit", "reservation_key")),),
        ),
    ),
    tasks=(
        *(_reserve(outcome) for outcome in _OUTCOMES),
        _read(
            "seals_only",
            (
                "How many packs came in for {batch}, and how many are sealed now?",
                "Read the sealed pack count and intake for {batch}.",
                "Show received and counted-sealed packs in stock batch {batch}.",
            ),
            SEALS,
            "{counts.stock}: {counts.received} packs received, {counts.sealed} counted sealed.",
        ),
        _read(
            "openings_only",
            (
                "How many packs were opened in {batch} and how many pieces are in each?",
                "Read pack openings and pack size for {batch}, not the reservation book.",
                "What does the opening journal say for {batch}?",
            ),
            OPENING,
            "Opened {opens.opened} packs, {opens.per_pack} pieces per pack.",
        ),
        _read(
            "allocations_only",
            (
                "Give me reservations, releases and counted loose stock for {batch}.",
                "Read the loose ledger for {batch}; don't issue anything.",
                "What pieces are booked, released or counted free in batch {batch}?",
            ),
            ALLOCATIONS,
            "Reserved {loose.reserved} in total, released {loose.released}; {loose.loose_count} pieces physically counted free.",
        ),
        _read(
            "preview_only",
            (
                "Dry-run pickup {pickup} for {quantity} loose pieces from {batch}; no reservation.",
                "Check whether {batch} can reserve {quantity} for {pickup}, preview only.",
                "No changes: would {pickup} accept a reservation of {quantity} from the loose stock of {batch}?",
            ),
            PREVIEW,
            "Preview: {gate.status}. No reservation was posted.",
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("seals", _seals),
        ("opening", _opening),
        ("allocations", _allocations),
        ("preview", _preview),
        ("allocate", _allocate),
    )
}
