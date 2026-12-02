"""Separate signed outgoing units, retained stock and repeated pickup acknowledgments."""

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


def _records():
    rng = Random(31470)
    receipt_ids = [str(code) for code in rng.sample(range(10000, 99999), 1200)]
    codes = iter(rng.sample(range(100000, 999999), 6000))
    for i in range(1200):
        receipt = receipt_ids[i]
        bin_id, permit, event, ack_a, ack_b = (str(next(codes)) for _ in range(5))
        item = rng.choice(("gel pens", "erasers", "index cards", "pencil grips"))
        loaded = rng.randint(8, 30)
        outgoing = rng.randint(2, loaded - 2)
        left = loaded - outgoing
        # A floor count is a separate observation, not the receipt's arithmetic.
        counted = left + (rng.choice((-1, 1)) if i % 5 == 2 else 0)
        limit = outgoing - 1 if i % 5 == 3 else outgoing
        owner = receipt_ids[(i + 1) % len(receipt_ids)] if i % 5 == 4 else receipt
        ack_ids = [ack_a] * rng.randint(1, 3) + [ack_b] * rng.randint(0, 2)
        rng.shuffle(ack_ids)
        yield (
            receipt,
            (
                bin_id,
                permit,
                event,
                item,
                loaded,
                outgoing,
                counted,
                limit,
                owner,
                ack_ids,
            ),
        )


_PICKUPS = dict(_records())
_COUNTS = {row[0]: (row[3], row[6]) for row in _PICKUPS.values()}
_PERMITS = {row[1]: (row[8], row[7]) for row in _PICKUPS.values()}
_ACKS = {row[2]: (receipt, row[9]) for receipt, row in _PICKUPS.items()}


def _receipt(receipt):
    bin_id, permit, event, item, loaded, outgoing, *_ = _PICKUPS[receipt]
    return {
        "bin": bin_id,
        "permit": permit,
        "event": event,
        "item": item,
        "loaded": loaded,
        "signed_out": outgoing,
        "expected_left": loaded - outgoing,
    }


def _count(bin_id):
    item, units = _COUNTS[bin_id]
    return {"item": item, "counted_left": units}


def _permit(permit):
    receipt, limit = _PERMITS[permit]
    return {"receipt": receipt, "allowed_out": limit}


def _acks(event):
    receipt, ack_ids = _ACKS[event]
    distinct = len(set(ack_ids))
    return {
        "receipt": receipt,
        "ack_ids": ack_ids,
        "distinct": distinct,
        "duplicates": len(ack_ids) - distinct,
    }


def _post(receipt, permit):
    row = _receipt(receipt)
    if (
        _PERMITS.get(permit) != (receipt, row["signed_out"])
        or _count(row["bin"])["counted_left"] != row["expected_left"]
    ):
        return {"status": "held"}
    return {
        "status": "reconciled",
        "out": row["signed_out"],
        "left": row["expected_left"],
    }


def _branch(receipt, row):
    if row[6] != row[4] - row[5]:
        return "tally"
    if row[8] != receipt:
        return "owner"
    return "permit" if row[7] != row[5] else "post"


def _cases(rng, count, *, branch=None):
    eligible = [
        (receipt, row)
        for receipt, row in _PICKUPS.items()
        if branch is None or _branch(receipt, row) == branch
    ]
    for receipt, row in rng.sample(eligible, count):
        yield {"receipt": receipt, "bin_id": row[0], "permit": row[1], "event": row[2]}


RECEIPT = Call("receipt", receipt="{receipt}", save_as="slip")
COUNT = Call("count", bin_id="{slip.bin}", save_as="stock")
PERMIT = Call("permit", permit="{slip.permit}", save_as="grant")
RECONCILE = User(
    (
        "Close custody for receipt {receipt} if the permit covers exactly the signed outgoing units and the bin count matches what should remain. Otherwise tell me what's off.",
        "For slip {receipt}, reconcile the partial pickup only if the authorization and remaining physical count agree with the signed slip.",
        "You may close receipt {receipt} after confirming its exact outgoing authorization and verifying retained units against the bin count. Hold on any mismatch.",
    )
)

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("receipt", _receipt),
        ("count", _count),
        ("permit", _permit),
        ("acks", _acks),
        ("post", _post),
    )
}

SCHEMA = Schema(
    "stationery_swap_split_pickup_custody",
    (
        Tool(
            "receipt",
            ("signed_pickup", "pickup_slip"),
            (
                "Read signed outgoing and starting units.",
                "Open the partial pickup receipt and linked records.",
            ),
            (Parameter(("receipt", "slip_id")),),
        ),
        Tool(
            "count",
            ("bin_count", "retained_tally"),
            (
                "Read physically counted leftovers.",
                "Get the retained-stock floor count.",
            ),
            (Parameter(("bin_id", "bin")),),
        ),
        Tool(
            "permit",
            ("pickup_permission", "read_permit"),
            (
                "Read exact authorized quantity and slip.",
                "Fetch the receipt-specific outgoing allowance.",
            ),
            (Parameter(("permit", "permit_id")),),
        ),
        Tool(
            "acks",
            ("ack_log", "pickup_acknowledgments"),
            (
                "Read event acknowledgment retries.",
                "Find duplicate notices for a pickup event.",
            ),
            (Parameter(("event", "pickup_event")),),
        ),
        Tool(
            "post",
            ("post_custody", "close_pickup"),
            (
                "Record reconciliation with exact slip and permit.",
                "Close split custody only after evidence agrees.",
            ),
            (Parameter(("receipt", "slip_id")), Parameter(("permit", "permit_id"))),
        ),
    ),
    (
        Task(
            "close",
            (
                (
                    RECONCILE,
                    RECEIPT,
                    PERMIT,
                    COUNT,
                    Call("post", receipt="{receipt}", permit="{slip.permit}"),
                    Assistant(
                        (
                            "Reconciled: {result.out} units went out; {result.left} remain.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="post"),
        ),
        Task(
            "hold-count",
            (
                (
                    RECONCILE,
                    RECEIPT,
                    PERMIT,
                    COUNT,
                    Assistant(
                        (
                            "Not closed. The slip implies {slip.expected_left} remain, but the bin has {stock.counted_left}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="tally"),
        ),
        Task(
            "hold-permit",
            (
                (
                    RECONCILE,
                    RECEIPT,
                    PERMIT,
                    COUNT,
                    Assistant(
                        (
                            "Not closed. The slip records {slip.signed_out} out; the permit authorizes {grant.allowed_out}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="permit"),
        ),
        Task(
            "hold-permit-owner",
            (
                (
                    RECONCILE,
                    RECEIPT,
                    PERMIT,
                    COUNT,
                    Assistant(
                        (
                            "Not closed. The permit covers receipt {grant.receipt}, not receipt {receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="owner"),
        ),
        Task(
            "receipt-only",
            (
                (
                    User(
                        (
                            "What does receipt {receipt} actually say went out and should remain? Don't close anything.",
                            "Check the signed split on {receipt}; I need the slip's quantities, not a reconciliation.",
                            "I have slip {receipt} but haven't approved any change. Read the outgoing and expected leftover counts.",
                        )
                    ),
                    RECEIPT,
                    Assistant(
                        (
                            "The signed slip shows {slip.signed_out} {slip.item} outgoing; {slip.expected_left} should remain.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "floor-only",
            (
                (
                    User(
                        (
                            "How many items are physically left in bin {bin_id}? Use the floor count, not the pickup slip.",
                            "Read the remaining stock tally for {bin_id}.",
                            "For bin {bin_id}, give me the observed leftovers without changing custody.",
                        )
                    ),
                    Call("count", bin_id="{bin_id}"),
                    Assistant(
                        ("The bin count is {result.counted_left} {result.item}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dedupe-ack",
            (
                (
                    User(
                        (
                            "Count distinct acknowledgments and repeated notices for pickup event {event}. Don't count retries as new transfers.",
                            "Were acknowledgment entries for event {event} duplicates? Check the event log only.",
                            "Deduplicate the pickup notices for {event}; I need distinct IDs and the number of repeats, not unit counts.",
                        )
                    ),
                    Call("acks", event="{event}"),
                    Assistant(
                        (
                            "There are {result.distinct} distinct acknowledgments and {result.duplicates} repeat notices; repeats are not transfers.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
