"""Reconcile accessory intake at a different depot without moving the bicycle."""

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


DEPOTS = ("Quay", "Cedar", "Abbey", "Station", "Market", "Canal")


def _build():
    rng = Random(19305)
    claims, events, desks, ledgers, tickets = {}, {}, {}, {}, {}
    count = 2200
    for i in range(count):
        receipt = f"{rng.getrandbits(48):012x}"
        other_receipt = f"{rng.getrandbits(48):012x}"
        asset = f"A{(7919 * i + 311) % 10007:04d}"
        other_asset = f"A{(7919 * (i + count) + 311) % 10007:04d}"
        origin, destination, other_depot = rng.sample(DEPOTS, 3)
        same_depot = i % 10 == 0
        if same_depot:
            destination = origin
        bike_depot = rng.choice(DEPOTS)
        kind = rng.choice(("child seat", "bag", "lock", "helmet", "light kit"))
        code = f"{rng.getrandbits(48):012x}"
        ticket = f"{rng.getrandbits(48):012x}"
        claims[receipt] = {
            "asset": asset,
            "kind": kind,
            "issued_at": origin,
            "claimed_at": destination,
        }
        event = {
            "asset": asset
            if same_depot
            else rng.choice((asset, asset, asset, other_asset)),
            "at": destination
            if same_depot
            else rng.choice((destination, destination, destination, other_depot)),
            "slip": receipt
            if same_depot
            else rng.choice((receipt, receipt, receipt, other_receipt)),
            "event": "accepted"
            if same_depot
            else rng.choice(("accepted", "accepted", "inspected")),
            "ref": code,
        }
        events[code] = event
        desks[asset, destination] = code
        ledgers[asset] = {
            "reconciled_at": "none"
            if same_depot
            else rng.choice(("none", "none", destination, other_depot)),
            "bike_at": bike_depot,
        }
        tickets[ticket] = receipt, code
    return claims, events, desks, ledgers, tickets


CLAIMS, EVENTS, DESKS, LEDGERS, TICKETS = _build()
TICKET_FOR = {pair: ticket for ticket, pair in TICKETS.items()}


def _claim(receipt):
    return CLAIMS[receipt]


def _dock(asset, depot):
    ref = DESKS.get((asset, depot))
    if ref is None:
        return {"reason": "no intake record for this accessory at this depot"}
    return EVENTS[ref]


def _ledger(asset):
    return LEDGERS[asset]


def _mismatch(receipt, event):
    claim = CLAIMS[receipt]
    if event["asset"] != claim["asset"]:
        return "depot scanned a different asset"
    if event["at"] != claim["claimed_at"]:
        return "scan was at a different depot"
    if event["slip"] != receipt:
        return "depot logged a different receipt"
    if event["event"] != "accepted":
        return "depot inspected the item but did not take it into custody"
    return ""


def _preview(receipt, event_ref):
    claim = CLAIMS[receipt]
    if claim["issued_at"] == claim["claimed_at"]:
        return {"reason": "not a cross-depot return"}
    reason = _mismatch(receipt, EVENTS[event_ref])
    if reason:
        return {"reason": reason}
    if LEDGERS[claim["asset"]]["reconciled_at"] != "none":
        return {"reason": "the asset already has a reconciliation entry"}
    if (receipt, event_ref) not in TICKET_FOR:
        return {"reason": "receipt and event not linked to a preview"}
    return {
        "ticket": TICKET_FOR[receipt, event_ref],
        "reason": "cleared to reconcile the accessory",
    }


def _reconcile(ticket):
    receipt, ref = TICKETS[ticket]
    if _preview(receipt, ref).get("ticket") != ticket:
        return {"status": "not posted"}
    claim = CLAIMS[receipt]
    return {"status": "posted", "asset": claim["asset"], "depot": claim["claimed_at"]}


def _cases(rng, count, *, branch):
    pool = []
    for ticket, (receipt, ref) in TICKETS.items():
        claim = CLAIMS[receipt]
        if claim["issued_at"] == claim["claimed_at"]:
            outcome = "same_depot"
        else:
            outcome = (
                "clear" if _preview(receipt, ref).get("ticket") == ticket else "blocked"
            )
        if branch is None or outcome == branch:
            problem = _mismatch(receipt, EVENTS[ref])
            pool.append(
                {
                    "receipt": receipt,
                    "asset": claim["asset"],
                    "depot": claim["claimed_at"],
                    "finding": f"They disagree: {problem}."
                    if problem
                    else "They match: the depot accepted that exact asset on this receipt.",
                }
            )
    yield from rng.sample(pool, count)


def _task(id, user, steps, reply, *, branch=None):
    return Task(
        id, ((user, *steps, Assistant((reply,))),), partial(_cases, branch=branch)
    )


RECEIPT = Parameter(("receipt", "return_slip"))
ASSET = Parameter(("asset", "accessory_tag"))
DEPOT = Parameter(("depot", "intake_site"))
CLAIM = Call("claim", save_as="slip", receipt="{receipt}")
DOCK = Call("dock", save_as="intake", asset="{slip.asset}", depot="{slip.claimed_at}")
PREVIEW = Call("preview", save_as="gate", receipt="{receipt}", event_ref="{intake.ref}")
RECONCILE = User(
    (
        "Reconcile cross-depot receipt {receipt} only if the intake log confirms it and the preview clears. Leave the bike where it is.",
        "Post the accessory return on {receipt} if exact depot intake backs it and the preview permits it. Don't move the bike.",
        "For slip {receipt}, match the exact accessory to the receiving depot; post only if cleared, with no bicycle location change.",
    )
)

SCHEMA = Schema(
    "bicycle_rental_cross_depot_accessory_reconciliation",
    (
        Tool(
            "claim",
            ("read_return_slip", "lookup_accessory_receipt"),
            (
                "Read the asset and claimed return depot on a slip.",
                "Show the origin and return claim for one receipt.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "dock",
            ("accessory_intake_log", "find_depot_scan"),
            (
                "Find the depot's intake evidence for an asset.",
                "Read the scan matched by a depot's accessory desk.",
            ),
            (ASSET, DEPOT),
        ),
        Tool(
            "ledger",
            ("read_location_register", "accessory_location_record"),
            (
                "Read reconciled depot and unchanged bicycle location.",
                "Show stored accessory and bicycle location entries.",
            ),
            (ASSET,),
        ),
        Tool(
            "preview",
            ("check_reconciliation", "preview_cross_depot_post"),
            (
                "Check whether a slip and intake event can be reconciled.",
                "Preview posting with exact receipt and event evidence.",
            ),
            (RECEIPT, Parameter(("event_ref", "scan_ref"))),
        ),
        Tool(
            "reconcile",
            ("post_accessory_reconciliation", "record_depot_handoff"),
            (
                "Post a cleared accessory ticket; never move the bicycle.",
                "Reconcile only the accessory from a preview ticket.",
            ),
            (Parameter(("ticket", "preview_token")),),
        ),
    ),
    (
        _task(
            "receipt_claim",
            User(
                (
                    "Where does return slip {receipt} say the accessory came back?",
                    "Read the asset and depot off return receipt {receipt}.",
                    "What accessory and return site are claimed on {receipt}?",
                )
            ),
            (CLAIM,),
            "Slip {receipt} lists {slip.asset} ({slip.kind}) at {slip.claimed_at}, issued at {slip.issued_at}.",
        ),
        _task(
            "depot_evidence",
            User(
                (
                    "Check the {depot} intake scan for accessory {asset}.",
                    "What has {depot} actually logged for {asset}?",
                    "Show depot desk evidence at {depot} associated with {asset}.",
                )
            ),
            (Call("dock", save_as="intake", asset="{asset}", depot="{depot}"),),
            "The log shows {intake.event} for {intake.asset} at {intake.at} under slip {intake.slip}.",
        ),
        _task(
            "location_register",
            User(
                (
                    "Where are {asset} and its bicycle recorded now?",
                    "Read the reconciled depot and bike location entries for {asset}.",
                    "What's in the location register for accessory {asset} and its linked bike?",
                )
            ),
            (Call("ledger", save_as="location", asset="{asset}"),),
            "Accessory reconciliation: {location.reconciled_at}. Bicycle location: {location.bike_at}.",
        ),
        _task(
            "verify_intake",
            User(
                (
                    "Does the receiving depot evidence confirm return slip {receipt}? Don't post anything.",
                    "Compare {receipt} with the receiving depot's intake log without editing the register.",
                    "Verify the exact asset and slip at its claimed return site for {receipt}; read-only.",
                )
            ),
            (CLAIM, DOCK),
            "{finding}",
        ),
        _task(
            "preview_only",
            User(
                (
                    "Preview posting cross-depot return slip {receipt}. Don't post it.",
                    "Would {receipt} clear the accessory reconciliation gate? No changes.",
                    "Tell me if the desk would let me reconcile {receipt}, but leave the register alone.",
                )
            ),
            (CLAIM, DOCK, PREVIEW),
            "Preview: {gate.reason}. Nothing posted.",
        ),
        _task(
            "post_clear",
            RECONCILE,
            (CLAIM, DOCK, PREVIEW, Call("reconcile", ticket="{gate.ticket}")),
            "Posted {result.asset} at {result.depot}; no bicycle location change.",
            branch="clear",
        ),
        _task(
            "post_blocked",
            RECONCILE,
            (CLAIM, DOCK, PREVIEW),
            "No entry posted: {gate.reason}. The bicycle location was not changed.",
            branch="blocked",
        ),
        _task(
            "post_same_depot",
            RECONCILE,
            (CLAIM, DOCK, PREVIEW),
            "No entry posted: {gate.reason}. The bicycle location was not changed.",
            branch="same_depot",
        ),
        _task(
            "no_authority",
            User(
                (
                    "Pull slip {receipt} before I decide whether to reconcile it.",
                    "Just find the asset on {receipt}; hold off on posting until I ask.",
                    "Look up receipt {receipt} for a possible later reconciliation; don't post now.",
                )
            ),
            (CLAIM,),
            "Slip {receipt} lists {slip.asset} at {slip.claimed_at}. I didn't post anything.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("claim", _claim),
        ("dock", _dock),
        ("ledger", _ledger),
        ("preview", _preview),
        ("reconcile", _reconcile),
    )
}
