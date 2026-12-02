"""Track baggage custody by leg and require matching acceptance before transfer."""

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


ITINERARIES = (
    (
        ("SEA-YVR", "Rain Coast Air", "Pacific Ramp"),
        ("YVR-NRT", "Pacific Ramp", "Narita Bag Desk"),
    ),
    (
        ("OSL-CPH", "Nord Ramp", "Sound Handling"),
        ("CPH-EDI", "Sound Handling", "Forth Ground"),
    ),
    (
        ("AKL-SYD", "Harbor Ground", "Southern Ramp"),
        ("SYD-PER", "Southern Ramp", "Swan Bag Desk"),
    ),
    (
        ("LIS-MAD", "Tagus Air", "Barajas Ground"),
        ("MAD-BCN", "Barajas Ground", "Catalan Ramp"),
    ),
)


def _records():
    rng = Random(400517)
    states = [
        "accepted",
        "accepted",
        "pending",
        "absent",
        "wrong_leg",
        "wrong_bag",
        "wrong_receiver",
    ] * 100
    bag_ids = [f"G{key}" for key in rng.sample(range(10000, 99999), len(states) // 2)]
    scan_ids = iter(rng.sample(range(10000, 99999), len(states)))
    rng.shuffle(states)
    receipt_ids = iter(rng.sample(range(10000000, 99999999), states.count("accepted")))
    manifests, scans, receipts, desks = {}, {}, {}, {}
    for index, bag in enumerate(bag_ids):
        legs = rng.choice(ITINERARIES)
        for (leg, holder, receiver), (other_leg, _, _) in zip(
            legs, reversed(legs), strict=True
        ):
            handoff = f"H{next(scan_ids)}"
            manifests[bag, leg] = (holder, receiver, handoff)
            if leg not in desks:
                desks[leg] = (
                    receiver,
                    rng.choice((20, 30, 45, 60)),
                    rng.choice(
                        ("arrivals hall", "transfer counter", "baggage services")
                    ),
                )
            state = states.pop()
            if state == "absent":
                continue
            if state == "accepted":
                receipts[bag, leg] = f"R{next(receipt_ids)}"
            scanned_bag = (
                bag_ids[(index + 1) % len(bag_ids)] if state == "wrong_bag" else bag
            )
            scans[handoff] = (
                scanned_bag,
                other_leg if state == "wrong_leg" else leg,
                holder if state == "wrong_receiver" else receiver,
                "pending" if state == "pending" else "accepted",
            )
    return manifests, scans, receipts, desks


MANIFESTS, SCANS, RECEIPTS, DESKS = _records()


def _manifest(bag, leg):
    holder, receiver, handoff = MANIFESTS[bag, leg]
    return {"holder": holder, "receiver": receiver, "handoff": handoff}


def _scan(handoff):
    entry = SCANS.get(handoff)
    if entry is None:
        return {"entry": "no acceptance scan"}
    bag, leg, receiver, status = entry
    return {"entry": f"{status}: {bag}, {leg}, {receiver}"}


def _finding(bag, leg, handoff):
    holder, receiver, expected = MANIFESTS[bag, leg]
    if handoff != expected:
        return False, f"wrong handoff reference; {holder} remains on record"
    entry = SCANS.get(handoff)
    if entry is None:
        return False, f"no acceptance scan; {holder} remains on record"
    observed_bag, observed_leg, observed_receiver, state = entry
    if observed_bag != bag or observed_leg != leg:
        return (
            False,
            f"scan is for {observed_bag} on {observed_leg}; {holder} remains on record",
        )
    if observed_receiver != receiver:
        return (
            False,
            f"scan names {observed_receiver}, not {receiver}; {holder} remains on record",
        )
    if state != "accepted":
        return False, f"{receiver} has not accepted; {holder} remains on record"
    return True, f"{receiver} accepted this bag on this leg"


def _assess(bag, leg, handoff):
    accepted, text = _finding(bag, leg, handoff)
    return {"finding": text, "receipt": RECEIPTS[bag, leg] if accepted else "none"}


def _record(bag, leg, receipt):
    holder, receiver, handoff = MANIFESTS[bag, leg]
    expected = RECEIPTS.get((bag, leg))
    if expected is None or receipt != expected or not _finding(bag, leg, handoff)[0]:
        return {"status": "not recorded", "holder": holder}
    return {"status": "recorded", "holder": receiver}


def _claim(leg):
    desk, minutes, location = DESKS[leg]
    return {"policy": f"{desk}, {location}, from {minutes} minutes after arrival"}


def _cases(rng, count, accepted=None):
    keys = tuple(
        key
        for key, (_, _, ref) in MANIFESTS.items()
        if accepted is None or _finding(*key, ref)[0] == accepted
    )
    for bag, leg in rng.sample(keys, count):
        yield {"bag": bag, "leg": leg, "handoff": MANIFESTS[bag, leg][2]}


def _claim_cases(rng, count):
    for leg in rng.sample(tuple(DESKS), count):
        yield {"leg": leg}


BAG = Parameter(("bag", "tag"))
LEG = Parameter(("leg", "segment"))
HANDOFF = Parameter(("handoff", "transfer_ref"))
MANIFEST = Call("manifest", bag="{bag}", leg="{leg}", save_as="manifest")
ASSESS = Call(
    "assess",
    bag="{bag}",
    leg="{leg}",
    handoff="{manifest.handoff}",
    save_as="assessment",
)
CONDITIONAL = User(
    (
        "For {bag} on {leg}, record the custody transfer only if the intended receiver explicitly accepted that bag on that leg.",
        "Update custody for {bag}, leg {leg}, but only with matching acceptance from the receiving handler. Otherwise leave it alone.",
        "On {leg}, transfer {bag}'s custody in the ledger if the named recipient's acceptance is documented for this leg. Don't update on incomplete evidence.",
    )
)

SCHEMA = Schema(
    "travel_baggage_handoff_ownership",
    (
        Tool(
            "manifest",
            ("leg_bag_manifest", "read_custody_entry"),
            (
                "Read the holder and planned handoff for a bag and leg.",
                "Get the recorded custodian, intended receiver and transfer ref.",
            ),
            (BAG, LEG),
        ),
        Tool(
            "scan",
            ("receiver_scan", "read_acceptance_event"),
            (
                "Read the raw receiver scan for a handoff reference.",
                "Get the original acceptance entry from the scan ledger.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "assess",
            ("verify_bag_handoff", "compare_custody_records"),
            (
                "Compare the manifest and scan; issue a receipt only for matching acceptance.",
                "Verify the bag, leg and receiver; return a custody receipt only if accepted.",
            ),
            (BAG, LEG, HANDOFF),
        ),
        Tool(
            "record",
            ("record_custody_transfer", "save_new_holder"),
            (
                "Record the accepted receiver as custodian with a verified receipt.",
                "Update leg custody using an acceptance receipt.",
            ),
            (BAG, LEG, Parameter(("receipt", "acceptance_ref"))),
        ),
        Tool(
            "claim",
            ("leg_claim_policy", "bag_claim_desk"),
            (
                "Read a leg's baggage claim desk and opening rule.",
                "Find the claim counter and timing after arrival for a leg.",
            ),
            (LEG,),
        ),
    ),
    (
        Task(
            "verified_transfer",
            (
                (
                    CONDITIONAL,
                    MANIFEST,
                    ASSESS,
                    Call(
                        "record",
                        bag="{bag}",
                        leg="{leg}",
                        receipt="{assessment.receipt}",
                    ),
                    Assistant(
                        (
                            "Transfer {result.status} for {leg}. Custodian: {result.holder}.",
                        )
                    ),
                ),
            ),
            partial(_cases, accepted=True),
        ),
        Task(
            "unresolved_transfer",
            (
                (
                    CONDITIONAL,
                    MANIFEST,
                    ASSESS,
                    Assistant(("No custody change: {assessment.finding}.",)),
                ),
            ),
            partial(_cases, accepted=False),
        ),
        Task(
            "evidence_only",
            (
                (
                    User(
                        (
                            "Was {bag} accepted by the next handler on {leg}? Check the evidence but don't update custody.",
                            "Verify the handoff for {bag} on {leg}. I need the finding, not a ledger change.",
                            "Does the receiver scan prove acceptance on {leg} for {bag}? Read only.",
                        )
                    ),
                    MANIFEST,
                    ASSESS,
                    Assistant(
                        ("Handoff check: {assessment.finding}. Nothing changed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "manifest_holder",
            (
                (
                    User(
                        (
                            "Who is listed as the holder of {bag} on {leg}, and who is due to receive it? Read the manifest only.",
                            "What does the manifest say about custody and the planned recipient for {bag} on {leg}?",
                            "Show me the recorded holder and intended next handler for {bag}, leg {leg}; no changes.",
                        )
                    ),
                    MANIFEST,
                    Assistant(
                        (
                            "On record: {manifest.holder}. Intended receiver: {manifest.receiver}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "scan_only",
            (
                (
                    User(
                        (
                            "What's in the receiver scan for {handoff}? Don't reconcile or edit it.",
                            "Show the raw acceptance entry for handoff {handoff}.",
                            "Read scan reference {handoff} from the receiver's ledger; I only need the scan.",
                        )
                    ),
                    Call("scan", handoff="{handoff}"),
                    Assistant(("Receiver ledger: {result.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "claim_desk",
            (
                (
                    User(
                        (
                            "Where and when is baggage claim for {leg}? I only need the policy.",
                            "Find the baggage claim desk and opening time relative to arrival on {leg}.",
                            "For leg {leg}, where do I claim bags, and how long after arrival does the desk open?",
                        )
                    ),
                    Call("claim", leg="{leg}"),
                    Assistant(("Claim for {leg}: {result.policy}.",)),
                ),
            ),
            _claim_cases,
            case_count=len(DESKS),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "manifest": (direct_case, _manifest),
    "scan": (direct_case, _scan),
    "assess": (direct_case, _assess),
    "record": (direct_case, _record),
    "claim": (direct_case, _claim),
}
