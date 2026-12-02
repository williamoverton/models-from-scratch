"""Replay explicit fare-correction links over offline posting records."""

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


def _catalog():
    rng = Random(607214)
    numbers = iter(rng.sample(range(1000, 10000), 1600))
    trips, entries, links, settlement, receipts = {}, {}, {}, {}, {}
    for _ in range(320):
        trip, original, reversal, replacement, unrelated = (
            str(next(numbers)) for _ in range(5)
        )
        fare = rng.choice((160, 200, 240, 300, 360, 420))
        corrected = fare + rng.choice((-60, -40, -20, 20, 40))
        states = ("posted", "posted", "pending", "failed", "unknown")
        entries[original] = (fare, rng.choice(("posted", "posted", *states)))
        entries[reversal] = (-fare, rng.choice(states))
        entries[replacement] = (corrected, rng.choice(states))
        entries[unrelated] = (rng.choice((90, 135, 180, fare)), rng.choice(states))
        reverse_of = rng.choice((original, original, original, unrelated, None))
        replaces = rng.choice((reversal, reversal, reversal, unrelated, None))
        links[original] = (reversal, reverse_of, replacement, replaces)
        refs = [original, reversal, replacement, unrelated]
        rng.shuffle(refs)
        trips[trip] = (original, refs)
        receipts[trip] = sum(
            entries[ref][0] for ref in refs if entries[ref][1] == "posted"
        )
        for ref in refs:
            amount, state = entries[ref]
            adjustment = rng.choice((0, 0, 0, 10, -15))
            settlement[ref] = (
                amount + adjustment,
                rng.choice((state, state, state, state, *states)),
            )
    return trips, entries, links, settlement, receipts


TRIPS, ENTRIES, LINKS, SETTLEMENT, RECEIPTS = _catalog()


def _ledger(trip):
    original, refs = TRIPS[trip]
    rows = [f"{ref} {ENTRIES[ref][0]:+d} {ENTRIES[ref][1]}" for ref in refs]
    return {"original": original, "postings_cents": "; ".join(rows)}


def _links(original):
    reversal, reverse_of, replacement, replaces = LINKS[original]
    return {
        "reversal": f"{reversal} reverses {reverse_of or 'unrecorded'}",
        "replacement": f"{replacement} replaces {replaces or 'unrecorded'}",
    }


def _entry(posting):
    amount, state = ENTRIES[posting]
    return {"cents": amount, "state": state}


def _settled(posting):
    amount, state = SETTLEMENT[posting]
    return {"cents": amount, "state": state}


def _receipt(trip):
    return {"printed_net_cents": RECEIPTS[trip]}


def _replay(trip):
    original, _ = TRIPS[trip]
    reversal, reverse_of, replacement, replaces = LINKS[original]
    chain = [original]
    if reverse_of == original:
        chain.append(reversal)
        if replaces == reversal:
            chain.append(replacement)
    amounts = [ENTRIES[ref][0] for ref in chain if ENTRIES[ref][1] == "posted"]
    open_refs = [ref for ref in chain if ENTRIES[ref][1] in ("pending", "unknown")]
    included = ", ".join(ref for ref in chain if ENTRIES[ref][1] == "posted") or "none"
    net = (
        f"Supported posted net {sum(amounts)}c (counted {included})."
        if amounts
        else "No linked amount is confirmed posted."
    )
    if reverse_of != original:
        net += f" Reversal {reversal} does not link to {original}; replacement excluded as well."
    elif replaces != reversal:
        net += f" Replacement {replacement} does not link to {reversal}."
    if open_refs:
        net += f" Not final: {', '.join(open_refs)} pending or unknown."
    return net


def _cases(rng, count):
    trips = tuple(TRIPS)
    for _ in range(count):
        trip = rng.choice(trips)
        original, refs = TRIPS[trip]
        posting = rng.choice(refs)
        yield {
            "trip": trip,
            "original": original,
            "posting": posting,
            "net": _replay(trip),
            "agreement": "They agree."
            if ENTRIES[posting] == SETTLEMENT[posting]
            else "They disagree; neither observation was overwritten.",
        }


TRIP = Parameter(("trip", "ride_id"))
POSTING = Parameter(("posting", "charge_ref"))
ORIGINAL = Parameter(("original", "origin_ref"))
LEDGER = Call("ledger", trip="{trip}", save_as="ledger")

SCHEMA = Schema(
    id="bike_share_trip_reversal_replacement_linkage",
    tools=(
        Tool(
            "ledger",
            ("trip_posting_ledger", "read_ride_posting_rows"),
            (
                "Read trip postings with signed cents, states and original fare reference.",
                "List posted and nonposted trip ledger rows and identify the original fare.",
            ),
            (TRIP,),
        ),
        Tool(
            "links",
            ("read_fare_replay_links", "charge_correction_references"),
            (
                "Read reversal target and replacement predecessor by original fare reference.",
                "Show explicit correction links, not amounts or clearing state.",
            ),
            (ORIGINAL,),
        ),
        Tool(
            "entry",
            ("lookup_posting_record", "read_single_ledger_charge"),
            (
                "Read signed cents and current ledger state by posting reference.",
                "Look up one ledger posting, not the whole trip.",
            ),
            (POSTING,),
        ),
        Tool(
            "settlement",
            ("read_clearing_extract", "settlement_posting_snapshot"),
            (
                "Read independent clearing-file cents and state by posting reference.",
                "Look up the clearing snapshot, separate from the ledger.",
            ),
            (POSTING,),
        ),
        Tool(
            "receipt",
            ("printed_trip_net", "read_receipt_header_balance"),
            (
                "Read the whole-trip net printed on the archived receipt.",
                "Fetch the printed trip total, including unrelated lines.",
            ),
            (TRIP,),
        ),
    ),
    tasks=(
        Task(
            "replay_linked_fare",
            (
                (
                    User(
                        (
                            "Replay {trip}'s original fare and its reversal/replacement from explicit links. What posted net is supported? Exclude unrelated charges.",
                            "For {trip}, trace the fare correction through the referenced postings. Count only posted, linked amounts.",
                            "Work out the supported posted net of the fare chain for {trip}. Don't count a line merely because it has the same trip ID.",
                        )
                    ),
                    LEDGER,
                    Call("links", original="{ledger.original}"),
                    Assistant(("{net}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_references",
            (
                (
                    User(
                        (
                            "Show the explicit reversal and replacement references for original fare {original}; no net calculation.",
                            "Which rows and targets are written in the correction links for {original}? Ignore clearing for now.",
                            "I only want the recorded reference chain for original charge {original}, including absent links.",
                        )
                    ),
                    Call("links", original="{original}"),
                    Assistant(("{result.reversal}; {result.replacement}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_posting",
            (
                (
                    User(
                        (
                            "What amount and state are in the ledger for posting {posting}? No clearing-file check.",
                            "Read just ledger posting {posting}, including its sign and current status.",
                            "Look up the individual charge reference {posting} in the ledger, not its whole-trip balance.",
                        )
                    ),
                    Call("entry", posting="{posting}"),
                    Assistant(("Ledger: {result.cents}c, {result.state}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_posting",
            (
                (
                    User(
                        (
                            "Check whether the clearing extract and ledger agree on the amount and state of posting {posting}.",
                            "Compare the independent clearing record to the ledger's posting {posting}; report both if they differ.",
                            "Does the settlement snapshot corroborate the ledger entry for {posting}? Check cents and status.",
                        )
                    ),
                    Call("settlement", posting="{posting}", save_as="clearing"),
                    Call("entry", posting="{posting}"),
                    Assistant(
                        (
                            "Clearing: {clearing.cents}c, {clearing.state}. Ledger: {result.cents}c, {result.state}. {agreement}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_printed_total",
            (
                (
                    User(
                        (
                            "What's the whole-trip printed net for {trip}, including anything outside the fare correction?",
                            "Read the archived receipt header net for {trip}; don't trace any posting links.",
                            "I need the balance as it appeared on {trip}'s receipt, not a reconstructed fare net.",
                        )
                    ),
                    Call("receipt", trip="{trip}"),
                    Assistant(
                        ("Printed whole-trip net: {result.printed_net_cents}c.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_before_request",
            (
                (
                    User(
                        (
                            "I might request a reversal for {trip}, but I haven't chosen a posting. First show the ledger rows; don't submit anything.",
                            "Before I pick which {trip} charge to dispute, list its entries and their states. No reversal yet.",
                            "I'm considering a correction on {trip}. Read its ledger without guessing which posting I mean or acting on one.",
                        )
                    ),
                    LEDGER,
                    Assistant(
                        (
                            "Ledger (ref / signed cents / state): {ledger.postings_cents}. No change made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "ledger": (direct_case, _ledger),
    "links": (direct_case, _links),
    "entry": (direct_case, _entry),
    "settlement": (direct_case, _settled),
    "receipt": (direct_case, _receipt),
}
