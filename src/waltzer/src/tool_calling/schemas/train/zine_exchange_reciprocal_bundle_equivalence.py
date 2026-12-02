"""Count distinct fulfilled title slots on each side of a fictional swap."""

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


OUTCOMES = ("west_gap", "east_gap", "west_swap", "east_swap", "held", "scan_gap")
TITLES = (
    "Tern",
    "Loom",
    "Flint",
    "Cairn",
    "Pith",
    "Kelp",
    "Spool",
    "Loam",
    "Mica",
    "Brine",
    "Fable",
    "Moss",
)
SIDES = ("west", "east")


def _files():
    rng = Random(24155)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(OUTCOMES) * 240 * 5))
    for outcome in OUTCOMES:
        for _ in range(240):
            exchange, terms, bundles, permits, hold = (
                f"{ref:06x}" for ref in (next(refs) for _ in range(5))
            )
            titles = rng.sample(TITLES, 10)
            required, offers, approved, observed, slots = {}, {}, {}, {}, {}
            drift = rng.choice(SIDES) if outcome == "scan_gap" else None
            for side, pair in zip(SIDES, (titles[:5], titles[5:])):
                first, slot, third, alternate, extra = pair
                direct = [first, third] if rng.choice((True, False)) else [first]
                required[side] = [*direct, slot]
                rng.shuffle(required[side])
                slots[side] = slot
                offered = direct.copy()
                if outcome == f"{side}_swap" or (
                    outcome != f"{side}_gap" and rng.choice((True, False))
                ):
                    offered.append(alternate)
                elif outcome != f"{side}_gap":
                    offered.append(slot)
                offers[side] = [*offered, rng.choice(offered), extra]
                rng.shuffle(offers[side])
                approved[side] = (
                    alternate,
                    extra if outcome == f"{side}_swap" else slot,
                )
                # The packing scan is an independent list and can miss a title.
                scanned = set(offered)
                if side == drift:
                    scanned.remove(rng.choice(offered))
                observed[side] = len(scanned)
            yield (
                exchange,
                (
                    outcome,
                    terms,
                    bundles,
                    permits,
                    hold,
                    required,
                    offers,
                    approved,
                    observed,
                    slots,
                ),
            )


FILES = dict(_files())
SCANS = {file[4]: file[8] for file in FILES.values()}


def _terms(exchange):
    _, ref, _, _, _, required, *_ = FILES[exchange]
    return {"ref": ref, **{side: ", ".join(required[side]) for side in SIDES}}


def _offers(exchange):
    _, _, ref, _, _, _, offers, *_ = FILES[exchange]
    return {"ref": ref, **{side: ", ".join(offers[side]) for side in SIDES}}


def _permits(exchange):
    _, _, _, ref, _, _, _, approved, *_ = FILES[exchange]
    return {"ref": ref, **{side: " for ".join(approved[side]) for side in SIDES}}


def _counts(file):
    _, _, _, _, _, required, offers, approved, *_ = file
    counts = {}
    for side in SIDES:
        offered = set(offers[side])
        fulfilled = offered.intersection(required[side])
        alternate, original = approved[side]
        if alternate in offered and original in required[side]:
            fulfilled.add(original)
        counts[side] = len(fulfilled)
    return counts


def _hold(exchange, terms_ref, bundles_ref, permits_ref):
    file = FILES[exchange]
    _, terms, bundles, permits, hold, required, *_ = file
    counts = _counts(file)
    if (terms_ref, bundles_ref, permits_ref) != (terms, bundles, permits) or any(
        counts[side] != len(required[side]) for side in SIDES
    ):
        return {"status": "not held"}
    return {"hold": hold, **counts}


def _scan(hold_ref):
    return SCANS[hold_ref]


def _cases(rng, count, *, outcome=None):
    pool = [
        exchange
        for exchange, file in FILES.items()
        if outcome is None or file[0] == outcome
    ]
    for exchange in rng.sample(pool, count):
        file = FILES[exchange]
        counts = _counts(file)
        yield {
            "exchange": exchange,
            "west_count": counts["west"],
            "east_count": counts["east"],
            "west_missing": file[9]["west"],
            "east_missing": file[9]["east"],
        }


EXCHANGE = Parameter(("exchange", "swap_ref"))
TERMS = Call("terms", exchange="{exchange}", save_as="terms")
OFFERS = Call("offers", exchange="{exchange}", save_as="bundles")
PERMITS = Call("permits", exchange="{exchange}", save_as="permits")
PAIR = User(
    (
        "Hold swap {exchange} only if both sides cover every required title. Count repeats once and honor substitutions only on the authorized side and slot. Compare any hold to the packing scan.",
        "For {exchange}, reserve the paired bundles if each has all distinct required titles or permitted replacements for its side. Verify a reservation against both packing counts.",
        "Hold {exchange} only when the west and east title obligations both clear. Extras and duplicates can't fill a slot; check each replacement against its side's approval. Compare the hold with the scan.",
    )
)


def _conditional(outcome):
    trace = (PAIR, TERMS, OFFERS, PERMITS)
    if outcome in ("held", "scan_gap"):
        trace += (
            Call(
                "hold",
                exchange="{exchange}",
                terms_ref="{terms.ref}",
                bundles_ref="{bundles.ref}",
                permits_ref="{permits.ref}",
                save_as="hold",
            ),
            Call("scan", hold_ref="{hold.hold}", save_as="scan"),
        )
        reply = (
            "Hold {hold.hold} records west {hold.west}, east {hold.east}. The scan agrees on both."
            if outcome == "held"
            else "Hold {hold.hold}: west/east {hold.west}/{hold.east}. Scan: {scan.west}/{scan.east}. The hold is recorded but the counts do not verify."
        )
    else:
        side, gate = outcome.split("_")
        detail = (
            f"The {side} bundle supplies no allowed title for {{{side}_missing}}."
            if gate == "gap"
            else f"{{permits.{side}}} is approved on {side}; that cannot fill {{{side}_missing}}."
        )
        reply = (
            "West covers {west_count}; east covers {east_count}. "
            + detail
            + " No hold."
        )
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="zine_exchange_reciprocal_bundle_equivalence",
    offer_all_tools=True,
    tools=(
        Tool(
            "terms",
            ("read_required_titles", "get_exchange_terms"),
            (
                "Read required titles separately for each side.",
                "List west and east title obligations.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "offers",
            ("read_offered_bundles", "get_bundle_manifests"),
            (
                "Read both offered bundles, including duplicate copies.",
                "List the actual titles each side offers.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "permits",
            ("read_substitute_permits", "get_title_waivers"),
            (
                "Read replacement-for-required mappings separately by side.",
                "Fetch which substitute and title slot each side approved.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "hold",
            ("hold_paired_zines", "reserve_exchange_bundles"),
            (
                "Hold only a fully covered pair with terms, offer and permit refs.",
                "Reserve both sides using the required, offered and substitution snapshots.",
            ),
            (
                EXCHANGE,
                Parameter(("terms_ref", "required_ref")),
                Parameter(("bundles_ref", "offer_ref")),
                Parameter(("permits_ref", "waiver_ref")),
            ),
        ),
        Tool(
            "scan",
            ("read_hold_pack_scan", "get_packer_counts"),
            (
                "Read independent packed title-slot counts by hold ref.",
                "Fetch the packing scan counts for west and east.",
            ),
            (Parameter(("hold_ref", "reservation")),),
        ),
    ),
    tasks=(
        *(_conditional(outcome) for outcome in OUTCOMES),
        Task(
            "terms_only",
            (
                (
                    User(
                        (
                            "Which titles are required on each side of {exchange}? Just the agreement.",
                            "Read the west and east obligations for {exchange}. Don't reserve anything.",
                            "For {exchange}, list the contractual titles per side, not what's been offered.",
                        )
                    ),
                    TERMS,
                    Assistant(
                        ("West requires {terms.west}; east requires {terms.east}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "offers_only",
            (
                (
                    User(
                        (
                            "List both physical offers for {exchange}, including repeats; no hold.",
                            "What did west and east actually put in {exchange}'s bundles? Don't check requirements.",
                            "Read the offered title lists for {exchange} without deduping or changing them.",
                        )
                    ),
                    OFFERS,
                    Assistant(
                        ("West offered {bundles.west}; east offered {bundles.east}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "permits_only",
            (
                (
                    User(
                        (
                            "What title substitutions are signed off on each side of {exchange}? Don't apply them.",
                            "Read the waiver mappings for {exchange}; which replacement is approved for what on each side?",
                            "For {exchange}, check west and east approvals only, not the offered copies.",
                        )
                    ),
                    PERMITS,
                    Assistant(
                        ("West approved {permits.west}; east approved {permits.east}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("terms", _terms),
        ("offers", _offers),
        ("permits", _permits),
        ("hold", _hold),
        ("scan", _scan),
    )
}
