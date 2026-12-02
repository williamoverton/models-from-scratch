"""Retire packaging proof references without merging distinct gift-set stock."""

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


_OUTCOMES = (
    "ready",
    "held",
    "same_proof",
    "different_sku",
    "different_bill",
    "scan_disagrees",
)
_ARTWORK = (
    "Ginkgo",
    "Tide chart",
    "Droplet",
    "Swifts",
    "Pine needles",
    "Window grid",
    "Compass rose",
    "Heron",
)
_PENS = ("Reed", "Linework", "Silt", "Plover", "Rook", "Estuary", "Orchard", "Gable")
_EXTRAS = (
    "ink vial",
    "converter",
    "notebook",
    "pen sleeve",
    "two cartridges",
    "blotter",
    "nib cloth",
    "dropper",
)


def _fixtures():
    rng = Random(327101)
    outcomes = list(_OUTCOMES) * 224
    rng.shuffle(outcomes)
    ids = iter(rng.sample(range(0x100000, 0x1000000), len(outcomes) * 10))
    for outcome in outcomes:
        (
            pair,
            sku,
            other_sku,
            stray,
            old_proof,
            new_proof,
            bill,
            other_bill,
            permit,
            receipt,
        ) = (f"{next(ids):06X}" for _ in range(10))
        if outcome == "same_proof":
            new_proof = old_proof
        next_sku = other_sku if outcome == "different_sku" else sku
        next_bill = other_bill if outcome == "different_bill" else bill
        printed_old, printed_new = sku, next_sku
        if outcome == "scan_disagrees":
            if rng.choice((True, False)):
                printed_new = stray
            else:
                printed_old = stray
        scan = {
            "art": rng.choice(_ARTWORK),
            "old_proof": old_proof,
            "new_proof": new_proof,
            "printed_old": printed_old,
            "printed_new": printed_new,
        }
        index = {
            "old_sku": sku,
            "new_sku": next_sku,
            "old_bill": bill,
            "new_bill": next_bill,
        }
        pen = rng.choice(_PENS)
        extras = rng.sample(_EXTRAS, 4)
        bills = {
            bill: {"pen": pen, "extras": ", ".join(extras[:2])},
            other_bill: {"pen": pen, "extras": ", ".join(extras[2:])},
        }
        hold = (
            rng.choice(
                (
                    "outgoing sleeve still approved",
                    "incoming proof not released",
                    "active proof moved",
                    "catalog freeze",
                )
            )
            if outcome == "held"
            else None
        )
        yield pair, (scan, index, bills, hold, permit, receipt, outcome)


_PAIRS = dict(_fixtures())
_BILLS = {
    bill: manifest for row in _PAIRS.values() for bill, manifest in row[2].items()
}
_PERMITS = {row[4]: pair for pair, row in _PAIRS.items()}


def _proofs(pair):
    return _PAIRS[pair][0]


def _assignments(pair):
    return _PAIRS[pair][1]


def _contents(bill):
    return _BILLS[bill]


def _preview(pair, sku, proof):
    scans, index, _, hold, permit, _, _ = _PAIRS[pair]
    if scans["new_proof"] != proof or sku != index["new_sku"]:
        return {"status": "proposal does not match the incoming record"}
    if (scans["printed_old"], scans["printed_new"]) != (
        index["old_sku"],
        index["new_sku"],
    ):
        return {"status": "printed SKUs disagree with assignments"}
    if index["old_sku"] != sku or index["old_bill"] != index["new_bill"]:
        return {"status": "not a packaging-only revision"}
    if scans["old_proof"] == proof:
        return {"status": "same proof"}
    if hold:
        return {"status": "held", "reason": hold}
    return {"status": "eligible", "permit": permit}


def _switch(permit):
    pair = _PERMITS.get(permit)
    if pair is None:
        return {"status": "refused"}
    scans, index, _, _, _, receipt, _ = _PAIRS[pair]
    if _preview(pair, index["new_sku"], scans["new_proof"]).get("permit") != permit:
        return {"status": "refused"}
    return {"active_proof": scans["new_proof"], "receipt": receipt}


def _cases(rng, count, *, outcome=None):
    pool = [
        pair for pair, row in _PAIRS.items() if outcome is None or row[-1] == outcome
    ]
    for pair in rng.sample(pool, count):
        scans, index, _, _, _, _, _ = _PAIRS[pair]
        yield {
            "pair": pair,
            "bill": rng.choice((index["old_bill"], index["new_bill"])),
            "sku": index["new_sku"],
            "proof": scans["new_proof"],
        }


PROOFS = Call("proofs", pair="{pair}", save_as="prints")
ASSIGNMENTS = Call("assignments", pair="{pair}", save_as="index")
SWITCH = User(
    (
        "For proof pair {pair}, activate the incoming proof only if the printed SKUs corroborate the assignments, the SKU and contents bill are unchanged, the proof is new, and preview clears.",
        "Replace the outgoing sleeve reference in {pair} only for a different proof of the same SKU and contents bill. Verify printed codes against the catalog and require an eligible preview.",
        "Review {pair} before switching packaging. Update only the proof pointer if the old and new printed SKUs match their assignments, both assignments share a SKU and bill, and the new proof passes preview.",
    )
)


def _review(outcome):
    steps = (SWITCH, PROOFS, ASSIGNMENTS)
    if outcome == "scan_disagrees":
        reply = "No switch. The old/new printed SKUs are {prints.printed_old}/{prints.printed_new}; the catalog has {index.old_sku}/{index.new_sku}."
    elif outcome == "different_sku":
        reply = "No switch. The printed codes match the catalog and both sleeves use contents bill {index.old_bill}, but the assigned SKU changes from {index.old_sku} to {index.new_sku}."
    elif outcome == "different_bill":
        reply = "No switch. Both sides say SKU {index.old_sku}, but the bills are {index.old_bill} and {index.new_bill}; this isn't a packaging-only revision."
    elif outcome == "same_proof":
        reply = "No switch needed. SKU and bill agree, and both records point to proof {prints.old_proof}."
    else:
        steps += (
            Call(
                "preview",
                pair="{pair}",
                sku="{index.new_sku}",
                proof="{prints.new_proof}",
                save_as="gate",
            ),
        )
        if outcome == "held":
            reply = "Same SKU and contents, different proof, but preview reports {gate.reason}. Nothing changed."
        else:
            steps += (Call("switch", permit="{gate.permit}"),)
            reply = "Activated proof {result.active_proof} for SKU {index.new_sku}; stock identity and contents stayed the same. Receipt {result.receipt}."
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task_id, prompts, call, reply):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), _cases)


PAIR = Parameter(("pair", "sleeve_comparison"))
SCHEMA = Schema(
    id="fountain_pen_catalog_discontinued_packaging_transition",
    offer_all_tools=True,
    tools=(
        Tool(
            "proofs",
            ("scan_sleeve_pair", "read_printed_proofs"),
            (
                "Read old/new sleeve proofs, printed SKUs and shared art.",
                "Read the imprints on the two physical packaging proofs.",
            ),
            (PAIR,),
        ),
        Tool(
            "assignments",
            ("read_sleeve_assignments", "catalog_pack_mapping"),
            (
                "Read the catalog's SKU and contents bill for each sleeve.",
                "Get old and incoming catalog assignments, not printed codes.",
            ),
            (PAIR,),
        ),
        Tool(
            "contents",
            ("read_gift_set_bill", "gift_box_contents"),
            (
                "List the pen and extras for a contents bill.",
                "Read the exact set manifest by bill ID.",
            ),
            (Parameter(("bill", "contents_ref")),),
        ),
        Tool(
            "preview",
            ("preview_proof_switch", "check_sleeve_transition"),
            (
                "Dry-run activating an incoming packaging proof for a SKU.",
                "Check a proposed proof change without updating the catalog.",
            ),
            (
                PAIR,
                Parameter(("sku", "stock_code")),
                Parameter(("proof", "incoming_proof")),
            ),
        ),
        Tool(
            "switch",
            ("activate_sleeve_proof", "apply_packaging_revision"),
            (
                "Change only the proof pointer bound to the permit.",
                "Apply an eligible packaging revision without changing the SKU.",
            ),
            (Parameter(("permit", "change_ticket")),),
        ),
    ),
    tasks=(
        *(_review(outcome) for outcome in _OUTCOMES),
        _read(
            "proofs_only",
            (
                "Read the two physical sleeve proofs in {pair}.",
                "For {pair}, what art and codes are actually printed?",
                "Transcribe the proof references and SKUs printed on {pair}, not the master record.",
            ),
            PROOFS,
            "{prints.art}; outgoing {prints.old_proof} prints SKU {prints.printed_old}, incoming {prints.new_proof} prints {prints.printed_new}.",
        ),
        _read(
            "assignments_only",
            (
                "Which SKU and contents bill is each sleeve in {pair} assigned to?",
                "Read the master assignments for {pair}, not the art or imprints.",
                "Show both catalog mappings for {pair}: old and new SKU and bill.",
            ),
            ASSIGNMENTS,
            "Outgoing: SKU {index.old_sku}, bill {index.old_bill}. Incoming: SKU {index.new_sku}, bill {index.new_bill}.",
        ),
        _read(
            "contents_only",
            (
                "What is actually packed under contents bill {bill}?",
                "List the pen and extras on gift bill {bill}.",
                "Read the exact gift-set manifest {bill}; don't infer contents from the sleeve.",
            ),
            Call("contents", bill="{bill}"),
            "{result.pen} pen; extras: {result.extras}.",
        ),
        _read(
            "preview_only",
            (
                "Preview {pair} switching SKU {sku} to proof {proof}; don't apply it.",
                "Would proof {proof} be eligible for SKU {sku} in sleeve pair {pair}? Dry run only.",
                "Check the proposed sleeve change for {pair}, SKU {sku}, incoming proof {proof}. No edits.",
            ),
            Call("preview", pair="{pair}", sku="{sku}", proof="{proof}"),
            "Preview: {result.status}. Nothing changed.",
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("proofs", _proofs),
        ("assignments", _assignments),
        ("contents", _contents),
        ("preview", _preview),
        ("switch", _switch),
    )
}
