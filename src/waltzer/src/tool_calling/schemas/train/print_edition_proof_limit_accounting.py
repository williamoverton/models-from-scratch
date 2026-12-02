"""Count physical impression identifiers once and reconcile separate proof designations."""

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


OUTCOMES = (
    "filed",
    "index_differs",
    "incomplete",
    "unsigned",
    "over_limit",
    "dangling_proof",
)


def _counts(inventory, designations):
    return len(set(inventory)), len(set(designations))


def _fixtures():
    rng = Random(87055)
    size = 192
    ids = rng.sample(range(0x100000, 0x1000000), size * len(OUTCOMES))
    slips = rng.sample(range(0x100000, 0x1000000), len(ids))
    rows = {}
    pools = {key: [] for key in OUTCOMES}
    index = {}
    for outcome in OUTCOMES:
        for _ in range(size):
            edition = f"ED-{ids.pop():06X}"
            receipt = f"{slips.pop():06X}"
            cap = rng.randint(1, 4)
            nproof = (
                cap + rng.randint(1, 2)
                if outcome == "over_limit"
                else rng.randint(1, cap)
            )
            codes = [
                f"I{n}"
                for n in rng.sample(range(10, 100), nproof + rng.randint(2, 4) + 1)
            ]
            known, other = codes[:-1], codes[-1]
            proof = rng.sample(known, nproof)
            if outcome == "dangling_proof":
                proof[-1] = other
            inventory = known + rng.choices(known, k=rng.randint(1, 3))
            designations = proof + rng.choices(proof, k=rng.randint(0, 2))
            rng.shuffle(inventory)
            rng.shuffle(designations)
            rows[edition] = (
                inventory,
                designations,
                cap,
                outcome != "incomplete",
                outcome != "unsigned",
                receipt,
            )
            if outcome in ("filed", "index_differs"):
                impressions, proofs = _counts(inventory, designations)
                if outcome == "index_differs":
                    if rng.choice((False, True)):
                        impressions += 1
                    else:
                        proofs -= 1
                index[receipt] = {"impressions": impressions, "proofs": proofs}
            pools[outcome].append(edition)
    return rows, pools, index


ROWS, POOLS, INDEX = _fixtures()


def _inventory(edition):
    impressions, _, _, complete, _, _ = ROWS[edition]
    return {
        "coverage": "complete" if complete else "partial",
        "entries": " ".join(impressions),
    }


def _proof_log(edition):
    return {"designations": " ".join(ROWS[edition][1])}


def _limit(edition):
    _, _, cap, _, signed, _ = ROWS[edition]
    return {"proof_maximum": cap, "approved": signed}


def _file(edition, impressions, proofs):
    inventory, designations, cap, complete, signed, receipt = ROWS[edition]
    total, count = _counts(inventory, designations)
    if (
        complete
        and signed
        and set(designations) <= set(inventory)
        and count <= cap
        and (impressions, proofs) == (str(total), str(count))
    ):
        return {"receipt": receipt}
    return {"status": "not filed"}


def _index(receipt):
    return INDEX.get(receipt, {"status": "receipt not indexed"})


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for edition in rng.sample(pool, count):
        inventory, designations, _, _, _, _ = ROWS[edition]
        total, proofs = _counts(inventory, designations)
        missing = next(iter(set(designations) - set(inventory)), "")
        yield {
            "edition": edition,
            "total": str(total),
            "proofs": str(proofs),
            "missing": missing,
        }


RECONCILE = User(
    (
        "Count distinct impressions and designated proofs for {edition}. File both totals only if the inventory is complete, every proof links to it, and the signed cap permits the count. Verify any filing.",
        "Reconcile {edition}'s impression and proof counts. If the full register covers every designation and the approved proof limit is met, post the totals and check the index.",
        "For {edition}, deduplicate impression IDs and proof IDs separately. File and verify only with complete matched records and a signed cap that isn't exceeded.",
    )
)
INVENTORY = Call("inventory", edition="{edition}", save_as="register")
PROOFS = Call("proof_log", edition="{edition}", save_as="designations")
LIMIT = Call("limit", edition="{edition}", save_as="agreement")
REPLIES = {
    "filed": "{total} distinct impressions, including {proofs} designated proofs (cap {agreement.proof_maximum}). The index confirms both totals.",
    "index_differs": "The source counts are {total} impressions and {proofs} proofs. The index for {filing.receipt} shows {readback.impressions} and {readback.proofs}; the filing isn't verified.",
    "incomplete": "The inventory is partial. Its {total} distinct IDs are not an edition total, so I did not file counts.",
    "unsigned": "I count {total} distinct impressions and {proofs} designated proofs, but the cap is not approved. No filing.",
    "over_limit": "{total} distinct impressions include {proofs} designated proofs, over the approved cap of {agreement.proof_maximum}. No filing.",
    "dangling_proof": "Proof designation {missing} has no impression in the complete register. I did not file the counts.",
}


def _review(outcome):
    steps = (RECONCILE, INVENTORY, PROOFS, LIMIT)
    if outcome in ("filed", "index_differs"):
        steps += (
            Call(
                "file",
                edition="{edition}",
                impressions="{total}",
                proofs="{proofs}",
                save_as="filing",
            ),
            Call("index", receipt="{filing.receipt}", save_as="readback"),
        )
    return Task(
        outcome,
        ((*steps, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(name, prompts, call, reply):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), _cases)


EDITION = Parameter(("edition", "edition_ref"))
SCHEMA = Schema(
    "print_edition_proof_limit_accounting",
    (
        Tool(
            "inventory",
            ("read_impression_inventory", "list_impression_entries"),
            (
                "List impression IDs and inventory coverage.",
                "Read the inventory, including duplicate references.",
            ),
            (EDITION,),
        ),
        Tool(
            "proof_log",
            ("read_proof_designations", "list_proof_references"),
            (
                "List IDs designated as proofs.",
                "Read impression references from the proof log.",
            ),
            (EDITION,),
        ),
        Tool(
            "limit",
            ("read_proof_limit", "lookup_proof_agreement"),
            (
                "Read the proof maximum and its approval.",
                "Retrieve the cap from the edition agreement.",
            ),
            (EDITION,),
        ),
        Tool(
            "file",
            ("file_edition_tally", "post_impression_accounting"),
            (
                "Post distinct impression and proof totals.",
                "File both reconciled counts and return a posting receipt.",
            ),
            (
                EDITION,
                Parameter(("impressions", "impression_count")),
                Parameter(("proofs", "proof_count")),
            ),
        ),
        Tool(
            "index",
            ("read_tally_index", "lookup_filed_counts"),
            (
                "Read the separate tally index by receipt.",
                "Retrieve indexed counts for a filing receipt.",
            ),
            (Parameter(("receipt", "posting_ref")),),
        ),
    ),
    (
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "inventory_only",
            (
                "For {edition}, show the raw impression inventory entries and whether it's complete.",
                "List the inventory entries for {edition}; don't deduplicate them.",
                "Read {edition}'s impression register, including coverage and repeated entries.",
            ),
            INVENTORY,
            "Coverage: {register.coverage}. Entries: {register.entries}.",
        ),
        _lookup(
            "designations_only",
            (
                "Which impression IDs are named in the proof log for {edition}?",
                "Show the recorded proof references for {edition}, without filing a tally.",
                "Just read {edition}'s proof designations in their recorded order.",
            ),
            PROOFS,
            "Proof designations: {designations.designations}.",
        ),
        _lookup(
            "limit_only",
            (
                "What's the agreed proof cap for {edition}, and is it approved?",
                "Read the maximum proof allowance in {edition}'s agreement.",
                "Look up {edition}'s proof cap and its approval status; don't count the stock.",
            ),
            LIMIT,
            "Proof maximum: {agreement.proof_maximum}. Approved: {agreement.approved}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "inventory": (direct_case, _inventory),
    "proof_log": (direct_case, _proof_log),
    "limit": (direct_case, _limit),
    "file": (direct_case, _file),
    "index": (direct_case, _index),
}
