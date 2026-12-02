"""Attribute units from an offline library pool without counting commitments twice."""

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

PIECES = ("blue cube", "oak disc", "silver coin", "green pawn", "red gem", "white ring")
BRANCHES = (
    "matched",
    "drift",
    "count",
    "committed",
    "incomplete_ledger",
    "kind",
    "shortfall",
)


def _fixtures():
    rng = Random(91427)
    records, receipts = {}, {}
    pools = {branch: [] for branch in BRANCHES}
    codes = rng.sample(range(10000, 99999), 256 * len(BRANCHES))
    proof_codes = iter(rng.sample(range(0x100000, 0x1000000), 512))
    for code, branch in zip(codes, BRANCHES * 256, strict=True):
        ticket = f"CP-{code}"
        piece, other = rng.sample(PIECES, 2)
        qty = rng.randint(2, 6)
        shortfall = qty + rng.randint(0, 3)
        held, assigned = rng.randint(1, 3), rng.randint(1, 4)
        counted = qty + held + assigned + rng.randint(0, 3)
        if branch == "count":
            counted, held, assigned = qty - 1, 0, 0
        if branch == "committed":
            counted = held + assigned + qty - 1
        if branch == "shortfall":
            shortfall = qty - 1
        receipt = None
        if branch in ("matched", "drift"):
            receipt = f"{next(proof_codes):06x}"
            # The posting journal is a separate observation from the write acknowledgement.
            receipts[receipt] = qty if branch == "matched" else qty - 1
        records[ticket] = (
            piece,
            qty,
            other if branch == "kind" else piece,
            shortfall,
            counted,
            held,
            assigned,
            branch != "incomplete_ledger",
            receipt,
        )
        pools[branch].append(ticket)
    return records, pools, receipts


RECORDS, POOLS, JOURNAL = _fixtures()


def _count(ticket):
    piece, _, _, _, counted, *_ = RECORDS[ticket]
    return {"piece": piece, "counted": counted}


def _claims(ticket):
    _, _, _, _, _, held, assigned, complete, _ = RECORDS[ticket]
    return {
        "held": held,
        "assigned": assigned,
        "ledger": "complete" if complete else "partial",
    }


def _demand(ticket):
    _, _, piece, shortfall, *_ = RECORDS[ticket]
    return {"needed_piece": piece, "shortfall": shortfall}


def _attribute(ticket, units):
    piece, qty, needed, shortfall, counted, held, assigned, complete, receipt = RECORDS[
        ticket
    ]
    if (
        units != str(qty)
        or not receipt
        or not complete
        or piece != needed
        or not 0 < qty <= min(shortfall, counted - held - assigned)
    ):
        return {"status": "not recorded"}
    return {"receipt": receipt, "accepted": qty}


def _posting(receipt):
    return {"posted": JOURNAL[receipt]}


def _cases(rng, count, *, branch=None):
    for ticket in rng.sample(POOLS[branch] if branch else tuple(RECORDS), count):
        piece, qty, *_ = RECORDS[ticket]
        yield {"ticket": ticket, "piece": piece, "qty": qty}


REQUEST = User(
    (
        "For {ticket}, attribute {qty} of the {piece} to the requesting copy only if it needs them and they're free. Check the posting if recorded.",
        "Can you record {qty} × {piece} for {ticket}? Respect the copy shortfall and existing claims, then confirm any write against the journal.",
        "On {ticket}, reconcile the need, count and commitments for {qty} × {piece}; if safe, record and verify the attribution.",
    )
)
DEMAND = Call("demand", save_as="need", ticket="{ticket}")
COUNT = Call("count", save_as="stock", ticket="{ticket}")
CLAIMS = Call("claims", save_as="claims", ticket="{ticket}")
FAILURES = {
    "kind": (
        (DEMAND,),
        "Not recorded: the copy needs {need.needed_piece}, not {piece}.",
    ),
    "shortfall": (
        (DEMAND,),
        "Not recorded: the shortfall is only {need.shortfall}, below the requested {qty}.",
    ),
    "count": (
        (DEMAND, COUNT),
        "Not recorded: only {stock.counted} were counted, below {qty} even before claims.",
    ),
    "committed": (
        (DEMAND, COUNT, CLAIMS),
        "Not recorded: {claims.held} held and {claims.assigned} assigned from {stock.counted} leave fewer than {qty} free.",
    ),
    "incomplete_ledger": (
        (DEMAND, COUNT, CLAIMS),
        "Not recorded: the claims ledger is {claims.ledger}, so the free quantity isn't established.",
    ),
}


def _workflow(branch):
    if branch in FAILURES:
        calls, reply = FAILURES[branch]
    else:
        calls = (
            DEMAND,
            COUNT,
            CLAIMS,
            Call("attribute", save_as="write", ticket="{ticket}", units="{qty}"),
            Call("posting", save_as="journal", receipt="{write.receipt}"),
        )
        reply = (
            "Receipt {write.receipt}: the journal confirms {journal.posted} attributed."
            if branch == "matched"
            else "Receipt {write.receipt} acknowledged {write.accepted}, but the journal shows {journal.posted}; attribution is not verified."
        )
    return Task(
        branch,
        ((REQUEST, *calls, Assistant((reply,))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, reply):
    return Task(
        f"lookup_{tool}",
        ((User(prompts), Call(tool, ticket="{ticket}"), Assistant((reply,))),),
        _cases,
    )


TICKET = Parameter(("ticket", "pool_case"))
SCHEMA = Schema(
    "board_game_library_component_pool_attribution",
    (
        Tool(
            "demand",
            ("copy_shortfall", "read_component_need"),
            (
                "Read the recipient copy's missing component and quantity.",
                "Look up what the copy still needs.",
            ),
            (TICKET,),
        ),
        Tool(
            "count",
            ("pool_count", "read_tally"),
            (
                "Read the gross count before commitments.",
                "Get the recorded shared-pool tally.",
            ),
            (TICKET,),
        ),
        Tool(
            "claims",
            ("pool_claims", "read_commitments"),
            (
                "Read held and assigned totals and ledger coverage.",
                "List pool commitments and whether the ledger is complete.",
            ),
            (TICKET,),
        ),
        Tool(
            "attribute",
            ("record_attribution", "assign_pool_units"),
            (
                "Record units against the case's recipient copy.",
                "Write a component attribution in the ledger.",
            ),
            (TICKET, Parameter(("units", "quantity"))),
        ),
        Tool(
            "posting",
            ("posted_attribution", "read_pool_journal"),
            (
                "Read the posted quantity by receipt.",
                "Check the independent attribution journal.",
            ),
            (Parameter(("receipt", "write_ref")),),
        ),
    ),
    (
        *(_workflow(branch) for branch in BRANCHES),
        _lookup(
            "demand",
            (
                "What does the copy still need on {ticket}?",
                "Read the shortage on {ticket}; don't assign anything.",
                "On {ticket}, give me the recipient's missing piece and quantity.",
            ),
            "The copy needs {result.shortfall} × {result.needed_piece}.",
        ),
        _lookup(
            "count",
            (
                "What gross count was logged for {ticket}?",
                "Read just the pool tally on {ticket}, before claims.",
                "For {ticket}, what piece and quantity were counted in the pool?",
            ),
            "The gross count was {result.counted} × {result.piece}.",
        ),
        _lookup(
            "claims",
            (
                "How much is already committed on {ticket}?",
                "Give me the held and assigned counts on {ticket} only.",
                "Read the existing claims against {ticket}; no new attribution.",
            ),
            "Logged: {result.held} held and {result.assigned} assigned. Ledger: {result.ledger}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "demand": (direct_case, _demand),
    "count": (direct_case, _count),
    "claims": (direct_case, _claims),
    "attribute": (direct_case, _attribute),
    "posting": (direct_case, _posting),
}
