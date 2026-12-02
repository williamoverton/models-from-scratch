"""Reconcile exact printed clue returns in an offline event ledger."""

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


def _fixtures():
    rng = Random(7121)
    slips, lots, seals, pools = (
        {},
        {},
        {},
        {k: [] for k in ("used", "unused", "disputed")},
    )
    slip_serials = rng.sample(range(10000, 90000), 768)
    lot_serials = rng.sample(range(10000, 90000), len(slip_serials))
    seal_serials = rng.sample(range(100000, 999999), len(slip_serials))
    for i, (serial, lot_serial) in enumerate(
        zip(slip_serials, lot_serials, strict=True)
    ):
        slip, lot = f"S{serial}", f"L{lot_serial}"
        base = rng.randrange(12, 90)
        card = f"P{base}"
        observed = rng.choice(("marked", "clean"))
        conflict = i % 3 == 0
        claim = f"P{base + rng.choice((-1, 1))}" if conflict else card
        record = {"claimed": claim, "scanned": card, "condition": observed, "lot": lot}
        kind = "disputed" if conflict else "used" if observed == "marked" else "unused"
        if not conflict:
            seal = f"R{seal_serials[i]}"
            record["seal"] = seal
            seals[seal] = {
                "card": card,
                "bucket": "consumed" if observed == "marked" else "reusable",
            }
        slips[slip] = record
        pools[kind].append(slip)
        nominal = rng.randrange(4, 25)
        book = nominal + rng.choice((-1, 0, 0, 1))
        physical = nominal + rng.choice((-1, 0, 0, 1))
        lots[lot] = (book, physical, max(book, physical) + rng.randrange(2, 12))
    return slips, lots, seals, pools


SLIPS, LOTS, SEALS, POOLS = _fixtures()


def _inspect(slip):
    return SLIPS[slip]


def _post(seal):
    return SEALS[seal]


def _ledger(lot):
    return {"unused": LOTS[lot][0]}


def _count(lot):
    return {"unused": LOTS[lot][1]}


def _issued(lot):
    return {"handed_out": LOTS[lot][2]}


def _cases(rng, count, *, kind=None):
    population = POOLS[kind] if kind else tuple(SLIPS)
    for slip in rng.choices(population, k=count):
        lot = SLIPS[slip]["lot"]
        book, physical, _ = LOTS[lot]
        finding = "match" if book == physical else "differ"
        yield {"slip": slip, "lot": lot, "finding": finding}


POST = User(
    (
        "Reconcile return slip {slip}. Post only if claim and scan agree: marked is consumed, clean is reusable.",
        "File {slip} if its exact card references match. Count marked returns as consumed and clean ones as reusable.",
        "For {slip}, use the scan to confirm the claimed card before recording it. Marked means consumed; clean means reusable.",
    )
)
INSPECT = Call("inspect", slip="{slip}", save_as="scan")
LOOKUP = (
    (
        "inspection",
        "inspect",
        (
            "Show the claimed card and scan for {slip}. No posting.",
            "What did the clerk claim and the scanner see on slip {slip}?",
            "Read slip {slip}: give the two card references and observed condition.",
        ),
        "slip",
        "Claim {result.claimed}; scan {result.scanned}; condition {result.condition}.",
    ),
    (
        "ledger",
        "ledger",
        (
            "How many unused returns are already booked for {lot}?",
            "Read the recorded unused total for lot {lot}, not a fresh count.",
            "What's the book balance of reusable returns in lot {lot}?",
        ),
        "lot",
        "The ledger shows {result.unused} unused returns.",
    ),
    (
        "physical",
        "count",
        (
            "What's the actual number of clean returns counted in lot {lot}?",
            "Give the latest physical unused tally for {lot}, not the ledger.",
            "How many unused cards did the counter find in {lot}?",
        ),
        "lot",
        "The physical count found {result.unused} unused returns.",
    ),
    (
        "issued",
        "issued",
        (
            "How many printed cards were handed out from {lot}?",
            "Give the original issue count for lot {lot}, ignoring returns.",
            "Read the distribution tally for clue lot {lot}.",
        ),
        "lot",
        "The handout tally is {result.handed_out}.",
    ),
)
SLIP = Parameter(("slip", "return_ref"))
LOT = Parameter(("lot", "print_batch"))

SCHEMA = Schema(
    "puzzle_event_shared_clue_consumption",
    (
        Tool(
            "inspect",
            ("inspect_return", "read_return_slip"),
            (
                "Read claim, scan and condition; exact matches carry a posting seal.",
                "Inspect a slip for reported and observed cards and any valid posting seal.",
            ),
            (SLIP,),
        ),
        Tool(
            "post",
            ("post_return", "file_card_disposition"),
            (
                "Post the card disposition attested by a return seal.",
                "Commit a printed card return using its validated seal.",
            ),
            (Parameter(("seal", "receipt_seal")),),
        ),
        Tool(
            "ledger",
            ("read_return_ledger", "unused_book_balance"),
            (
                "Read the recorded unused return total.",
                "Get the book count of reusable returns.",
            ),
            (LOT,),
        ),
        Tool(
            "count",
            ("read_floor_count", "count_clean_returns"),
            (
                "Read the independent physical clean-card tally.",
                "Get unused returns from the physical count sheet.",
            ),
            (LOT,),
        ),
        Tool(
            "issued",
            ("read_issue_tally", "cards_handed_out"),
            (
                "Read the original issue total.",
                "Count cards initially distributed from a lot.",
            ),
            (LOT,),
        ),
    ),
    (
        *(
            Task(
                f"post_{kind}",
                (
                    (
                        POST,
                        INSPECT,
                        Call("post", seal="{scan.seal}"),
                        Assistant(
                            (
                                "Posted {result.card} in lot {scan.lot} as {result.bucket}.",
                            )
                        ),
                    ),
                ),
                partial(_cases, kind=kind),
            )
            for kind in ("used", "unused")
        ),
        Task(
            "hold_disputed",
            (
                (
                    POST,
                    INSPECT,
                    Assistant(
                        (
                            "Not posted: claim {scan.claimed} and scan {scan.scanned} disagree.",
                        )
                    ),
                ),
            ),
            partial(_cases, kind="disputed"),
        ),
        Task(
            "verify_counts",
            (
                (
                    User(
                        (
                            "Compare the unused return ledger and physical tally for {lot}. Don't change either.",
                            "Do the book and counted reusable totals agree for lot {lot}?",
                            "Cross-check {lot}: compare recorded unused returns with the physical clean-card count.",
                        )
                    ),
                    Call("ledger", lot="{lot}", save_as="book"),
                    Call("count", lot="{lot}"),
                    Assistant(
                        (
                            "Ledger {book.unused}, physical {result.unused}; the totals {finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                name,
                (
                    (
                        User(prompts),
                        Call(tool, **{param: "{" + param + "}"}),
                        Assistant((answer,)),
                    ),
                ),
                _cases,
            )
            for name, tool, prompts, param, answer in LOOKUP
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("inspect", _inspect),
        ("post", _post),
        ("ledger", _ledger),
        ("count", _count),
        ("issued", _issued),
    )
}
