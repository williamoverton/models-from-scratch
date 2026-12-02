"""Reconcile a stocktake in pieces using the counted lot's own pack basis."""

from functools import partial
from itertools import product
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
    rng = Random(229283)
    stores = (
        "teaching stock",
        "shop stock",
        "members stock",
        "outreach stock",
        "sample stock",
    )
    items = ("tile blanks", "test rings", "bisque discs", "trim blanks", "sample bars")
    conditions = list(product((False, True), repeat=3)) * 192
    rng.shuffle(conditions)
    refs = iter(rng.sample(range(0x10000, 0x100000), len(conditions) * 3))
    sheets, cards, bases, journal = {}, {}, {}, {}
    universe = {}
    for valid_lot, known_basis, agrees in conditions:
        sheet, lot, receipt = (f"{next(refs):05X}" for _ in range(3))
        store, other_store = rng.sample(stores, 2)
        mark = rng.choice(items)
        packs, loose = rng.randint(1, 23), rng.randint(1, 17)
        size = rng.choice((6, 8, 10, 12, 15, 18, 20, 24))
        total = packs * size + loose
        sheets[sheet] = {"lot": lot, "packs": packs, "loose": loose}
        cards[lot] = {"store": store if valid_lot else other_store, "item": mark}
        bases[lot] = {"pieces_per_pack": size if known_basis else "unrecorded"}
        # A separate journal projection can lag or disagree with the write receipt.
        journal[receipt] = {
            "lot": lot,
            "pieces": total if agrees else total + rng.choice((-2, -1, 1, 2)),
        }
        universe[sheet] = (store, lot, receipt)
    return sheets, cards, bases, journal, universe


_SHEETS, _CARDS, _BASES, _JOURNAL, _STOCKTAKES = _fixtures()


def _sheet(sheet):
    return _SHEETS[sheet]


def _card(lot):
    return _CARDS[lot]


def _basis(lot):
    return _BASES[lot]


def _post(sheet, store, pieces):
    expected_store, lot, receipt = _STOCKTAKES[sheet]
    pack_size = _BASES[lot]["pieces_per_pack"]
    if (
        store != expected_store
        or _CARDS[lot]["store"] != store
        or not isinstance(pack_size, int)
    ):
        return {"status": "refused"}
    row = _SHEETS[sheet]
    if pieces != str(row["packs"] * pack_size + row["loose"]):
        return {"status": "refused"}
    return {"receipt": receipt, "pieces": int(pieces)}


def _journal(receipt):
    return _JOURNAL[receipt]


def _cases(rng, count, *, outcome=None):
    population = []
    for sheet, (store, lot, receipt) in _STOCKTAKES.items():
        row = _SHEETS[sheet]
        basis = _BASES[lot]["pieces_per_pack"]
        pieces = row["packs"] * basis + row["loose"] if isinstance(basis, int) else None
        if _CARDS[lot]["store"] != store:
            route = "wrong_lot"
        elif pieces is None:
            route = "unknown_basis"
        elif _JOURNAL[receipt]["pieces"] != pieces:
            route = "journal_differs"
        else:
            route = "confirmed_count"
        if outcome is None or route == outcome:
            population.append(
                {"sheet": sheet, "store": store, "lot": lot, "pieces": pieces}
            )
    return rng.sample(population, count)


SHEET = Parameter(("sheet", "stocktake_ref"))
LOT = Parameter(("lot", "ceramic_lot"))
STORE = Parameter(("store", "stock_area"))
PIECES = Parameter(("pieces", "piece_total"))
RECEIPT = Parameter(("receipt", "posting_ref"))
READ_SHEET = Call("sheet", sheet="{sheet}", save_as="counted")
READ_CARD = Call("card", lot="{lot}", save_as="card")
READ_BASIS = Call("basis", lot="{lot}", save_as="basis")
POST = User(
    (
        "Post stocktake {sheet} in {store} only if its lot belongs there and has a recorded pack size. Count full packs and loose pieces, then check the journal.",
        "From sheet {sheet}, reconcile counts in pieces for {store}. Post and verify only if the lot is in that area and its own pack conversion is recorded.",
        "Please file the piece total for {sheet} under {store}, but only with the matching lot and its recorded pieces per pack. Check the posted count afterward.",
    )
)


def _post_trace(outcome):
    start = (
        POST,
        READ_SHEET,
        Call("card", lot="{counted.lot}", save_as="card"),
        Call("basis", lot="{counted.lot}", save_as="basis"),
    )
    if outcome == "wrong_lot":
        return (
            *start,
            Assistant(
                (
                    "Lot {counted.lot} is in {card.store}, not {store}. Pieces per pack: {basis.pieces_per_pack}. Nothing posted.",
                )
            ),
        )
    if outcome == "unknown_basis":
        return (
            *start,
            Assistant(
                (
                    "Lot {counted.lot} belongs to {store}, but its pieces per pack are unrecorded. I didn't post a total.",
                )
            ),
        )
    end = (
        *start,
        Call(
            "post",
            sheet="{sheet}",
            store="{store}",
            pieces="{pieces}",
            save_as="posted",
        ),
        Call("journal", receipt="{posted.receipt}", save_as="entry"),
    )
    if outcome == "journal_differs":
        return (
            *end,
            Assistant(
                (
                    "{counted.packs} packs × {basis.pieces_per_pack} plus {counted.loose} loose gave {posted.pieces} pieces. The journal shows {entry.pieces} for {entry.lot}; the posting is not verified.",
                )
            ),
        )
    return (
        *end,
        Assistant(
            (
                "{counted.packs} packs × {basis.pieces_per_pack} plus {counted.loose} loose gave {posted.pieces} pieces. The journal agrees for lot {entry.lot}.",
            )
        ),
    )


SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "card": (direct_case, _card),
    "basis": (direct_case, _basis),
    "post": (direct_case, _post),
    "journal": (direct_case, _journal),
}

SCHEMA = Schema(
    id="ceramics_inventory_count_unit_conversion",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("read_stocktake_sheet", "get_count_tally"),
            (
                "Read the counted lot, full packs and loose pieces.",
                "Find the original package and piece tallies.",
            ),
            (SHEET,),
        ),
        Tool(
            "card",
            ("read_lot_card", "find_count_lot"),
            (
                "Read a lot's item and stock area.",
                "Identify the stock area's lot and material.",
            ),
            (LOT,),
        ),
        Tool(
            "basis",
            ("read_lot_pack_size", "get_pack_basis"),
            (
                "Find the recorded pieces per pack for this lot.",
                "Look up a lot-specific package conversion.",
            ),
            (LOT,),
        ),
        Tool(
            "post",
            ("post_piece_total", "file_stocktake_count"),
            (
                "Record the reconciled piece total for a stocktake and area.",
                "Post the stocktake in individual pieces and return a receipt.",
            ),
            (SHEET, STORE, PIECES),
        ),
        Tool(
            "journal",
            ("read_posted_count", "find_count_journal_entry"),
            (
                "Read the journal count by posting receipt.",
                "Look up the lot and piece count that reached the journal.",
            ),
            (RECEIPT,),
        ),
    ),
    tasks=(
        *(
            Task(outcome, (_post_trace(outcome),), partial(_cases, outcome=outcome))
            for outcome in (
                "wrong_lot",
                "unknown_basis",
                "confirmed_count",
                "journal_differs",
            )
        ),
        Task(
            "source_tally",
            (
                (
                    User(
                        (
                            "Read stocktake sheet {sheet} back as counted, without conversion.",
                            "Which lot and how many full packs and singles are on {sheet}?",
                            "Show the tally on sheet {sheet}. I don't need it posted or converted.",
                        )
                    ),
                    READ_SHEET,
                    Assistant(
                        (
                            "{counted.lot}: {counted.packs} full packs and {counted.loose} loose pieces.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "lot_card",
            (
                (
                    User(
                        (
                            "What's on the inventory card for lot {lot}? I need its stock area and item.",
                            "Which store has lot {lot}, and what does it contain?",
                            "Look up {lot} in the lot directory, not the package-size table.",
                        )
                    ),
                    READ_CARD,
                    Assistant(("Lot {lot} is {card.item} in {card.store}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "package_basis",
            (
                (
                    User(
                        (
                            "What's the recorded pack size for lot {lot}?",
                            "How many pieces per pack are on file for {lot}? Don't use another lot's size.",
                            "Read just the package conversion for {lot}; don't post any count.",
                        )
                    ),
                    READ_BASIS,
                    Assistant(
                        ("Pieces per full pack for {lot}: {basis.pieces_per_pack}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
