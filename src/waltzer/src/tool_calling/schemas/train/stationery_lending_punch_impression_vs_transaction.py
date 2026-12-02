"""Reconcile physical impressions against ledger rows and a separate checkout stub."""

import random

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


_LANES = ("drawing", "binding", "cutting", "lettering", "measuring")
_ITEMS = (
    "ruler",
    "compass",
    "stapler",
    "scissors",
    "brush",
    "pen",
    "set square",
    "punch",
)


def _cards():
    rng = random.Random(45211)
    for key in rng.sample(range(0x1000, 0x10000), 360):
        lanes = rng.sample(_LANES, 2)
        marks = rng.sample(range(0x100, 0x1000), 2)
        entries = {}
        for lane, number in zip(lanes, marks):
            mark = f"M{number:x}"
            shape = rng.choice(("round", "star", "slot", "triangle"))
            first, second = (f"L{ref:x}" for ref in rng.sample(range(0x100, 0x1000), 2))
            a, b, c = rng.sample(_ITEMS, 3)
            recorded = rng.choice(
                ((), ((first, a),), ((first, a), (first, b)), ((first, a), (second, b)))
            )
            other = ((first, a), (second if (first, b) in recorded else first, b))
            # Ledger and stub are separate observations of the same desk event.
            rows = rng.choice((recorded,) * 5 + (recorded[:1], ((first, c),), other))
            stub = rng.choice((recorded,) * 4 + ((), None, other))
            entries[lane] = mark, shape, rows, stub
        yield f"{key:x}", entries


_CARDS = dict(_cards())


def _physical(card, lane):
    mark, shape, _, _ = _CARDS[card][lane]
    return {"mark": mark, "shape": shape}


def _entry(card, mark):
    return next(entry for entry in _CARDS[card].values() if entry[0] == mark)


def _row_text(rows):
    return ", ".join(f"{loan}/{item}" for loan, item in rows) or "none"


def _ledger(card, mark):
    return {"rows": _row_text(_entry(card, mark)[2])}


def _stub(card, mark):
    rows = _entry(card, mark)[3]
    return {"rows": "unreadable" if rows is None else _row_text(rows)}


def _compare(card, mark):
    _, _, rows, stub = _entry(card, mark)
    if stub is None:
        return {"finding": "unresolved: checkout stub unreadable"}
    if set(rows) != set(stub):
        return {
            "finding": f"conflict: ledger {_row_text(rows)} vs stub {_row_text(stub)}; retain for review"
        }
    if not rows:
        return {"finding": "confirmed extra impression: both records show no checkout"}
    loans = tuple(dict.fromkeys(loan for loan, _ in rows))
    if len(loans) == 1:
        return {
            "finding": f"one corroborated loan {loans[0]} in {len(rows)} ledger row(s)"
        }
    return {
        "finding": f"one impression covers two corroborated loans ({', '.join(loans)})"
    }


def _preview(card, mark):
    _, _, rows, stub = _entry(card, mark)
    if not rows and stub == ():
        return {
            "note": f"Draft only: extra impression {mark}; no loan in ledger or stub"
        }
    return {
        "note": "No exception draft: the records do not establish an extra impression"
    }


def _cases(rng, count):
    cards = tuple(_CARDS)
    for _ in range(count):
        card = rng.choice(cards)
        lane = rng.choice(tuple(_CARDS[card]))
        yield {"card": card, "lane": lane, "mark": _CARDS[card][lane][0]}


_CARD = Parameter(("card", "card_ref"))
_LANE = Parameter(("lane", "card_lane"))
_MARK = Parameter(("mark", "impression_ref"))
_SCAN = Call("physical", card="{card}", lane="{lane}", save_as="scan")


def _read(task, prompts, answer):
    return Task(
        task,
        (
            (
                User(prompts),
                Call(task, card="{card}", mark="{mark}"),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SCHEMA = Schema(
    id="stationery_lending_punch_impression_vs_transaction",
    offer_all_tools=True,
    tools=(
        Tool(
            "physical",
            ("read_punch_lane", "inspect_card_impression"),
            (
                "Read the physical mark in one card lane.",
                "Find a lane's impression and shape.",
            ),
            (_CARD, _LANE),
        ),
        Tool(
            "ledger",
            ("read_loan_rows", "list_impression_transactions"),
            (
                "Read ledger rows keyed to one mark.",
                "List the loan and item on each row for a mark.",
            ),
            (_CARD, _MARK),
        ),
        Tool(
            "stub",
            ("read_checkout_stub", "inspect_counterfoil"),
            (
                "Read loan and item entries from the separate stub.",
                "Look up the counterfoil for a mark.",
            ),
            (_CARD, _MARK),
        ),
        Tool(
            "compare",
            ("reconcile_impression", "check_mark_against_loans"),
            (
                "Compare ledger rows with the independent stub; report conflicts.",
                "Check whether a mark is extra or has corroborated loan rows.",
            ),
            (_CARD, _MARK),
        ),
        Tool(
            "preview",
            ("preview_extra_mark_note", "draft_impression_exception"),
            (
                "Preview a note only for a corroborated extra impression; never save.",
                "Draft an unsaved exception if neither record shows a loan.",
            ),
            (_CARD, _MARK),
        ),
    ),
    tasks=(
        Task(
            "physical",
            (
                (
                    User(
                        (
                            "What shape is punched in the {lane} lane on card {card}?",
                            "Read the impression in card {card}'s {lane} lane, not the register.",
                            "On {card}, identify the actual punch in the {lane} lane.",
                        )
                    ),
                    _SCAN,
                    Assistant(("{scan.mark} is a {scan.shape} impression.",)),
                ),
            ),
            _cases,
        ),
        _read(
            "ledger",
            (
                "List the recorded loan rows for {mark} on {card}, even if the loan spans two lines.",
                "For {card}/{mark}, show ledger lines by loan and item.",
                "Which register entries quote impression {mark} on card {card}? Ledger only.",
            ),
            "Ledger rows: {result.rows}.",
        ),
        _read(
            "stub",
            (
                "What does the independent checkout stub say for {card}/{mark}?",
                "Show the stub's checkout entries, not the ledger, for {mark} on {card}.",
                "Read the paper counterfoil for impression {mark} on card {card}.",
            ),
            "Checkout stub: {result.rows}.",
        ),
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "Reconcile the punch in the {lane} lane on card {card}. Compare both records; don't change either.",
                            "Does card {card}'s {lane} punch have an agreed loan record? Check ledger and stub.",
                            "Check the {lane} impression on {card} against the ledger and counterfoil. Report only.",
                        )
                    ),
                    _SCAN,
                    Call("compare", card="{card}", mark="{scan.mark}"),
                    Assistant(("{scan.mark}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_exception",
            (
                (
                    User(
                        (
                            "For {card}'s {lane} impression, preview an exception only if both records show no checkout. Don't save it.",
                            "Draft, but don't file, an extra-punch note for the {lane} lane of {card} only if corroborated.",
                            "Check the {lane} punch on {card} for an extra-mark note. Preview only, and only if both records agree it's extra.",
                        )
                    ),
                    _SCAN,
                    Call("preview", card="{card}", mark="{scan.mark}"),
                    Assistant(("{result.note}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("physical", _physical),
        ("ledger", _ledger),
        ("stub", _stub),
        ("compare", _compare),
        ("preview", _preview),
    )
}
