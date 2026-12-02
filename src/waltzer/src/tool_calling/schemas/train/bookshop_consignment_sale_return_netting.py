"""Net bookshop returns only against exact sales and the applicable cutoff."""

from datetime import date
from functools import partial
from random import Random
from typing import NamedTuple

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


class _Return(NamedTuple):
    receipt: str
    sale: str | None
    ledger: str
    draft: str
    similar_sale: str
    title: str
    received: str
    sold: str
    cutoff: str
    quantity: int
    sale_units: int
    credit: int
    route: str
    amount: int
    stored: int


def _records():
    rng = Random(200481)
    titles = (
        "Ash Orchard",
        "Tin Harbors",
        "A Map of Rain",
        "The Glass Mile",
        "Northbound Ink",
    )
    refs = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0xFFFFF), 6_000))
    exact_links = [False, True] * 600
    rng.shuffle(exact_links)
    cutoffs = rng.sample(range(738_000, 740_000), len(exact_links))
    for exact, cutoff in zip(exact_links, cutoffs):
        receipt, line, ledger, draft, similar = (next(refs) for _ in range(5))
        title = rng.choice(titles)
        received = cutoff + rng.randrange(1, 13)
        sold = cutoff + rng.randrange(-14, received - cutoff)
        quantity = rng.randrange(1, 5)
        units = quantity + rng.randrange(5)
        credit = rng.randrange(350, 2600, 25)
        route = "closed adjustment" if sold <= cutoff else "current netting"
        amount = -(credit * quantity)
        stored = amount + rng.choice((0, 0, 0, -credit, credit))
        dates = tuple(
            date.fromordinal(day).isoformat() for day in (received, sold, cutoff)
        )
        yield _Return(
            receipt,
            line if exact else None,
            ledger,
            draft,
            similar,
            title,
            *dates,
            quantity,
            units,
            credit,
            route,
            amount,
            stored,
        )


_ROWS = {row.receipt: row for row in _records()}
_LEDGERS = {row.ledger: row.cutoff for row in _ROWS.values()}
_DRAFTS = {
    row.draft: (row.route, row.stored) for row in _ROWS.values() if row.sale is not None
}


def _intake(receipt):
    row = _ROWS[receipt]
    return {"title": row.title, "units": row.quantity, "received": row.received}


def _links(receipt):
    row = _ROWS[receipt]
    if row.sale is None:
        return {
            "exact": None,
            "similar_sale": row.similar_sale,
            "title": row.title,
            "return_units": row.quantity,
        }
    return {
        "exact": row.sale,
        "ledger": row.ledger,
        "sold": row.sold,
        "sale_units": row.sale_units,
        "credit_per_unit_cents": row.credit,
        "return_units": row.quantity,
    }


def _cutoff(ledger):
    return {"closed_through": _LEDGERS[ledger]}


def _stage(receipt, sale, route, cents):
    row = _ROWS[receipt]
    if (sale, route, cents) != (row.sale, row.route, str(row.amount)):
        return {"status": "rejected"}
    return {"draft": row.draft, "route": route, "cents": int(cents)}


def _stored(draft):
    route, cents = _DRAFTS[draft]
    return {"route": route, "cents": cents}


def _cases(rng, count, *, exact=None):
    eligible = [
        row
        for row in _ROWS.values()
        if exact is None or (row.sale is not None) == exact
    ]
    for row in rng.sample(eligible, count):
        link_summary = (
            f"Exact sale: {row.sale}."
            if row.sale
            else f"No exact link; {row.similar_sale} is only a same-title candidate."
        )
        comparison = (
            "matches the draft response"
            if row.amount == row.stored
            else "differs from the draft response"
        )
        yield {
            "receipt": row.receipt,
            "ledger": row.ledger,
            "route": row.route,
            "cents": str(row.amount),
            "link_summary": link_summary,
            "comparison": comparison,
        }


DRAFT = User(
    (
        "For return {receipt}, prepare an offline settlement draft only if exactly linked. Use the cutoff to route it, then compare the saved draft with the creation response. Don't post anything.",
        "Draft the credit for {receipt} only against its exact sale. Separate closed-period adjustments from current netting. Check the stored draft against what creation reported; no posting.",
        "Can you stage, not post, return {receipt}? Require the exact sale and settlement cutoff. If staged, read it back and report any discrepancy.",
    )
)
CLASSIFY = User(
    (
        "Classify return {receipt} using its exact sale and closing cutoff. Give the signed credit in cents, but don't draft it.",
        "Does {receipt} belong in current netting or a closed-period adjustment? Use the exact sale and report the credit without staging.",
        "For {receipt}, read the sale link and determine the return treatment and credit if possible. Read-only.",
    )
)
LINK = Call("links", receipt="{receipt}", save_as="link")
CUTOFF = Call("cutoff", ledger="{link.ledger}", save_as="close")
NO_LINK = Assistant(
    (
        "No exact sale is linked to {receipt}. The same-title candidate {link.similar_sale} doesn't establish a sale match. No credit draft was prepared.",
    )
)
REPORT = Assistant(
    (
        "Sale {link.exact} was on {link.sold}; the ledger is closed through {close.closed_through}. {link.return_units} returned × {link.credit_per_unit_cents} cents: {cents} cents, {route}. No draft.",
    )
)
STAGE = Call(
    "stage",
    receipt="{receipt}",
    sale="{link.exact}",
    route="{route}",
    cents="{cents}",
    save_as="written",
)
STORED = Call("stored", draft="{written.draft}", save_as="saved")

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "links": (direct_case, _links),
    "cutoff": (direct_case, _cutoff),
    "stage": (direct_case, _stage),
    "stored": (direct_case, _stored),
}

RECEIPT = Parameter(("receipt", "return_receipt"))
LEDGER = Parameter(("ledger", "settlement_ledger"))
SCHEMA = Schema(
    id="bookshop_consignment_sale_return_netting",
    offer_all_tools=True,
    tools=(
        Tool(
            "intake",
            ("read_return_intake", "return_receipt_details"),
            (
                "Read received title, day and quantity.",
                "Get physical intake for a return receipt.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "links",
            ("read_return_sale_link", "trace_sale_receipt"),
            (
                "Read the exact sale link, pricing and ledger, or a non-link candidate.",
                "Find sale evidence attached to a return.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "cutoff",
            ("read_closed_through", "settlement_cutoff"),
            (
                "Read the inclusive closed-through day.",
                "Get a ledger's last closed day.",
            ),
            (LEDGER,),
        ),
        Tool(
            "stage",
            ("stage_return_credit", "draft_consignment_credit"),
            (
                "Draft a negative credit in cents for an exact sale: closed adjustment or current netting.",
                "Stage an unposted, negative return amount with route closed adjustment or current netting.",
            ),
            (
                RECEIPT,
                Parameter(("sale", "exact_sale")),
                Parameter(("route", "treatment")),
                Parameter(("cents", "signed_credit")),
            ),
        ),
        Tool(
            "stored",
            ("read_saved_return_draft", "get_staged_credit"),
            (
                "Read the saved draft from the staging store.",
                "Inspect a credit draft using its creation reference.",
            ),
            (Parameter(("draft", "staging_ref")),),
        ),
    ),
    tasks=(
        Task(
            "draft_exact",
            (
                (
                    DRAFT,
                    LINK,
                    CUTOFF,
                    STAGE,
                    STORED,
                    Assistant(
                        (
                            "Sale {link.exact} on {link.sold}, ledger closed through {close.closed_through}. Draft {written.draft} reported {written.route}, {written.cents} cents; the stored {saved.route} entry is {saved.cents} cents and {comparison}. Nothing posted.",
                        )
                    ),
                ),
            ),
            partial(_cases, exact=True),
        ),
        Task("draft_unlinked", ((DRAFT, LINK, NO_LINK),), partial(_cases, exact=False)),
        Task(
            "classify_exact",
            ((CLASSIFY, LINK, CUTOFF, REPORT),),
            partial(_cases, exact=True),
        ),
        Task(
            "classify_unlinked",
            ((CLASSIFY, LINK, NO_LINK),),
            partial(_cases, exact=False),
        ),
        Task(
            "check_link",
            (
                (
                    User(
                        (
                            "Is there an exact sale attached to {receipt}? Show only link evidence.",
                            "Read the sale cross-reference on return {receipt}; no accounting decision.",
                            "Look up {receipt}'s exact sale ID, if one is on record.",
                        )
                    ),
                    LINK,
                    Assistant(("{link_summary}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_intake",
            (
                (
                    User(
                        (
                            "What arrived on return {receipt}, and when?",
                            "Show the physical receipt {receipt}: title, day and units.",
                            "Read intake for {receipt}. I don't need sales data.",
                        )
                    ),
                    Call("intake", receipt="{receipt}"),
                    Assistant(
                        (
                            "{result.title}: {result.units} received on {result.received}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_cutoff",
            (
                (
                    User(
                        (
                            "How far is settlement ledger {ledger} closed?",
                            "Read the inclusive closing day for {ledger}.",
                            "What's the last closed day on {ledger}? Don't open a return.",
                        )
                    ),
                    Call("cutoff", ledger="{ledger}"),
                    Assistant(
                        (
                            "Ledger {ledger} is closed through {result.closed_through}, inclusive.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
