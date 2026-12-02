"""Pair ticket, drawer and stock observations without inferring a missing posting."""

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


def _ticket(ticket):
    ref, item, qty, cents = ticket.split("/")
    return {"cash_key": f"{ref}/{cents}", "stock_key": f"{ref}/{item}/{qty}"}


def _drawer(drawer):
    ref, cents = drawer.split("/")
    return {"ref": ref, "cents": cents}


def _stock(pick):
    ref, item, qty = pick.split("/")
    return {"ref": ref, "item": item, "qty": qty}


def _verdict(expected, observed, fields, match_label):
    expected_ref, *expected_data = expected.split("/")
    observed_ref, *observed_data = observed.split("/")
    findings = [
        f"{field} unknown" if actual == "?" else f"{field} mismatch"
        for field, wanted, actual in zip(
            fields, expected_data, observed_data, strict=True
        )
        if actual != wanted
    ]
    values = "; ".join(findings) if findings else match_label
    if observed_ref == "?":
        return f"ticket unknown; {values}"
    if observed_ref != expected_ref:
        return f"wrong ticket {observed_ref}; {values}"
    return values


def _check_cash(expected_cash, drawer):
    return {"finding": _verdict(expected_cash, drawer, ("amount",), "amount matches")}


def _check_stock(expected_stock, pick):
    return {
        "finding": _verdict(
            expected_stock, pick, ("item", "quantity"), "item and quantity match"
        )
    }


def _cases(rng, count):
    items = ("scone", "tart", "brownie", "cookie", "muffin")
    for _ in range(count):
        ref, other_cash, other_stock = map(str, rng.sample(range(101, 997), 3))
        item, other_item = rng.sample(items, 2)
        qty = rng.randint(1, 8)
        cents = qty * rng.choice((85, 100, 125, 150, 175, 225))
        cash_ref = rng.choice((ref, ref, ref, other_cash, "?"))
        cash_cents = rng.choice(
            (cents, cents, cents + rng.choice((-25, 25, 50, 75)), "?")
        )
        stock_ref = rng.choice((ref, ref, ref, other_stock, "?"))
        pick_item, pick_qty = rng.choice(
            (
                (item, qty),
                (item, qty),
                (item, qty + 1),
                (other_item, qty),
                (item, "?"),
                (other_item, "?"),
                ("?", qty + 1),
            )
        )
        yield dict(
            ticket=f"{ref}/{item}/{qty}/{cents}",
            drawer=f"{cash_ref}/{cash_cents}",
            pick=f"{stock_ref}/{pick_item}/{pick_qty}",
        )


def _prompts(*variants, evidence):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, variant, *params):
    return Tool(id_, (id_, alias), (desc, variant), tuple(Parameter(p) for p in params))


TICKET = " Ticket (ref/item/qty/cents): {ticket}."
DRAWER = " Drawer slip (ref/cents): {drawer}."
PICK = " Stock slip (ref/item/qty): {pick}."
UNKNOWN = " ? means unrecorded."
TOOL_TICKET = ("ticket", "sale_stub")
TOOL_DRAWER = ("drawer", "cash_slip")
TOOL_PICK = ("pick", "stock_slip")
READ = Call("read_ticket", ticket="{ticket}")
CHECK_CASH = Call(
    "check_drawer", save_as="cash", expected_cash="{result.cash_key}", drawer="{drawer}"
)
CHECK_STOCK = Call(
    "check_pull", save_as="stock", expected_stock="{result.stock_key}", pick="{pick}"
)

SCHEMA = Schema(
    "bake_sale_cash_and_stock_exception_pairing",
    (
        _tool(
            "read_ticket",
            "parse_sale_stub",
            "Read expected cash and stock keys from a ticket.",
            "Extract sale ref, cents, item and quantity.",
            TOOL_TICKET,
        ),
        _tool(
            "read_drawer",
            "parse_cash_slip",
            "Read recorded cash and ticket ref, preserving blanks.",
            "Transcribe drawer evidence only.",
            TOOL_DRAWER,
        ),
        _tool(
            "read_pull",
            "parse_stock_slip",
            "Read the item pull and its posted ticket.",
            "Extract stock slip evidence without matching it.",
            TOOL_PICK,
        ),
        _tool(
            "check_drawer",
            "pair_cash_posting",
            "Compare expected ref/cents to drawer slip.",
            "Check both ticket identity and cash value.",
            ("expected_cash", "ticket_ref_cents"),
            TOOL_DRAWER,
        ),
        _tool(
            "check_pull",
            "pair_stock_posting",
            "Compare expected ref/item/qty to stock slip.",
            "Check ticket identity and stock quantities independently.",
            ("expected_stock", "ticket_ref_item_qty"),
            TOOL_PICK,
        ),
    ),
    (
        Task(
            "ticket",
            (
                (
                    _prompts(
                        "What cash and stock did this ticket call for?",
                        "Read the ticket's expected postings only.",
                        "Pull the cash and stock references from the sale stub.",
                        evidence=TICKET,
                    ),
                    READ,
                    Assistant(
                        (
                            "Expected cash (ref/cents): {result.cash_key}; stock (ref/item/qty): {result.stock_key}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "drawer_evidence",
            (
                (
                    _prompts(
                        "Read the drawer slip; there is no sign-off to correct it.",
                        "What does the cash slip actually say? Don't fill any blanks.",
                        "Transcribe the recorded cash and ref. Don't post a correction.",
                        evidence=DRAWER + UNKNOWN,
                    ),
                    Call("read_drawer", drawer="{drawer}"),
                    Assistant(
                        (
                            "Drawer: ref {result.ref}, {result.cents} cents (? = unrecorded). No correction made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "stock_evidence",
            (
                (
                    _prompts(
                        "Which stock did someone record pulling?",
                        "Give me the actual pull slip, not the order.",
                        "Read the posted ticket number and goods on the stock slip.",
                        evidence=PICK + UNKNOWN,
                    ),
                    Call("read_pull", pick="{pick}"),
                    Assistant(
                        (
                            "Stock slip: ticket {result.ref}, {result.qty} × {result.item} (? = unrecorded).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cash_only",
            (
                (
                    _prompts(
                        "Check the drawer against the ticket, including its reference.",
                        "Is the cash posting for this sale, and does its amount agree?",
                        "Review the cash side only; equal cents don't excuse a different ticket.",
                        evidence=TICKET + DRAWER + UNKNOWN,
                    ),
                    READ,
                    CHECK_CASH,
                    Assistant(("Cash check: {cash.finding}. No adjustment made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_exceptions",
            (
                (
                    _prompts(
                        "Reconcile the drawer and stock slip to the ticket independently.",
                        "Which of these postings really belongs to the sale and agrees with it?",
                        "Check cash and stock separately for reference or value exceptions. Don't balance them by guesswork.",
                        evidence=TICKET + DRAWER + PICK + UNKNOWN,
                    ),
                    READ,
                    CHECK_CASH,
                    CHECK_STOCK,
                    Assistant(
                        (
                            "Cash: {cash.finding}. Stock: {stock.finding}. No records adjusted.",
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
    "read_ticket": (direct_case, _ticket),
    "read_drawer": (direct_case, _drawer),
    "read_pull": (direct_case, _stock),
    "check_drawer": (direct_case, _check_cash),
    "check_pull": (direct_case, _check_stock),
}
