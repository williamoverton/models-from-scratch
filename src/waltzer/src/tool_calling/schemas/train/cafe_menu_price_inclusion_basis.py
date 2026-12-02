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

ITEMS = ("chai", "lime soda", "cocoa", "cold brew", "mint tea")


def _amount(cents):
    return f"${cents / 100:.2f}"


def _checkout(lines, portions):
    return tuple(
        (
            price * (portions // size),
            None
            if mode == "undocumented"
            else price
            * (portions // size)
            * (100 + (rate if mode == "extra" else 0))
            // 100,
        )
        for price, size, mode, rate in lines
    )


def _records():
    refs, data, till = Random(702), Random(217), Random(346)
    for menu_no, basis_no, ticket_no in zip(
        *(refs.sample(range(100000, 999999), 400) for _ in range(3))
    ):
        menu, basis, ticket = f"M{menu_no}", f"B{basis_no}", f"T{ticket_no}"
        items = data.sample(ITEMS, 2)
        portions = data.choice((4, 8, 12))
        lines = tuple(
            (
                20 * data.randint(12, 67),
                data.choice((1, 2, 4)),
                data.choice(("included", "extra", "no charge", "undocumented")),
                data.choice((10, 15, 20)),
            )
            for _ in items
        )
        # The till export preserves what was charged, including occasional discrepancies.
        actual = tuple(
            (
                price,
                size,
                till.choice(("included", "extra")) if mode == "undocumented" else mode,
                rate,
            )
            for price, size, mode, rate in lines
        )
        observed = tuple(
            total + till.choice((0, 0, 0, 50, -30))
            for _, total in _checkout(actual, portions)
        )
        yield menu, (basis, ticket, items, portions, lines, observed)


MENUS = dict(_records())
BASIS = {row[0]: row for row in MENUS.values()}
TICKETS = {row[1]: row for row in MENUS.values()}


def _posted(menu):
    basis, _, items, _, lines, _ = MENUS[menu]
    listing = "; ".join(
        f"{item}: {_amount(price)} per {size} portion(s)"
        for item, (price, size, _, _) in zip(items, lines)
    )
    return {"listing": listing, "basis": basis}


def _policy(basis):
    _, _, items, _, lines, _ = BASIS[basis]
    return {
        "terms": "; ".join(
            f"{item}: {rate}% extra" if mode == "extra" else f"{item}: {mode}"
            for item, (_, _, mode, rate) in zip(items, lines)
        )
    }


def _totals(basis, portions):
    _, _, items, _, lines, _ = BASIS[basis]
    checkout = _checkout(lines, int(portions))
    prices = [total for _, total in checkout]
    entries = [
        f"{item}: {_amount(total)}"
        if total is not None
        else f"{item}: at least {_amount(base)}; final total unknown"
        for item, (base, total) in zip(items, checkout)
    ]
    if prices.count(None) == 2:
        verdict = "Neither checkout total is documented; the lower bounds do not settle the ranking."
    elif None in prices:
        unknown = prices.index(None)
        known = 1 - unknown
        floor = checkout[unknown][0]
        if prices[known] < floor:
            verdict = f"{items[known].capitalize()} costs less even before any service is added to {items[unknown]}."
        elif prices[known] == floor:
            verdict = f"{items[known].capitalize()} cannot cost more, but they may tie."
        else:
            verdict = (
                "Cannot rank the checkout totals without the missing charge terms."
            )
    elif prices[0] == prices[1]:
        verdict = "The checkout totals tie."
    else:
        verdict = f"{items[prices.index(min(prices))].capitalize()} costs less."
    return {"totals": "; ".join(entries), "comparison": verdict}


def _ticket(ticket):
    basis, _, items, portions, _, observed = TICKETS[ticket]
    paid = "; ".join(
        f"{item}: {_amount(cents)}" for item, cents in zip(items, observed)
    )
    return {"basis": basis, "portions": portions, "paid": paid}


def _reconcile(ticket, basis):
    expected_record, _, items, portions, _, observed = TICKETS[ticket]
    if basis != expected_record:
        return {"finding": "This charge record does not cover the till ticket."}
    entries = []
    for item, (_, expected), paid in zip(
        items, _checkout(BASIS[basis][4], portions), observed
    ):
        if expected is None:
            entries.append(
                f"{item}: {_amount(paid)} observed; no documented checkout total"
            )
        elif expected == paid:
            entries.append(f"{item}: matches at {_amount(paid)}")
        else:
            entries.append(
                f"{item}: {_amount(paid)} charged vs {_amount(expected)} expected"
            )
    return {"finding": "; ".join(entries)}


def _cases(rng, count):
    for menu in rng.sample(tuple(MENUS), count):
        basis, ticket, *_ = MENUS[menu]
        yield {
            "menu": menu,
            "basis": basis,
            "ticket": ticket,
            "portions": str(rng.choice((4, 8, 12))),
        }


MENU = Parameter(("menu", "sheet"))
BASIS_ID = Parameter(("basis", "terms_ref"))
TICKET = Parameter(("ticket", "receipt_ref"))
POSTED = Call("posted", menu="{menu}")
TOTALS = Assistant(("{result.totals}. {result.comparison}",))

SCHEMA = Schema(
    id="cafe_menu_price_inclusion_basis",
    tools=(
        Tool(
            "posted",
            ("posted_prices", "read_menu_sheet"),
            (
                "Read listed prices, units and charge record.",
                "Get menu prices per selling unit.",
            ),
            (MENU,),
        ),
        Tool(
            "policy",
            ("charge_terms", "read_inclusion"),
            (
                "Read service-charge terms by basis reference.",
                "See which menu prices include service.",
            ),
            (BASIS_ID,),
        ),
        Tool(
            "totals",
            ("checkout_quote", "compare_portion_costs"),
            (
                "Compare checkout totals for equal portions per option.",
                "Price the same portion count using documented terms.",
            ),
            (BASIS_ID, Parameter(("portions", "servings_each"))),
        ),
        Tool(
            "ticket",
            ("read_till_ticket", "receipt_lines"),
            (
                "Read actual charges on a till ticket.",
                "Get the observed amounts and charge record.",
            ),
            (TICKET,),
        ),
        Tool(
            "reconcile",
            ("reconcile_till", "audit_service_charge"),
            (
                "Compare ticket charges with the matched charge record.",
                "Audit recorded till amounts against documented terms.",
            ),
            (TICKET, BASIS_ID),
        ),
    ),
    tasks=(
        Task(
            "compare-menu",
            (
                (
                    User(
                        (
                            "Compare checkout costs for {portions} portions of each option on {menu}.",
                            "Which costs less at checkout from sheet {menu}, buying {portions} portions of either drink?",
                            "Price the two {menu} options for {portions} portions apiece, including documented service.",
                        )
                    ),
                    Call("posted", save_as="posted", menu="{menu}"),
                    Call("totals", basis="{posted.basis}", portions="{portions}"),
                    TOTALS,
                ),
            ),
            _cases,
        ),
        Task(
            "compare-known-basis",
            (
                (
                    User(
                        (
                            "Using terms {basis}, quote {portions} portions of each option.",
                            "What's cheaper after service for {portions} servings each under {basis}?",
                            "Give comparable checkout totals from {basis} at {portions} portions per option.",
                        )
                    ),
                    Call("totals", basis="{basis}", portions="{portions}"),
                    TOTALS,
                ),
            ),
            _cases,
        ),
        Task(
            "read-posted",
            (
                (
                    User(
                        (
                            "What's printed on sheet {menu}, before doing any service math?",
                            "Read the sticker prices and selling units from {menu}.",
                            "Transcribe the listed rates for {menu}, not checkout quotes.",
                        )
                    ),
                    POSTED,
                    Assistant(("{result.listing}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read-policy",
            (
                (
                    User(
                        (
                            "What does {basis} say about whether service is included?",
                            "Read the charge rules from {basis}; don't estimate a bill.",
                            "For {basis}, show the documented service terms for each drink.",
                        )
                    ),
                    Call("policy", basis="{basis}"),
                    Assistant(("{result.terms}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read-ticket",
            (
                (
                    User(
                        (
                            "Read what the till actually charged on {ticket}.",
                            "Show the amounts recorded on receipt {ticket}, without recalculating.",
                            "What was paid per option on {ticket}?",
                        )
                    ),
                    Call("ticket", ticket="{ticket}"),
                    Assistant(("{result.paid}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit-ticket",
            (
                (
                    User(
                        (
                            "Check the charges on {ticket} against its documented basis.",
                            "Did the till on {ticket} charge what the service terms call for?",
                            "Reconcile {ticket} with its linked charge record; don't change anything.",
                        )
                    ),
                    Call("ticket", save_as="receipt", ticket="{ticket}"),
                    Call("reconcile", ticket="{ticket}", basis="{receipt.basis}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "posted": (direct_case, _posted),
    "policy": (direct_case, _policy),
    "totals": (direct_case, _totals),
    "ticket": (direct_case, _ticket),
    "reconcile": (direct_case, _reconcile),
}
