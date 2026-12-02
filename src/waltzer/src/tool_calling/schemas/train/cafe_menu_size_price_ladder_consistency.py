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


def _price(cents):
    return "missing" if cents is None else f"${cents / 100:.2f}"


def _records():
    refs, data, register = Random(894), Random(519), Random(285)
    menus = refs.sample(range(100000, 999999), 300)
    editions = iter(refs.sample(range(100000, 999999), 600))
    for serial in menus:
        editions_for_menu = tuple(f"E{next(editions)}" for _ in range(2))
        active = data.choice(editions_for_menu)
        item = data.choice(("chai", "house coffee", "matcha", "cider", "hot chocolate"))
        order = tuple(data.sample(("demi", "tall", "house", "grande", "jumbo"), 3))
        edges = tuple(zip(order, order[1:]))
        equal = data.choice((False, True))
        exception = data.choice(
            (None, (data.choice(editions_for_menu), data.choice(edges)))
        )
        rows = {}
        for edition in editions_for_menu:
            low = 25 * data.randint(8, 25)
            mid = low + data.choice((-50, 0, 50, 100))
            high = mid + data.choice((-50, 0, 50, 100))
            prices = dict(zip(order, (low, mid, high)))
            charged = {
                size: None
                if register.randrange(10) == 0
                else cents + register.choice((0, 0, 0, 25, -25))
                for size, cents in prices.items()
            }
            if data.randrange(7) == 0:
                prices[data.choice(order)] = None
            shown = tuple(data.sample(order, len(order)))
            rows[edition] = (item, order, equal, exception, shown, prices, charged)
        yield f"L{serial}", (active, editions_for_menu, rows)


MENUS = dict(_records())
EDITIONS = {
    edition: row for _, _, rows in MENUS.values() for edition, row in rows.items()
}


def _edition(menu):
    active, editions, rows = MENUS[menu]
    return {
        "item": rows[active][0],
        "effective": active,
        "other": next(e for e in editions if e != active),
    }


def _rules(edition):
    _, order, equal, exception, _, _, _ = EDITIONS[edition]
    waiver = (
        "none"
        if exception is None
        else f"{exception[1][0]}→{exception[1][1]} only in {exception[0]}"
    )
    return {
        "order": " < ".join(order),
        "rule": "ties allowed" if equal else "strict increases",
        "waiver": waiver,
    }


def _posted(edition):
    _, _, _, _, shown, prices, _ = EDITIONS[edition]
    return {"prices": "; ".join(f"{size}: {_price(prices[size])}" for size in shown)}


def _audit(edition):
    _, order, equal, exception, _, prices, _ = EDITIONS[edition]
    findings = []
    for left, right in zip(order, order[1:]):
        low, high = prices[left], prices[right]
        if low is None or high is None:
            status = "insufficient posted evidence"
        elif low < high or (equal and low == high):
            status = "passes"
        elif exception == (edition, (left, right)):
            status = "waived here"
        else:
            status = "violation"
        findings.append(f"{left}→{right} ({_price(low)}→{_price(high)}): {status}")
    rule = "ties allowed" if equal else "strict increases required"
    return {"rule": rule, "edges": "; ".join(findings)}


def _check_register(edition):
    _, order, _, _, _, prices, charged = EDITIONS[edition]
    checks = []
    for size in order:
        posted, rung = prices[size], charged[size]
        if posted is None or rung is None:
            checks.append(f"{size}: no complete pair")
        elif posted == rung:
            checks.append(f"{size}: agrees at {_price(rung)}")
        else:
            checks.append(f"{size}: {_price(posted)} posted vs {_price(rung)} rung")
    return {"check": "; ".join(checks)}


def _cases(rng, count):
    for menu in rng.sample(tuple(MENUS), count):
        _, editions, _ = MENUS[menu]
        yield {"menu": menu, "edition": rng.choice(editions)}


MENU = Parameter(("menu", "ladder_file"))
EDITION = Parameter(("edition", "print_ref"))
EFFECTIVE = Call("edition", save_as="index", menu="{menu}")
AUDIT = Assistant(("{result.rule}: {result.edges}.",))

SCHEMA = Schema(
    id="cafe_menu_size_price_ladder_consistency",
    tools=(
        Tool(
            "edition",
            ("resolve_effective_edition", "ladder_index"),
            (
                "Find the effective and archived menu editions.",
                "Read edition pointers for a ladder file.",
            ),
            (MENU,),
        ),
        Tool(
            "rules",
            ("read_ladder_rules", "size_order_and_waivers"),
            (
                "Read size order, tie rule and waiver scope.",
                "Get the pricing rules and edition-specific exception.",
            ),
            (EDITION,),
        ),
        Tool(
            "posted",
            ("read_size_prices", "transcribe_sizes"),
            (
                "Read posted prices by printed size.",
                "Get size prices as printed, without auditing.",
            ),
            (EDITION,),
        ),
        Tool(
            "audit",
            ("audit_ladder_edges", "check_size_progression"),
            (
                "Test neighboring size prices under the edition rules.",
                "Audit adjacent sizes, ties and applicable waivers.",
            ),
            (EDITION,),
        ),
        Tool(
            "register",
            ("compare_size_register", "verify_ladder_at_till"),
            (
                "Compare printed prices with independent till amounts.",
                "Check posted versus rung price for each size.",
            ),
            (EDITION,),
        ),
    ),
    tasks=(
        Task(
            "audit-effective",
            (
                (
                    User(
                        (
                            "Audit each adjacent size price on the effective edition of {menu}.",
                            "Does the ladder in {menu} obey current size-pricing rules, edge by edge?",
                            "Check the active {menu} print for ladder violations; don't reprice it.",
                        )
                    ),
                    EFFECTIVE,
                    Call("audit", edition="{index.effective}"),
                    AUDIT,
                ),
            ),
            _cases,
        ),
        Task(
            "audit-named-edition",
            (
                (
                    User(
                        (
                            "Check the adjacent price steps on edition {edition} as printed.",
                            "For {edition}, apply the size order, tie rule, and any scoped waiver.",
                            "Audit the ladder in {edition}; don't substitute today's edition.",
                        )
                    ),
                    Call("audit", edition="{edition}"),
                    AUDIT,
                ),
            ),
            _cases,
        ),
        Task(
            "read-effective-index",
            (
                (
                    User(
                        (
                            "Which edition of ladder file {menu} is in effect?",
                            "For {menu}, identify the current print and the other edition.",
                            "Find the edition pointers for {menu}; skip the price check.",
                        )
                    ),
                    Call("edition", menu="{menu}"),
                    Assistant(
                        (
                            "For {result.item}, {result.effective} is effective; {result.other} is archived.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-printed-prices",
            (
                (
                    User(
                        (
                            "Transcribe the listed size prices in {edition} without judging them.",
                            "Show what the {edition} print actually lists for each size.",
                            "For {edition}, give the posted size prices only.",
                        )
                    ),
                    Call("posted", edition="{edition}"),
                    Assistant(("{result.prices}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read-ladder-rules",
            (
                (
                    User(
                        (
                            "For {edition}, what size order, tie policy and waiver are documented?",
                            "Read ladder rules for {edition}, not the drink prices.",
                            "Show the written pricing progression and waiver scope attached to {edition}.",
                        )
                    ),
                    Call("rules", edition="{edition}"),
                    Assistant(
                        ("{result.order}; {result.rule}. Waiver: {result.waiver}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare-register",
            (
                (
                    User(
                        (
                            "Verify the size prices in {edition} against what the till rang.",
                            "Compare printed and rung amounts per size for {edition}; make no updates.",
                            "Does the register agree with edition {edition}? Flag differences by size.",
                        )
                    ),
                    Call("register", edition="{edition}"),
                    Assistant(("{result.check}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "edition": (direct_case, _edition),
    "rules": (direct_case, _rules),
    "posted": (direct_case, _posted),
    "audit": (direct_case, _audit),
    "register": (direct_case, _check_register),
}
