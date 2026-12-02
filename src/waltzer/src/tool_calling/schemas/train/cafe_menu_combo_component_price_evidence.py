from random import Random
from functools import partial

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

FOODS = ("scone", "shortbread", "toast", "granola cup", "muffin")
DRINKS = ("chai", "cocoa", "espresso", "mint tea", "cider")


def _money(cents):
    return f"${cents / 100:.2f}"


def _records():
    refs, quotes, signage = Random(587), Random(326), Random(278)
    flyers = refs.sample(range(100000, 999999), 400)
    files = refs.sample(range(100000, 999999), 400)
    for flyer_no, file_no in zip(flyers, files):
        scope = f"{quotes.choice(('arcade', 'garden', 'hall', 'lobby'))} / {quotes.choice(('morning', 'afternoon'))}"
        items = (quotes.choice(DRINKS), quotes.choice(FOODS))
        units = (quotes.choice((1, 2)), quotes.choice((1, 2, 3)))
        separate = tuple(25 * quotes.randint(7, 25) for _ in items)
        adjustment = quotes.choice((-125, -50, 0, 50, 75))
        alternate = tuple(
            price + quotes.choice((-75, -25, 25, 75)) for price in separate
        )
        missing = quotes.choice((None, None, None, 0, 1))
        printed_total = (
            sum(qty * price for qty, price in zip(units, separate)) + adjustment
        )
        # The flyer transcription is independent of the scoped quote lookup.
        printed_total += signage.choice((0, 0, 0, 75, 150, -75, -350, -550))
        printed_total = max(50, printed_total)
        yield (
            f"F{flyer_no}",
            (
                f"C{file_no}",
                scope,
                items,
                units,
                separate,
                alternate,
                missing,
                adjustment,
                printed_total,
            ),
        )


FLYERS = dict(_records())
EVIDENCE = {row[0]: row for row in FLYERS.values()}


def _advert(flyer):
    evidence, scope, items, units, _, _, _, _, printed = FLYERS[flyer]
    return {
        "scope": scope,
        "combo": " + ".join(f"{qty}× {item}" for qty, item in zip(units, items)),
        "advertised": _money(printed),
        "evidence": evidence,
    }


def _components(evidence):
    _, scope, items, _, separate, alternate, missing, _, _ = EVIDENCE[evidence]
    quotes = [
        f"{item}: {_money(value)} each"
        if index != missing
        else f"{item}: missing here; {_money(alternate[index])} in other window only"
        for index, (item, value) in enumerate(zip(items, separate))
    ]
    return {"scope": scope, "quotes": "; ".join(quotes)}


def _terms(evidence):
    _, scope, _, _, _, _, _, adjustment, _ = EVIDENCE[evidence]
    if adjustment < 0:
        rule = f"subtract {_money(-adjustment)}"
    elif adjustment > 0:
        rule = f"add {_money(adjustment)}"
    else:
        rule = "no adjustment"
    return {"scope": scope, "adjustment": rule}


def _subtotal(evidence):
    _, _, items, units, separate, _, missing, adjustment, _ = EVIDENCE[evidence]
    subtotal = sum(
        qty * price
        for index, (qty, price) in enumerate(zip(units, separate))
        if index != missing
    )
    return subtotal, adjustment, None if missing is None else items[missing]


def _cost(evidence):
    subtotal, adjustment, missing = _subtotal(evidence)
    if missing is None:
        return {
            "cost": f"Separate subtotal {_money(subtotal)}; adjusted benchmark {_money(subtotal + adjustment)}"
        }
    return {
        "cost": f"Known separate subtotal {_money(subtotal)}; adjusted lower bound {_money(subtotal + adjustment)}; {missing} unpriced"
    }


def _audit(flyer, evidence):
    expected_evidence, _, _, _, _, _, _, _, advertised = FLYERS[flyer]
    if evidence != expected_evidence:
        return {"finding": "This evidence file is not scoped to the flyer"}
    subtotal, adjustment, missing = _subtotal(evidence)
    floor = subtotal + adjustment
    if missing is None:
        verdict = "matches" if advertised == floor else "conflicts"
        finding = f"{_money(advertised)} advertised vs {_money(floor)} adjusted separate total: {verdict}"
    elif advertised < floor:
        finding = f"Conflict: {_money(advertised)} advertised is below the known adjusted minimum of {_money(floor)}, even before pricing {missing}"
    else:
        finding = f"Inconclusive: {_money(advertised)} advertised, {_money(floor)} known adjusted minimum, no scoped price for {missing}"
    return {"finding": finding}


def _cases(rng, count, *, test_scope=False):
    for flyer in rng.sample(tuple(FLYERS), count):
        evidence, scope, *_ = FLYERS[flyer]
        if test_scope and rng.randrange(4) == 0:
            evidence = rng.choice(
                [ref for ref, row in EVIDENCE.items() if row[1] != scope]
            )
        yield {"flyer": flyer, "evidence": evidence}


FLYER = Parameter(("flyer", "offer_ref"))
FILE = Parameter(("evidence", "pricing_file"))
FINDING = Assistant(("{result.finding}.",))

SCHEMA = Schema(
    id="cafe_menu_combo_component_price_evidence",
    tools=(
        Tool(
            "advert",
            ("read_combo_flyer", "get_advertised_bundle"),
            (
                "Read flyer price, contents, scope and linked evidence.",
                "Transcribe the advertised combo and its evidence pointer.",
            ),
            (FLYER,),
        ),
        Tool(
            "components",
            ("read_component_quotes", "scoped_separate_prices"),
            (
                "Read unit quotes scoped to a combo file.",
                "Find separate prices and identify out-of-scope quotes.",
            ),
            (FILE,),
        ),
        Tool(
            "terms",
            ("read_combo_adjustment", "get_bundle_terms"),
            (
                "Read the adjustment applied once to separate prices.",
                "Find the scoped discount or surcharge.",
            ),
            (FILE,),
        ),
        Tool(
            "cost",
            ("benchmark_separate_cost", "sum_bundle_components"),
            (
                "Compute adjusted separate total or a lower bound.",
                "Price the combo contents as separate purchases.",
            ),
            (FILE,),
        ),
        Tool(
            "audit",
            ("audit_combo_price", "compare_flyer_to_evidence"),
            (
                "Check advertised price against the scoped adjusted total or bound.",
                "Test a flyer against its separate-price evidence.",
            ),
            (FLYER, FILE),
        ),
    ),
    tasks=(
        Task(
            "verify-flyer",
            (
                (
                    User(
                        (
                            "Check whether {flyer} matches its stated separate-price formula; use only matching quotes.",
                            "Audit {flyer} against its linked component evidence. Flag what can actually be proved.",
                            "Does {flyer} advertise the right amount after adjustments? Leave any correction pending.",
                        )
                    ),
                    Call("advert", save_as="ad", flyer="{flyer}"),
                    Call("audit", flyer="{flyer}", evidence="{ad.evidence}"),
                    FINDING,
                ),
            ),
            _cases,
        ),
        Task(
            "verify-known-file",
            (
                (
                    User(
                        (
                            "Audit {flyer} against evidence {evidence}, without editing the ad.",
                            "Does the advertised amount in {flyer} agree with the scoped formula in {evidence}?",
                            "Test {flyer} using {evidence}; report conflicts even if some evidence is incomplete.",
                        )
                    ),
                    Call("audit", flyer="{flyer}", evidence="{evidence}"),
                    FINDING,
                ),
            ),
            partial(_cases, test_scope=True),
        ),
        Task(
            "read-flyer",
            (
                (
                    User(
                        (
                            "What does flyer {flyer} actually advertise? Include its scope.",
                            "Read the printed price and contents of {flyer}; no audit.",
                            "For {flyer}, transcribe the bundle, price and sales window.",
                        )
                    ),
                    Call("advert", flyer="{flyer}"),
                    Assistant(
                        ("{result.combo} for {result.advertised} ({result.scope}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-component-prices",
            (
                (
                    User(
                        (
                            "Show the separate unit quotes for {evidence}, flagging out-of-scope prices.",
                            "Which component prices are documented in the sales window for {evidence}?",
                            "Read the individual item prices in {evidence}; don't add them up.",
                        )
                    ),
                    Call("components", evidence="{evidence}"),
                    Assistant(("{result.scope}: {result.quotes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read-adjustment",
            (
                (
                    User(
                        (
                            "Is there a discount or surcharge specified for {evidence}?",
                            "Read the documented combo adjustment from {evidence}.",
                            "What adjustment does {evidence} apply to the component sum?",
                        )
                    ),
                    Call("terms", evidence="{evidence}"),
                    Assistant(("{result.scope}: {result.adjustment}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "calculate-separate-benchmark",
            (
                (
                    User(
                        (
                            "Calculate the adjusted separate cost from {evidence}; no ad comparison.",
                            "What would the combo contents cost separately under {evidence}, including the adjustment?",
                            "Use {evidence} to price the component quantities, keeping a bound if needed.",
                        )
                    ),
                    Call("cost", evidence="{evidence}"),
                    Assistant(("{result.cost}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "advert": (direct_case, _advert),
    "components": (direct_case, _components),
    "terms": (direct_case, _terms),
    "cost": (direct_case, _cost),
    "audit": (direct_case, _audit),
}
