from fractions import Fraction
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


class _ShelfPair(NamedTuple):
    gross: str
    net: str | None
    basis: str
    printed: str
    measured: str


# Amounts are cents, sizes are g or mL after normalization. The label and
# the shopper's measurements are separate observations, not inventory net data.
def _inventory():
    rng = Random(87413)
    stock = {}
    for i, ref in enumerate(rng.sample(range(10000, 99999), 384)):
        small, big = ("g", "kg") if rng.randrange(2) else ("mL", "L")
        if i < 3:
            a, b = 500, 1000
            p = 5 * rng.randrange(48, 112) + 1
            q = 2 * p + (0, 1, 12)[i]
        else:
            a, b = rng.randrange(400, 801), rng.randrange(900, 1201)
            p = rng.randrange(240, 560)
            q = p * b // a + rng.choice((-12, -1, 0, 1, 12))
        gross_a = a + rng.randrange(15, 100)
        gross_b = b + rng.randrange(30, 180)
        gross = f"A {p}/{gross_a}{small}; B {q}/{gross_b / 1000:.3f}{big}"
        available = i < 3 or i % 2 == 0
        net = f"A {p}/{a}{small}; B {q}/{b / 1000:.3f}{big}" if available else None
        # Model two observations of a sample pack, independent of verified net data.
        sample_a = gross_a - rng.randrange(15, 100)
        sample_b = gross_b - rng.randrange(30, 180)
        measured_a = sample_a + rng.choice((-8, -1, 1, 8))
        measured_b = sample_b + rng.choice((-15, -1, 1, 15))
        measured = f"A {p}/{measured_a}{small}; B {q}/{measured_b / 1000:.3f}{big}"
        label_a = sample_a + rng.randrange(-4, 5)
        label_b = sample_b + rng.randrange(-8, 9)
        rate_a = _rounded(Fraction(100 * p, label_a))
        rate_b = _rounded(Fraction(100 * q, label_b))
        if rng.randrange(3) == 0:
            rate_a += rng.choice((-2, 1, 4))
        stock[str(ref)] = _ShelfPair(
            gross, net, f"100{small}", f"{rate_a}/{rate_b}", measured
        )
    return stock


def _rounded(rate):
    return int(rate + Fraction(1, 2))


def _shelf(pair):
    return {"package": STOCK[pair].gross}


def _net(pair):
    net = STOCK[pair].net
    return (
        {"offers": net} if net is not None else {"issue": "one net size not recorded"}
    )


def _label(pair):
    row = STOCK[pair]
    return {"unit": row.basis, "cents_A_B": row.printed}


def _rate(offer):
    cents, quantity = offer.split(" ", 1)[1].split("/")
    for unit, scale, common in (
        ("kg", 1000, "g"),
        ("g", 1, "g"),
        ("mL", 1, "mL"),
        ("L", 1000, "mL"),
    ):
        if quantity.endswith(unit):
            return Fraction(
                100 * int(cents), scale * Fraction(quantity[: -len(unit)])
            ), common
    raise ValueError(f"unsupported unit in {quantity}")


def _compare(offers):
    (a, unit), (b, other) = map(_rate, offers.split("; "))
    if unit != other:
        return {"issue": "unlike dimensions"}
    cents_a, cents_b = _rounded(a), _rounded(b)
    return {
        "unit": f"100{unit}",
        "cents_A_B": f"{cents_a}/{cents_b}",
        "exact": "tie" if a == b else f"{'A' if a < b else 'B'} is cheaper",
        "display": "tie" if cents_a == cents_b else "different",
    }


def _verify(calculated, printed):
    return {"verdict": "agree" if calculated == printed else "disagree"}


STOCK = _inventory()


def _cases(rng, count):
    pairs = tuple(STOCK)
    for _ in range(count):
        yield {"pair": rng.choice(pairs)}


def _audit_cases(rng, count):
    pairs = tuple(STOCK.items())
    for _ in range(count):
        pair, row = rng.choice(pairs)
        yield {"pair": pair, "offers": row.measured}


def _precision_cases(rng, count):
    kinds = {"exact": [], "rounded": [], "different": []}
    for row in STOCK.values():
        if row.net is None:
            continue
        comparison = _compare(row.net)
        kind = (
            "exact"
            if comparison["exact"] == "tie"
            else "rounded"
            if comparison["display"] == "tie"
            else "different"
        )
        kinds[kind].append({"offers": row.net, "basis": row.basis})
    groups = list(kinds.values())
    rng.shuffle(groups)
    for i in range(count):
        yield rng.choice(groups[i % len(groups)])


def _net_cases(available):
    pairs = tuple(
        ref for ref, row in STOCK.items() if (row.net is not None) == available
    )

    def cases(rng, count):
        while count:
            batch = rng.sample(pairs, min(count, len(pairs)))
            for pair in batch:
                yield {"pair": pair}
            count -= len(batch)

    return cases


PAIR = Parameter(("pair", "offer_pair"))
NET_REQUEST = User(
    (
        "Compare the net contents for shelf pair {pair}, not what the packages weigh.",
        "Which is better value in pair {pair} using usable contents? Don't use the gross sizes.",
        "Check pair {pair} on a net basis. If the sizes aren't recorded, tell me instead of guessing.",
    )
)
COMPARE_REPLY = Assistant(
    (
        "{result.cents_A_B} cents per {result.unit} (A/B). Exact result: {result.exact}; rounded rates: {result.display}.",
        "At {result.unit}, A/B rounds to {result.cents_A_B} cents. Rounded: {result.display}. Unrounded: {result.exact}.",
    )
)
SCHEMA = Schema(
    id="consumer_unit_price_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "shelf",
            ("read_pack_sizes", "package_offer_ticket"),
            (
                "Read package-inclusive quantities and prices.",
                "Get shelf prices with gross package sizes.",
            ),
            (PAIR,),
        ),
        Tool(
            "net",
            ("read_net_contents", "net_offer_details"),
            (
                "Read prices and verified net contents.",
                "Get usable quantities, excluding packaging.",
            ),
            (PAIR,),
        ),
        Tool(
            "label",
            ("read_unit_label", "posted_unit_rates"),
            (
                "Read printed rates in cents per common unit, A/B.",
                "Fetch the observed shelf unit-price label.",
            ),
            (PAIR,),
        ),
        Tool(
            "compare",
            ("compare_common_units", "price_basis_math"),
            (
                "Compare A/B offers (cents/size); separate rounded and exact ties.",
                "Normalize A/B prices by quantity; report rates and exact ranking.",
            ),
            (Parameter(("offers", "priced_sizes")),),
        ),
        Tool(
            "verify",
            ("check_label_rates", "reconcile_unit_cents"),
            (
                "Compare calculated and printed A/B rates on the same basis.",
                "Check posted rates against normalized arithmetic.",
            ),
            (
                Parameter(("calculated", "computed_AB")),
                Parameter(("printed", "posted_AB")),
            ),
        ),
    ),
    tasks=(
        Task(
            "net_compare",
            (
                (
                    NET_REQUEST,
                    Call("net", save_as="net", pair="{pair}"),
                    Call("compare", offers="{net.offers}"),
                    COMPARE_REPLY,
                ),
            ),
            _net_cases(True),
        ),
        Task(
            "net_unavailable",
            (
                (
                    NET_REQUEST,
                    Call("net", pair="{pair}"),
                    Assistant(
                        (
                            "I can't compare by net contents: {result.issue}. Please supply the missing net size.",
                            "The net lookup says {result.issue}. I won't substitute package size.",
                        )
                    ),
                ),
            ),
            _net_cases(False),
        ),
        Task(
            "package_only",
            (
                (
                    User(
                        (
                            "Read package-inclusive sizes and prices for shelf pair {pair}; no comparison.",
                            "I just need pair {pair}'s gross sizes and prices as listed.",
                            "Transcribe the pack sizes including packaging and their prices for {pair}.",
                        )
                    ),
                    Call("shelf", pair="{pair}"),
                    Assistant(
                        ("Shelf prices in cents with gross sizes: {result.package}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_at_precision",
            (
                (
                    User(
                        (
                            "{offers}. Prices are cents. Compare per {basis}; break any display tie using exact rates.",
                            "Given {offers}, cents per shown size, do the rates round alike per {basis}? Which is cheaper exactly?",
                            "Normalize {offers} to cents per {basis} and distinguish an exact tie from a rounded one.",
                        )
                    ),
                    Call("compare", offers="{offers}"),
                    COMPARE_REPLY,
                ),
            ),
            _precision_cases,
        ),
        Task(
            "label_only",
            (
                (
                    User(
                        (
                            "What rates are actually printed for shelf pair {pair}? No recalculation.",
                            "Read the unit-price labels for {pair}, even if they might be wrong.",
                            "For {pair}, give me the posted common-unit rates, not your own estimate.",
                        )
                    ),
                    Call("label", pair="{pair}"),
                    Assistant(
                        (
                            "The labels show {result.cents_A_B} cents per {result.unit} (A/B).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_label",
            (
                (
                    User(
                        (
                            "Check the posted rates for pair {pair} against my measurements: {offers} (prices in cents).",
                            "For {pair}, verify the shelf labels against these measured amounts: {offers} (cents/size).",
                            "My own readings are {offers}, with cents as prices. Do they support the printed rates for {pair}?",
                        )
                    ),
                    Call("label", save_as="label", pair="{pair}"),
                    Call("compare", save_as="math", offers="{offers}"),
                    Call(
                        "verify",
                        calculated="{math.cents_A_B}",
                        printed="{label.cents_A_B}",
                    ),
                    Assistant(
                        (
                            "The {math.unit} rates {result.verdict}: calculated {math.cents_A_B}, printed {label.cents_A_B} cents (A/B).",
                        )
                    ),
                ),
            ),
            _audit_cases,
        ),
    ),
)
SIMULATIONS = {
    "shelf": (direct_case, _shelf),
    "net": (direct_case, _net),
    "label": (direct_case, _label),
    "compare": (direct_case, _compare),
    "verify": (direct_case, _verify),
}
