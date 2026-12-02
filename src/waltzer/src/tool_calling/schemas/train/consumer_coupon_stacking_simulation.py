from decimal import Decimal, ROUND_HALF_UP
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


# Rules pack P percent/minimum, F cents/minimum, then the equal-total priority.
CARDS = {
    "amber": "15/1800/300/1600/P",
    "linen": "20/2200/450/2000/F",
    "cedar": "25/2400/600/2400/P",
    "plum": "10/1500/150/1750/F",
}


LEGAL_ORDERS = ("", "P", "F", "PF", "FP")


def _terms(card):
    return {"rules": CARDS[card]}


def _sequence(subtotal, rules, order):
    if order not in LEGAL_ORDERS:
        raise ValueError(f"Unsupported coupon order: {order!r}")
    percent, min_p, fixed, min_f, _ = rules.split("/")
    total = int(subtotal)
    applied, skipped = [], []
    for code in order:
        minimum = int(min_p if code == "P" else min_f)
        if total < minimum:
            skipped.append(code)
            continue
        discount = (total * int(percent) + 50) // 100 if code == "P" else int(fixed)
        total = max(0, total - discount)
        applied.append(code)
    return {
        "cents": total,
        "applied": "".join(applied) or "none",
        "skipped": "".join(skipped) or "none",
    }


def _best(subtotal, rules):
    preferred = rules.rsplit("/", 1)[1]
    options = []
    for order in LEGAL_ORDERS:
        result = _sequence(subtotal, rules, order)
        if result["skipped"] == "none":
            options.append(
                ((result["cents"], len(order), not order.startswith(preferred)), result)
            )
    return min(options, key=lambda pair: pair[0])[1]


def _verify(simulated, observed):
    delta = int(simulated) - int(observed)
    return {"match": "matches" if delta == 0 else "differs from", "delta": delta}


def _fixtures():
    rng = Random(902714)
    rows = {}
    # One quarter lack an eligible subtotal: enough distinct baskets for 175 refusal cases.
    for i, ref in enumerate(rng.sample(range(10000, 99999), 700)):
        card = rng.choice(tuple(CARDS))
        percent, min_p, fixed, min_f, _ = CARDS[card].split("/")
        subtotal = rng.choice(
            (int(min_p), int(min_f), rng.randrange(1300, 3600))
        ) + rng.choice((-1, 0, 0, 1, 50))
        order = rng.choice(("PF", "FP"))
        # A separate trial register sometimes checks original spend rather
        # than remaining spend. Store its observation, not the replay result.
        original_basis = rng.randrange(3) == 0
        observed = subtotal
        for code in order:
            basis = subtotal if original_basis else observed
            if code == "P" and basis >= int(min_p):
                discount = Decimal(observed) * Decimal(percent) / 100
                observed -= int(discount.to_integral_value(rounding=ROUND_HALF_UP))
            elif code == "F" and basis >= int(min_f):
                observed = max(0, observed - int(fixed))
        rows[str(ref)] = (card, subtotal, i % 4 != 0, order, observed)
    return rows


BASKETS = _fixtures()


def _basket(basket):
    card, subtotal, eligible_known, _, _ = BASKETS[basket]
    return (
        {"card": card, "eligible_cents": subtotal}
        if eligible_known
        else {
            "card": card,
            "issue": "eligible subtotal missing",
        }
    )


def _cases(complete=None):
    rows = tuple(
        (ref, card, subtotal, order, observed)
        for ref, (card, subtotal, present, order, observed) in BASKETS.items()
        if complete is None or present == complete
    )

    def cases(rng, count):
        while count > 0:
            batch = rng.sample(rows, min(count, len(rows)))
            for ref, card, subtotal, order, observed in batch:
                yield {
                    "basket": ref,
                    "card": card,
                    "subtotal": str(subtotal),
                    "order": order,
                    "rules": CARDS[card],
                    "observed": str(observed),
                }
            count -= len(batch)

    return cases


def _best_cases(rng, count):
    tie_slot = rng.randrange(3)
    for i, case in enumerate(_cases()(rng, count)):
        if i % 3 == tie_slot:
            # At the common threshold both single codes give the same total,
            # but neither order can apply a second code.
            fixed = rng.randrange(300, 650)
            subtotal = fixed * 5
            priority = rng.choice(("P", "F"))
            case = {
                "subtotal": str(subtotal),
                "rules": f"20/{subtotal}/{fixed}/{subtotal}/{priority}",
            }
        yield case


PACK = "P%/P min/F cents/F min/tie priority"
BASKET = Parameter(("basket", "offline_cart"))
SUBTOTAL = Parameter(("subtotal", "eligible_cents"))
RULES = Parameter(("rules", "coupon_terms"))
BEST_REQUEST = User(
    (
        "Find the cheapest coupon stack for offline basket {basket} if the eligible subtotal is known.",
        "For basket {basket}, pick the best coupon order using its rule card. Don't guess an eligible subtotal.",
        "Simulate the best stack for basket {basket}; if the eligible spend is missing, tell me. No checkout.",
    )
)
READ = Call("basket", save_as="cart", basket="{basket}")
SEQUENCE = Call("sequence", subtotal="{subtotal}", rules="{rules}", order="{order}")
SCHEMA = Schema(
    id="consumer_coupon_stacking_simulation",
    offer_all_tools=True,
    tools=(
        Tool(
            "basket",
            ("read_offline_basket", "basket_coupon_inputs"),
            (
                "Read eligible cents and rule card for an offline basket.",
                "Get coupon inputs or report missing eligible spend.",
            ),
            (BASKET,),
        ),
        Tool(
            "terms",
            ("read_coupon_terms", "stack_rule_card"),
            (
                f"Read rules: {PACK}. Minima check remaining spend; round percent half up.",
                f"Read {PACK} from the named card. Apply minima before each coupon.",
            ),
            (Parameter(("card", "policy_ref")),),
        ),
        Tool(
            "sequence",
            ("simulate_coupon_order", "coupon_sequence_preview"),
            (
                f"Try P/F in stated order; skip below current minimum. Rules: {PACK}.",
                f"Preview exact order given {PACK}; round half up and check minima at each step.",
            ),
            (SUBTOTAL, RULES, Parameter(("order", "coupon_sequence"))),
        ),
        Tool(
            "best",
            ("find_best_coupon_stack", "optimize_basket_coupons"),
            (
                "Minimize eligible cents over legal P/F orders; ties: fewer coupons, then stated first code.",
                "Choose among no, one or two coupons using minimum due, then fewer coupons, then priority.",
            ),
            (SUBTOTAL, RULES),
        ),
        Tool(
            "verify",
            ("compare_coupon_preview", "reconcile_basket_totals"),
            (
                "Compare simulated and observed pre-tax cents.",
                "Check predicted vs trial total and return signed difference.",
            ),
            (
                Parameter(("simulated", "predicted_cents")),
                Parameter(("observed", "trial_cents")),
            ),
        ),
    ),
    tasks=(
        Task(
            "plan_stack",
            (
                (
                    BEST_REQUEST,
                    READ,
                    Call("terms", save_as="terms", card="{cart.card}"),
                    Call(
                        "best", subtotal="{cart.eligible_cents}", rules="{terms.rules}"
                    ),
                    Assistant(
                        (
                            "Best order: {result.applied}; eligible subtotal after coupons: {result.cents}¢. Nothing applied.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "missing_eligible_spend",
            (
                (
                    BEST_REQUEST,
                    READ,
                    Assistant(
                        (
                            "I can't pick a stack: {cart.issue}. Please provide the eligible subtotal.",
                            "Basket {basket} has {cart.issue}, so I didn't simulate a stack.",
                        )
                    ),
                ),
            ),
            _cases(False),
        ),
        Task(
            "inspect_basket",
            (
                (
                    User(
                        (
                            "Read the eligible spend and rule card for offline basket {basket}; don't simulate.",
                            "I only need the coupon input amounts in basket {basket}, plus its rule card.",
                            "What's the eligible subtotal on {basket} and which coupon card is attached?",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "Basket {basket}: {cart.eligible_cents}¢ eligible, rule card {cart.card}.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "rule_card_only",
            (
                (
                    User(
                        (
                            "Read the raw terms for the {card} rule card; no basket simulation.",
                            "What are the rates, minimum spends and tie priority on coupon card {card}?",
                            "List the terms on {card}, including which code goes first in a tie.",
                        )
                    ),
                    Call("terms", card="{card}"),
                    Assistant(
                        (
                            f"{{result.rules}}: {PACK}. Minimums use remaining eligible spend.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "fixed_order",
            (
                (
                    User(
                        (
                            f"Offline basket {{subtotal}}¢; {PACK} = {{rules}}. Try {{order}} in that order without reordering.",
                            f"On {{subtotal}}¢, apply {{order}} in sequence under {{rules}} ({PACK}). Which codes work?",
                            f"Price {{order}} as written for {{subtotal}}¢ with {{rules}} ({PACK}); skip below minimum.",
                        )
                    ),
                    SEQUENCE,
                    Assistant(
                        (
                            "Applied: {result.applied}; skipped: {result.skipped}; {result.cents}¢ remains.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "manual_best",
            (
                (
                    User(
                        (
                            f"Choose the cheapest legal order from {{subtotal}}¢ with {{rules}} ({PACK}).",
                            f"Using {{rules}} ({PACK}) and {{subtotal}}¢ eligible spend, find the best stack, not a fixed sequence.",
                            f"Optimize the offline basket of {{subtotal}}¢ under {{rules}} ({PACK}); fewer codes wins equal totals.",
                        )
                    ),
                    Call("best", subtotal="{subtotal}", rules="{rules}"),
                    Assistant(
                        (
                            "Use {result.applied}; the smallest eligible subtotal is {result.cents}¢.",
                        )
                    ),
                ),
            ),
            _best_cases,
        ),
        Task(
            "audit_trial",
            (
                (
                    User(
                        (
                            f"My offline trial gave {{observed}}¢. Check {{order}} starting at {{subtotal}}¢ under {{rules}} ({PACK}).",
                            f"Compare the observed {{observed}}¢ with a replay: {{order}}, {{subtotal}}¢, {{rules}} ({PACK}).",
                            f"Verify my trial total of {{observed}}¢ for order {{order}} on {{subtotal}}¢; terms {{rules}} ({PACK}).",
                        )
                    ),
                    Call(
                        "sequence",
                        save_as="math",
                        subtotal="{subtotal}",
                        rules="{rules}",
                        order="{order}",
                    ),
                    Call("verify", simulated="{math.cents}", observed="{observed}"),
                    Assistant(
                        (
                            "The simulated {math.cents}¢ {result.match} your {observed}¢; simulated minus trial is {result.delta}¢.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)
SIMULATIONS = {
    "basket": (direct_case, _basket),
    "terms": (direct_case, _terms),
    "sequence": (direct_case, _sequence),
    "best": (direct_case, _best),
    "verify": (direct_case, _verify),
}
