"""Apply supplied toy label rounding policies using exact interval arithmetic."""

from decimal import Decimal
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


def _limits(shown, mode, step, ties):
    if mode == "exact":
        return shown, shown, True, True
    half = Decimal(step) / 2
    return shown - half, shown + half, ties == "up", ties == "down"


def _product(amount, count):
    # Both intervals are strictly positive, so the product is monotone in both.
    a, b, ac, bc = amount
    c, d, cc, dc = count
    return a * c, b * d, ac and cc, bc and dc


def _notation(interval):
    low, high, closed_low, closed_high = interval
    left, right = "[" if closed_low else "(", "]" if closed_high else ")"
    return f"{left}{low.normalize():f},{high.normalize():f}{right}"


def _intervals(serving, pair):
    grams, grams_mode, count, count_mode = serving
    weight_rule, count_rule = pair
    return _limits(grams, grams_mode, *weight_rule), _limits(
        count, count_mode, *count_rule
    )


def _build():
    rng = Random(29163)
    packages, servings, policies, declarations = {}, {}, {}, {}
    for serial in rng.sample(range(10000, 99999), 1000):
        package = f"SV{serial}"
        serving, card, net = (f"{rng.getrandbits(36):09x}" for _ in range(3))
        weight_step, count_step = rng.choice((2, 5, 10)), rng.choice((1, 2))
        pair = (
            (weight_step, rng.choice(("up", "down"))),
            (count_step, rng.choice(("up", "down"))),
        )
        grams = Decimal(rng.randint(3, 13) * weight_step)
        count = Decimal(rng.randint(2, 10) * count_step)
        label = (
            grams,
            rng.choice(("exact", "rounded", "rounded")),
            count,
            rng.choice(("exact", "rounded", "rounded")),
        )
        low, high, _, _ = _product(*_intervals(label, pair))
        # Sample separate printed net observations at, within, and outside the serving interval.
        declared = rng.choice(
            (low - 1, low, low, (low + high) / 2, high, high, high + 1)
        )
        packages[package] = serving, card, net
        servings[serving] = package, label
        policies[card] = package, pair
        declarations[net] = declared
    return packages, servings, policies, declarations


PACKAGES, SERVINGS, POLICIES, DECLARATIONS = _build()


def _serving(package):
    ref = PACKAGES[package][0]
    _, (grams, grams_mode, count, count_mode) = SERVINGS[ref]
    return {
        "serving_ref": ref,
        "amount": f"{grams} g ({grams_mode})",
        "count": f"{count} ({count_mode})",
    }


def _rules(package):
    ref = PACKAGES[package][1]
    _, ((weight_step, weight_ties), (count_step, count_ties)) = POLICIES[ref]
    return {
        "rule_ref": ref,
        "weight_rule": f"nearest {weight_step} g, ties {weight_ties}",
        "count_rule": f"nearest {count_step}, ties {count_ties}",
    }


def _net(package):
    ref = PACKAGES[package][2]
    return {"net_ref": ref, "net_g": f"{DECLARATIONS[ref].normalize():f}"}


def _bounds(serving_ref, rule_ref):
    package, serving = SERVINGS[serving_ref]
    other, pair = POLICIES[rule_ref]
    if package != other:
        return {"finding": "rounding card does not apply to these label fields"}
    amount, count = _intervals(serving, pair)
    return {
        "amount_g": _notation(amount),
        "count": _notation(count),
        "total_g": _notation(_product(amount, count)),
    }


def _compare(net_ref, interval_g):
    net = DECLARATIONS[net_ref]
    low, high = map(Decimal, interval_g[1:-1].split(","))
    if not low <= net <= high:
        finding = "outside the serving-derived total"
    elif (net == low and interval_g[0] == "(") or (
        net == high and interval_g[-1] == ")"
    ):
        finding = "equals an excluded endpoint, so is incompatible"
    elif net in (low, high):
        finding = "equals an included endpoint, so is compatible"
    else:
        finding = "strictly inside the serving-derived total, so is compatible"
    return {"finding": finding}


def _cases(rng, count):
    for package in rng.sample(tuple(PACKAGES), count):
        yield {"package": package}


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


PACKAGE = Parameter(("package", "pack_code"))
SERVING_REF = Parameter(("serving_ref", "serving_label_key"))
RULE_REF = Parameter(("rule_ref", "rounding_card_key"))
NET_REF = Parameter(("net_ref", "net_label_key"))
INTERVAL = Parameter(("interval_g", "bracketed_gram_range"))
SERVING = Call("serving", save_as="serving", package="{package}")
RULES = Call("rules", save_as="rules", package="{package}")
NET = Call("net", save_as="net", package="{package}")
BOUNDS = Call(
    "bounds",
    save_as="bounds",
    serving_ref="{serving.serving_ref}",
    rule_ref="{rules.rule_ref}",
)
COMPARE = Call("compare", net_ref="{net.net_ref}", interval_g="{bounds.total_g}")

SCHEMA = Schema(
    "pantry_package_serving_rounding_bounds",
    (
        Tool(
            "serving",
            ("read_serving_print", "serving_label_fields"),
            (
                "Read printed serving mass and count with exact/rounded flags.",
                "Get both serving figures and whether each is rounded.",
            ),
            (PACKAGE,),
        ),
        Tool(
            "rules",
            ("read_toy_rounding_card", "label_tie_policy"),
            (
                "Read supplied serving increments and tie directions.",
                "Look up toy nearest-step rules for mass and count.",
            ),
            (PACKAGE,),
        ),
        Tool(
            "net",
            ("read_exact_printed_net", "net_declaration_lookup"),
            (
                "Read the independent exact package net declaration in grams.",
                "Get the printed net, not serving mass times count.",
            ),
            (PACKAGE,),
        ),
        Tool(
            "bounds",
            ("invert_serving_rounding", "derive_serving_intervals"),
            (
                "Find feasible serving mass, count, and total intervals.",
                "Apply the package's toy rounding card, preserving endpoint inclusion.",
            ),
            (SERVING_REF, RULE_REF),
        ),
        Tool(
            "compare",
            ("check_net_inside_interval", "verify_declared_net"),
            (
                "Compare the net label with a bracketed total interval in grams.",
                "Test a printed net against derived bounds, respecting open endpoints.",
            ),
            (NET_REF, INTERVAL),
        ),
    ),
    (
        _task(
            "read_servings",
            (
                "Read the serving mass and count as printed on {package}. Which are exact?",
                "Give me {package}'s two serving fields and their exact or rounded marks, no math.",
                "What does the serving panel on {package} say for amount and count? Include the rounding flags.",
            ),
            (SERVING,),
            "Serving amount: {serving.amount}; servings per package: {serving.count}.",
        ),
        _task(
            "read_convention",
            (
                "What toy rounding convention goes with {package}, including which way ties go?",
                "Pull the rounding card for {package}; don't calculate any amounts.",
                "Show the supplied nearest-step rules for mass and count for {package}.",
            ),
            (RULES,),
            "Serving mass: {rules.weight_rule}; serving count: {rules.count_rule}. These rules apply only to fields marked rounded.",
        ),
        _task(
            "read_net",
            (
                "What exact net does {package} declare, independently of the serving panel?",
                "Read the printed net weight on {package}, without multiplying any serving figures.",
                "I only need the net declaration for {package}, not a computed total.",
            ),
            (NET,),
            "The net declaration is {net.net_g} g.",
        ),
        _task(
            "compute_bounds",
            (
                "Using {package}'s toy rounding card, give the possible serving mass, count and combined total. Show which endpoints are included.",
                "Turn {package}'s serving figures into ranges under its supplied rules, including the total; keep exact fields exact.",
                "What intervals do the mass and count on {package} imply under the toy rules, and what interval is their product?",
            ),
            (SERVING, RULES, BOUNDS),
            "Serving mass {bounds.amount_g} g; count {bounds.count}; total {bounds.total_g} g. Brackets include endpoints; parentheses exclude them.",
        ),
        _task(
            "verify_net",
            (
                "Is {package}'s declared net consistent with its serving labels under the supplied toy rounding rules? Check equality at the bounds.",
                "Compare {package}'s exact net label with the possible total behind the serving figures, respecting excluded endpoints.",
                "Audit the net declaration for {package} using its serving labels and rounding card. Say if the net is compatible.",
            ),
            (NET, SERVING, RULES, BOUNDS, COMPARE),
            "The serving-derived total is {bounds.total_g} g. The declared {net.net_g} g is {result.finding}.",
        ),
        _task(
            "hold_net_edit",
            (
                "I may revise the catalog after checking the serving math. For now read the declared net on {package}; no edits.",
                "Don't replace {package}'s catalog weight with serving mass times count. Just look up the current net declaration.",
                "Before I decide what to do about {package}, read its printed net. I haven't approved a catalog change.",
            ),
            (NET,),
            "The package declares {net.net_g} g net. No catalog change was made.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, read)
    for name, read in (
        ("serving", _serving),
        ("rules", _rules),
        ("net", _net),
        ("bounds", _bounds),
        ("compare", _compare),
    )
}
