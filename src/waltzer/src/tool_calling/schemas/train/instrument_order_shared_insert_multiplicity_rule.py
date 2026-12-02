"""Reconcile order, family and bench-scoped insert quantities in local worksheets."""

from functools import partial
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


def _basis(mode, bench):
    return f"per unit at {bench}" if mode == "scope" else f"per {mode}"


def _quantity(mode, bench, rate, lines):
    if mode == "scope":
        return rate * sum(
            quantity for _, station, quantity in lines if station == bench
        )
    if mode == "family":
        return rate * len({family for family, _, _ in lines})
    return rate


def _fixtures():
    rng = Random(39042)
    orders = {}
    for order in map(str, rng.sample(range(1000, 9999), 420)):
        rule = f"R{rng.randrange(10000, 99999)}"
        insert = rng.choice(
            ("care card", "return slip", "setup guide", "warranty leaflet")
        )
        families = rng.sample(
            ("keys", "strings", "brass", "reeds", "percussion"), rng.randint(2, 3)
        )
        benches = rng.sample(("oak", "ash", "elm", "yew"), 2)
        pairs = [
            (families[0], benches[0]),
            (families[0], benches[1]),
            (families[1], benches[1]),
        ]
        if rng.randrange(2):
            pairs.append((families[1], benches[0]))
        if len(families) == 3:
            pairs.append((families[2], rng.choice(benches)))
        rng.shuffle(pairs)
        lines = [(family, station, rng.randint(1, 5)) for family, station in pairs]
        mode = rng.choice(("order", "family", "scope"))
        bench = rng.choice(benches)
        rate = rng.randint(1, 3)
        observed_mode, observed_bench = mode, bench
        if rng.randrange(3) == 0:
            other_rules = [
                ("order", bench),
                ("family", bench),
                *(("scope", b) for b in benches),
            ]
            other_rules.remove((mode, bench))
            observed_mode, observed_bench = rng.choice(other_rules)
        # The handwritten basis field and the posted tally can drift separately.
        posted = _quantity(mode, bench, rate, lines)
        if rng.randrange(3) == 0:
            posted += rng.choice((-1, 1, 2))
        orders[order] = (
            rule,
            insert,
            mode,
            bench,
            rate,
            lines,
            _basis(observed_mode, observed_bench),
            posted,
        )
    return orders


ORDERS = _fixtures()


def _policy(order):
    rule, insert, mode, bench, rate, _, _, _ = ORDERS[order]
    return {"rule": rule, "insert": insert, "basis": _basis(mode, bench), "rate": rate}


def _lines(order):
    return {
        "lines": ", ".join(
            f"{family}/{bench}×{quantity}"
            for family, bench, quantity in ORDERS[order][5]
        )
    }


def _expected(order, rule):
    bound_rule, _, mode, bench, rate, lines, _, _ = ORDERS[order]
    if rule != bound_rule:
        return {"error": "This rule is not bound to the order."}
    if mode == "scope":
        quantities = [quantity for _, station, quantity in lines if station == bench]
        basis_count = sum(quantities)
        evidence = f"{bench} units: {'+'.join(map(str, quantities))}={basis_count}"
    elif mode == "family":
        families = sorted({family for family, _, _ in lines})
        basis_count = len(families)
        evidence = f"{basis_count} distinct families ({', '.join(families)})"
    else:
        basis_count = 1
        evidence = "one order"
    return {"quantity": _quantity(mode, bench, rate, lines), "evidence": evidence}


def _posted(order):
    *_, basis, quantity = ORDERS[order]
    return {"basis": basis, "quantity": quantity}


def _cases(rng, count, *, audit=False):
    for order in rng.sample(list(ORDERS), count):
        rule, insert, mode, bench, rate, lines, posted_basis, posted_quantity = ORDERS[
            order
        ]
        case = {"order": order, "rule": rule, "insert": insert}
        if audit:
            basis_ok = _basis(mode, bench) == posted_basis
            quantity_ok = _quantity(mode, bench, rate, lines) == posted_quantity
            case["comparison"] = {
                (True, True): "Basis and quantity both agree.",
                (
                    False,
                    True,
                ): "Quantity matches by itself; the recorded basis is wrong.",
                (True, False): "Basis agrees but the recorded quantity is wrong.",
                (False, False): "Both the recorded basis and quantity are wrong.",
            }[basis_ok, quantity_ok]
        yield case


def _task(name, prompts, calls, reply, *, audit=False):
    return Task(
        name,
        ((User(prompts), *calls, Assistant((reply,))),),
        partial(_cases, audit=audit),
    )


ORDER = Parameter(("order", "instrument_order"))
RULE = Parameter(("rule", "rule_ref"))
POLICY = Call("policy", save_as="policy", order="{order}")
SCHEMA = Schema(
    "instrument_order_shared_insert_multiplicity_rule",
    tools=(
        Tool(
            "policy",
            ("read_insert_rule", "insert_policy_card"),
            (
                "Read the bound insert basis and rate for the order.",
                "Fetch the order's insert rule and its reference.",
            ),
            (ORDER,),
        ),
        Tool(
            "lines",
            ("read_insert_line_quantities", "order_bench_lines"),
            (
                "List order quantities by instrument family and bench.",
                "Read the family, bench and unit count of the source lines.",
            ),
            (ORDER,),
        ),
        Tool(
            "expected",
            ("calculate_insert_total", "apply_insert_basis"),
            (
                "Calculate the required insert count under a bound rule.",
                "Evaluate the rule against order lines without changing anything.",
            ),
            (ORDER, RULE),
        ),
        Tool(
            "posted",
            ("read_posted_insert_count", "insert_ledger_readback"),
            (
                "Read the clerk's independently posted basis and count.",
                "Show what was recorded, not what the rule prescribes.",
            ),
            (ORDER,),
        ),
        Tool(
            "note",
            ("read_insert_handoff", "insert_handoff_note"),
            (
                "Read the insert handoff note for an order.",
                "Get the informal desk note, not the approved rule.",
            ),
            (ORDER,),
        ),
    ),
    tasks=(
        _task(
            "policy",
            (
                "What is the official insert rule for {order}?",
                "For {order}, read the insert rate and what it is counted against.",
                "Show me the approved basis for the insert on order {order}, not the posted tally.",
            ),
            (POLICY,),
            "Rule {policy.rule}: {policy.rate} × {policy.insert} {policy.basis}.",
        ),
        _task(
            "source_quantities",
            (
                "Show the instrument line quantities for {order}, with family and bench.",
                "For {order}, I need the source line counts, not an insert calculation.",
                "Read each family/bench quantity in order {order}.",
            ),
            (Call("lines", order="{order}"),),
            "Family/bench × units: {result.lines}.",
        ),
        _task(
            "expected_count",
            (
                "Using rule {rule}, how many of the {insert} insert does {order} require?",
                "Calculate the insert quantity for order {order} under {rule}; show the counted basis.",
                "For {order}, apply its rule {rule} to determine the insert total, not the ledger number.",
            ),
            (Call("expected", order="{order}", rule="{rule}"),),
            "Required quantity: {result.quantity} ({result.evidence}).",
        ),
        _task(
            "posted_count",
            (
                "What insert basis and quantity did the desk actually post for {order}?",
                "Read back the recorded insert entry for {order} without recalculating it.",
                "Show the insert ledger for {order}; I only want what was entered.",
            ),
            (Call("posted", order="{order}"),),
            "The ledger records {result.quantity}, on a {result.basis} basis.",
        ),
        _task(
            "verify",
            (
                "Check both the basis and number posted for {order} against the official insert requirement.",
                "Audit order {order}: does its insert entry agree with the rule and line quantities? Don't amend it.",
                "Reconcile the rule and insert ledger for {order}, including cases where only the number agrees.",
            ),
            (
                POLICY,
                Call(
                    "expected",
                    save_as="expected",
                    order="{order}",
                    rule="{policy.rule}",
                ),
                Call("posted", order="{order}"),
            ),
            "Required {expected.quantity} ({policy.basis}; {expected.evidence}). Posted {result.quantity} ({result.basis}). {comparison}",
            audit=True,
        ),
        _task(
            "desk_note",
            (
                "Show the insert handoff note for {order}, not the rule or posted quantity.",
                "Did the desk leave an informal insert note for order {order}?",
                "Read the packing desk's insert reminder for {order}.",
            ),
            (Call("note", order="{order}"),),
            "{result.note}",
        ),
    ),
    offer_all_tools=True,
)


def _note(order):
    _, insert, _, _, _, lines, _, _ = ORDERS[order]
    if len(lines) == 3:
        return {
            "note": f"Leave the {insert} tally on the shared desk until the split lines are checked."
        }
    return {
        "note": f"Keep the {insert} tally with the common worksheet, not a single bench slip."
    }


SIMULATIONS = {
    "policy": (direct_case, _policy),
    "lines": (direct_case, _lines),
    "expected": (direct_case, _expected),
    "posted": (direct_case, _posted),
    "note": (direct_case, _note),
}
