"""Use exact archived balance inequalities, even when printed examples disagree."""

from operator import ge, gt, le, lt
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


COMPARE = {">=": ge, ">": gt, "<=": le, "<": lt}


def _verdict(symbol, cents, cutoff):
    return "pass" if COMPARE[symbol](cents, cutoff) else "fail"


def _archive():
    rng = Random(370447)
    alerts, examples, ledger = {}, {}, {}
    ref_sets = [rng.sample(range(1000, 9999), 450) for _ in range(3)]
    for notice_no, example_no, entry_no in zip(*ref_sets):
        alert, example, entry = f"F{notice_no}", f"X{example_no}", f"L{entry_no}"
        cutoff = rng.randrange(175, 801)
        symbol = rng.choice(tuple(COMPARE))
        basis = rng.choice(
            ("posted balance before credits", "settled balance after credits")
        )
        alerts[alert] = {
            "cutoff": cutoff,
            "symbol": symbol,
            "basis": basis,
            "example": example,
            "entry": entry,
        }
        cents = cutoff + rng.choice((-2, -1, 0, 0, 0, 1, 2))
        # The example is a separate archive line, sometimes classifying equality by the opposite convention.
        printed_symbol = rng.choice((symbol, symbol, symbol[0]))
        if rng.randrange(4) == 0:
            printed_symbol = {">": ">=", "<": "<=", ">=": ">", "<=": "<"}[symbol]
        printed_cutoff = cutoff + rng.choice((0, 0, 0, 0, -1, 1))
        examples[example] = {
            "cents": cents,
            "printed": _verdict(printed_symbol, cents, printed_cutoff),
        }
        amount = cutoff + rng.choice((-3, 0, 2, 4))
        ledger[entry] = {
            "observation": f"{amount}c ({basis})"
            if rng.randrange(4)
            else "no comparable balance logged"
        }
    return alerts, examples, ledger


ALERTS, EXAMPLES, LEDGER = _archive()


def _condition(row):
    return f"balance {row['symbol']} {row['cutoff']}c"


def _rule(alert):
    row = ALERTS[alert]
    return {"test": _condition(row), "example": row["example"]}


def _evaluate(alert, balance):
    row = ALERTS[alert]
    return {
        "test": _condition(row),
        "verdict": _verdict(row["symbol"], int(balance), row["cutoff"]),
    }


def _example(example):
    return EXAMPLES[example]


def _basis(alert):
    return {"basis": ALERTS[alert]["basis"], "unit": "integer cents"}


def _ledger(entry):
    return LEDGER[entry]


def _cases(rng, count):
    for alert in rng.sample(tuple(ALERTS), count):
        row = ALERTS[alert]
        sample = EXAMPLES[row["example"]]
        expected = _verdict(row["symbol"], sample["cents"], row["cutoff"])
        yield {
            "alert": alert,
            "example_id": row["example"],
            "entry_id": row["entry"],
            "balance": str(row["cutoff"] + rng.choice((-3, -1, 0, 0, 1, 3))),
            "expected": expected,
            "comparison": "agrees with"
            if expected == sample["printed"]
            else "conflicts with",
        }


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


ALERT = Parameter(("alert", "notice"))
SCHEMA = Schema(
    "fictional_fare_alert_threshold_inclusive_example",
    (
        Tool(
            "rule",
            ("read_balance_rule", "threshold_clause"),
            (
                "Read exact archived inequality and its linked example ID.",
                "Find the authoritative threshold and example reference.",
            ),
            (ALERT,),
        ),
        Tool(
            "evaluate",
            ("test_modeled_balance", "apply_cent_cutoff"),
            (
                "Test supplied integer cents against archived inequality.",
                "Compute a modeled pass or fail without using examples.",
            ),
            (ALERT, Parameter(("balance", "balance_cents"))),
        ),
        Tool(
            "example",
            ("read_threshold_example", "printed_balance_case"),
            (
                "Read archived example amount and printed pass/fail label.",
                "Transcribe a published example, not its corrected outcome.",
            ),
            (Parameter(("example", "example_id")),),
        ),
        Tool(
            "basis",
            ("balance_definition", "threshold_units"),
            (
                "Read when balance is measured and in what units.",
                "Find the kind of balance the archived test requires.",
            ),
            (ALERT,),
        ),
        Tool(
            "ledger",
            ("read_balance_entry", "archived_balance_row"),
            (
                "Read an observed balance, if recorded, by entry ID.",
                "Fetch a balance ledger observation without deciding pass or fail.",
            ),
            (Parameter(("entry", "entry_id")),),
        ),
    ),
    (
        Task(
            "reconcile_example",
            (
                (
                    User(
                        (
                            "Does the example linked by fictional alert {alert} follow its exact balance inequality? Read both.",
                            "Audit {alert}: check the linked printed example against the threshold, including the equality boundary.",
                            "Read the rule and linked example for {alert}. If they disagree, use the rule for the model and say so.",
                        )
                    ),
                    Call("rule", save_as="rule_row", alert="{alert}"),
                    Call(
                        "example", save_as="example_row", example="{rule_row.example}"
                    ),
                    Assistant(
                        (
                            "For {example_row.cents}c, {rule_row.test} gives {expected}. That {comparison} the printed "
                            "{example_row.printed}; the exact inequality governs the model.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "evaluate",
            (
                "Would a modeled balance of {balance}c pass the exact test in fictional alert {alert}?",
                "Test {balance} cents under {alert}. Use the written cutoff, not a printed example.",
                "Apply {alert}'s balance inequality to a modeled {balance}c, with no rounding.",
            ),
            "{balance}c under {result.test}: {result.verdict} in the model.",
            alert="{alert}",
            balance="{balance}",
        ),
        _lookup(
            "example",
            (
                "What balance and result does example {example_id} actually print? Don't correct it.",
                "Transcribe archived example {example_id} as written, without testing the rule.",
                "Read the modeled amount and printed judgment in case {example_id}.",
            ),
            "The example prints {result.cents}c and labels it {result.printed}.",
            example="{example_id}",
        ),
        _lookup(
            "basis",
            (
                "What kind of balance does {alert} require? I don't have a balance figure yet.",
                "Can you make a determination from {alert} alone? Check the required measurement and unit; no balance was supplied.",
                "Look up the units and measurement timing of the balance in {alert}; I haven't provided a balance.",
            ),
            "The archive uses {result.basis}, in {result.unit}. No supplied balance means no modeled verdict.",
            alert="{alert}",
        ),
        _lookup(
            "ledger",
            (
                "Read the balance observation in archived ledger entry {entry_id}; don't apply a cutoff.",
                "Did entry {entry_id} record a comparable balance? Report just the observation.",
                "Look up {entry_id} and tell me what balance, if any, the archive actually logged.",
            ),
            "Ledger entry {entry_id}: {result.observation}.",
            entry="{entry_id}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rule": (direct_case, _rule),
    "evaluate": (direct_case, _evaluate),
    "example": (direct_case, _example),
    "basis": (direct_case, _basis),
    "ledger": (direct_case, _ledger),
}
