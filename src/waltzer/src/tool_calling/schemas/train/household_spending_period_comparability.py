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


def _build_register():
    rng = Random(5463)
    register = {}
    for _ in range(160):
        ref = f"{rng.randrange(16**12):012x}"
        days = rng.choice((7, 14, 28))
        issue = rng.choice(("none", "none", "gap", "length"))
        days_b = days + 3 if issue == "length" else days
        missing = rng.randint(1, days - 1) if issue == "gap" else 0
        targets = [rng.randint(36, 200), rng.randint(36, 200)]
        imports = []
        for total in targets:
            total += rng.choice((0, 0, 0, 0, 4))
            refund = rng.randint(3, 18)
            first = rng.randint(12, 35)
            rows = [
                ("k", first),
                ("m", total + refund - first),
                ("p", -refund),
                ("k", first),
            ]
            rng.shuffle(rows)
            imports.append(" ".join(f"{key}={value}" for key, value in rows))
        # A separate statement feed can reflect a different posting cutoff.
        statement = targets[0] + rng.choice((0, 0, 0, -6, 8))
        register[ref] = (days, days_b, missing, tuple(imports), statement)
    return register


REGISTER = _build_register()


def _coverage(book):
    days_a, days_b, missing, _, _ = REGISTER[book]
    return {"A": f"{days_a}/{days_a} days", "B": f"{days_b - missing}/{days_b} days"}


def _read(book, span):
    imports = REGISTER[book][3]
    return " | ".join(imports["AB".index(label)] for label in span)


def _totals(rows):
    result = {}
    for index, group in enumerate(rows.split(" | "), 1):
        amounts = dict(entry.split("=", 1) for entry in group.split())
        result[f"net{index}"] = sum(map(int, amounts.values()))
    if len(result) == 2:
        result["change"] = result["net2"] - result["net1"]
    return result


def _statement(book):
    return {"net": REGISTER[book][4]}


def _reconcile(imported, statement):
    difference = int(imported) - int(statement)
    return {"status": "agree" if difference == 0 else "disagree", "gap": difference}


def _cases(rng, count, *, comparable=None):
    refs = tuple(
        ref
        for ref, (days_a, days_b, missing, _, _) in REGISTER.items()
        if comparable is None or comparable == (days_a == days_b and not missing)
    )
    for _ in range(count):
        yield {"book": rng.choice(refs)}


BOOK = Parameter(("book", "ledger_ref"))
COVERAGE = Call("coverage", save_as="cover", book="{book}")
PAIR = Call("imports", save_as="raw", book="{book}", span="AB")
FIRST = Call("imports", save_as="raw", book="{book}", span="A")
NET = Call("net", save_as="totals", rows="{raw}")
STATEMENT = Call("statement", save_as="bank", book="{book}")
COMPARE = User(
    (
        "For {book}, check the coverage before comparing net spending in A then B. Only compare equal, fully covered spans.",
        "Did spending change from A to B in {book}? First make sure both spans are complete and the same length; use net spending.",
        "Budget review for {book}: screen A and B for equal, complete coverage, then give the net change only if they pass.",
    )
)

SCHEMA = Schema(
    "household_spending_period_comparability",
    (
        Tool(
            "coverage",
            ("span_coverage", "ledger_days"),
            (
                "Read observed/expected days for ledger spans A and B.",
                "Check calendar length and import completeness.",
            ),
            (BOOK,),
        ),
        Tool(
            "imports",
            ("read_imports", "ledger_rows"),
            (
                "Read ID=signed USD; span A, B or AB. AB returns A then B.",
                "Fetch signed USD rows by A, B or AB (A then B); IDs repeat on reimport.",
            ),
            (BOOK, Parameter(("span", "window"))),
        ),
        Tool(
            "net",
            ("net_imports", "sum_spend"),
            (
                "Sum signed rows once per ID per group; change is second minus first.",
                "Deduplicate each group, subtract refunds and calculate net change.",
            ),
            (Parameter(("rows", "signed_rows")),),
        ),
        Tool(
            "statement",
            ("bank_net_a", "statement_spend"),
            (
                "Read bank-reported USD net spending for A.",
                "Get the independent statement total for the first span.",
            ),
            (BOOK,),
        ),
        Tool(
            "reconcile",
            ("reconcile_net", "compare_observations"),
            (
                "Check two signed USD totals; gap is import minus statement.",
                "Compare computed import and bank net amounts; flag disagreement.",
            ),
            (
                Parameter(("imported", "ledger_net")),
                Parameter(("statement", "bank_net")),
            ),
        ),
    ),
    (
        Task(
            "comparable",
            (
                (
                    COMPARE,
                    COVERAGE,
                    PAIR,
                    NET,
                    Assistant(
                        (
                            "Both spans are complete and equal. Net spending: A ${totals.net1}, B ${totals.net2}; B minus A is ${totals.change}.",
                        )
                    ),
                ),
            ),
            partial(_cases, comparable=True),
        ),
        Task(
            "not_comparable",
            (
                (
                    COMPARE,
                    COVERAGE,
                    Assistant(
                        (
                            "A covers {cover.A}; B covers {cover.B}. That fails the equal, complete span check, so I won't report a change.",
                        )
                    ),
                ),
            ),
            partial(_cases, comparable=False),
        ),
        Task(
            "net_a",
            (
                (
                    User(
                        (
                            "Read the imports for span A in {book}. What was net spending after refunds and duplicate imports?",
                            "How much went out net in A for {book}? Count each imported ID once and include refunds.",
                            "For {book}, use span A's import rows to get spending net of refunds, without double-counting reimports.",
                        )
                    ),
                    FIRST,
                    NET,
                    Assistant(("A's net from the imported rows is ${totals.net1}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "bank_a",
            (
                (
                    User(
                        (
                            "What does the bank statement give for span A net spending in {book}?",
                            "I need the bank's own net total for A in {book}, not a sum of the imports.",
                            "Look up {book}'s statement net for A; don't reconcile it yet.",
                        )
                    ),
                    STATEMENT,
                    Assistant(("The bank reports ${bank.net} net for A.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_a",
            (
                (
                    User(
                        (
                            "Audit span A in {book}: calculate the import net, then reconcile it with the bank statement.",
                            "Check whether A in {book} agrees with the bank. Compute the net from its import rows first.",
                            "For {book}, get net A from the imports and verify it against the bank's independent A total.",
                        )
                    ),
                    FIRST,
                    NET,
                    STATEMENT,
                    Call("reconcile", imported="{totals.net1}", statement="{bank.net}"),
                    Assistant(
                        (
                            "A: imports ${totals.net1}, bank ${bank.net}. They {result.status}; import minus bank is ${result.gap}.",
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
    "coverage": (direct_case, _coverage),
    "imports": (direct_case, _read),
    "net": (direct_case, _totals),
    "statement": (direct_case, _statement),
    "reconcile": (direct_case, _reconcile),
}
