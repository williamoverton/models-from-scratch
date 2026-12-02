"""Keep recount disagreement separate from variance against a sales close."""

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


def _cases(rng, count, *, basis=None):
    for _ in range(count):
        twenties, fives, singles = (
            rng.randint(2, 13),
            rng.randint(3, 10),
            rng.randint(4, 17),
        )
        counted = 20 * twenties + 5 * fives + singles
        opening = rng.choice((25, 30, 40, 50))
        expected = counted + rng.choice((-8, -3, 0, 0, 4, 10))
        has_net = rng.choice((True, False)) if basis is None else basis
        yield {
            "drawer": rng.choice(("front", "garden", "counter", "market", "express")),
            "tally": f"{twenties}x20 + {fives}x5 + {singles}x1",
            "counted": str(counted),
            "opening": str(opening),
            "cash_net": str(expected - opening) if has_net else "missing",
            "expected": str(expected),
            "first": str(counted + rng.choice((-7, -2, 0, 0, 2, 5))),
        }


def _sum_tally(tally):
    total = 0
    for group in tally.split(" + "):
        count, value = group.split("x")
        total += int(count) * int(value)
    return {"total": total}


def _sales_basis(opening, cash_net):
    if cash_net == "missing":
        return {"status": "net cash sales missing"}
    return {"expected": int(opening) + int(cash_net)}


def _recount_check(first, recount):
    finding = "agrees with" if int(first) == int(recount) else "differs from"
    return {"finding": finding}


def _variance(counted, expected):
    delta = int(counted) - int(expected)
    return {
        "variance": format(delta, "+d") if delta else "0",
        "finding": "over" if delta > 0 else "short" if delta < 0 else "balanced",
    }


def _stage(drawer, variance):
    return {"drawer": drawer, "variance": variance, "status": "draft, not posted"}


COUNTED = Parameter(("counted", "cash_count"))
EXPECTED = Parameter(("expected", "sales_expected_cash"))
TOOLS = (
    Tool(
        "tally",
        ("total_bill_tally", "sum_drawer_notes"),
        ("Add bill counts by denomination.", "Get counted dollars from a bill tally."),
        (Parameter(("tally", "denomination_counts")),),
    ),
    Tool(
        "basis",
        ("read_sales_basis", "expected_drawer_cash"),
        (
            "Add opening cash and net cash sales, if available.",
            "Get expected close cash or identify missing sales basis.",
        ),
        (
            Parameter(("opening", "opening_float")),
            Parameter(("cash_net", "net_cash_sales")),
        ),
    ),
    Tool(
        "recount",
        ("compare_drawer_counts", "check_recount"),
        (
            "Compare two physical counts, not sales.",
            "Report whether a recount agrees with the first count.",
        ),
        (Parameter(("first", "first_count")), Parameter(("recount", "second_count"))),
    ),
    Tool(
        "variance",
        ("signed_cash_variance", "compare_to_sales"),
        (
            "Compute counted cash minus expected cash.",
            "Report signed cash variance against the sales basis.",
        ),
        (COUNTED, EXPECTED),
    ),
    Tool(
        "stage",
        ("stage_drawer_variance", "save_close_draft"),
        (
            "Save a signed variance draft without posting.",
            "Stage unposted drawer variance for review.",
        ),
        (Parameter(("drawer", "till")), Parameter(("variance", "signed_difference"))),
    ),
)

CLOSE = User(
    (
        "Close review for {drawer}: counted ${counted}, float ${opening}, net cash sales {cash_net}. If expected cash is available, stage counted minus expected; otherwise tell me what's missing. Don't post.",
        "For {drawer}, use opening ${opening} and net cash sales {cash_net} against the ${counted} count. Leave a signed variance draft only if the expected total is known.",
        "Can you prep an unposted variance for {drawer}? Count ${counted}; opening ${opening}; net cash sales {cash_net}. Without the sales basis, just report the gap.",
    )
)
SALES = Call("basis", opening="{opening}", cash_net="{cash_net}", save_as="sales")

SCHEMA = Schema(
    "local_shop_cash_drawer_variance",
    TOOLS,
    (
        Task(
            "stage_based_variance",
            (
                (
                    CLOSE,
                    SALES,
                    Call(
                        "variance",
                        counted="{counted}",
                        expected="{sales.expected}",
                        save_as="difference",
                    ),
                    Call("stage", drawer="{drawer}", variance="{difference.variance}"),
                    Assistant(
                        (
                            "{result.drawer}: {result.variance} dollars (counted minus expected; {difference.finding}). {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, basis=True),
        ),
        Task(
            "withhold_without_basis",
            (
                (
                    CLOSE,
                    SALES,
                    Assistant(
                        (
                            "No variance staged: {sales.status}. Get the cash sales close first; another count can't supply it.",
                        )
                    ),
                ),
            ),
            partial(_cases, basis=False),
        ),
        Task(
            "read_tally",
            (
                (
                    User(
                        (
                            "How much cash is in this {drawer} count: {tally}? Just total the bills.",
                            "For {drawer}, add up the denomination tally {tally}. No sales check.",
                            "Subtotal the bills for {drawer}: {tally}. Don't estimate expected cash.",
                        )
                    ),
                    Call("tally", tally="{tally}"),
                    Assistant(("Physical tally for {drawer}: ${result.total}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_recount",
            (
                (
                    User(
                        (
                            "First count was ${first}; the separate recount was ${counted}. Do they agree? No sales figures yet.",
                            "Check whether the ${counted} recount matches the ${first} initial count. Don't call this a sales variance.",
                            "At {drawer}, the first count was ${first} and the second count was ${counted}. Is there a count discrepancy?",
                        )
                    ),
                    Call("recount", first="{first}", recount="{counted}"),
                    Assistant(
                        (
                            "The recount {result.finding} the first count. This doesn't establish a sales variance.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_variance",
            (
                (
                    User(
                        (
                            "Cash count ${counted}; sales close expects ${expected}. Give me the signed variance, don't save it.",
                            "Expected cash is ${expected}; counted ${counted}. Report counted minus expected only.",
                            "How far over or short is ${counted} counted against ${expected} expected? No draft.",
                        )
                    ),
                    Call("variance", counted="{counted}", expected="{expected}"),
                    Assistant(
                        (
                            "Counted minus expected: {result.variance} dollars ({result.finding}). Nothing staged.",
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
    "tally": (direct_case, _sum_tally),
    "basis": (direct_case, _sales_basis),
    "recount": (direct_case, _recount_check),
    "variance": (direct_case, _variance),
    "stage": (direct_case, _stage),
}
