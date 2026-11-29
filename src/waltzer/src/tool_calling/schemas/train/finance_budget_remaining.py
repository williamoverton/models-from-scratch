from decimal import Decimal

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        budget = rng.randint(1000, 50000)
        spent = rng.randint(0, budget + 5000)
        yield {"budget": str(budget), "spent": str(spent)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(budget, spent):
    return f"{Decimal(budget) - Decimal(spent):.2f}"


def resolve_compute_budget_consumption(budget, spent):
    return f"{Decimal(spent) * 100 / Decimal(budget):.2f}%"


def cases_project_month_end_spend(rng, count):
    for _ in range(count):
        length = rng.choice((28, 29, 30, 31))
        yield {
            "spent": str(rng.randint(100, 10000)),
            "days_elapsed": str(rng.randint(1, length - 1)),
            "days_in_month": str(length),
        }


def resolve_project_month_end_spend(spent, days_elapsed, days_in_month):
    return f"${Decimal(spent) * int(days_in_month) / int(days_elapsed):.2f}"


def resolve_find_required_budget_increase(budget, spent):
    return f"${max(Decimal(0), Decimal(spent) - Decimal(budget)):.2f}"


def cases_calculate_commitment_share(rng, count):
    for _ in range(count):
        budget = rng.randint(500, 30000)
        yield {"budget": str(budget), "committed": str(rng.randint(0, budget))}


def resolve_calculate_commitment_share(budget, committed):
    return f"{Decimal(committed) * 100 / Decimal(budget):.2f}%"


SCHEMA = Schema(
    id="finance_budget_remaining",
    tools=(
        Tool(
            id="finance_budget_remaining",
            names=(
                "calculate_budget_remaining",
                "subtract_budget_spending",
                "compute_remaining_budget",
                "get_budget_balance",
                "calculate_budget_less_spending",
                "find_remaining_budget",
                "compute_budget_difference",
                "determine_unspent_budget",
                "subtract_spending_from_budget",
                "get_budget_spending_difference",
            ),
            descriptions=(
                "Subtract spending from the budget, retaining a negative result for overspending.",
                "Calculate budget less spending.",
                "Compute the remaining budget as budget minus amount spent.",
                "Find the budget balance without clamping overspending to zero.",
                "Return the difference between the budget and spending.",
                "Calculate how much remains after spending, including negative balances.",
                "Subtract the amount spent from the budget and return the signed result.",
                "Determine the signed budget remainder after expenditures.",
                "Compute a budget balance that can be negative when spending exceeds budget.",
                "Find budget minus spending, formatted to two decimal places.",
            ),
            parameters=(
                Parameter(names=("budget", "budget_amount")),
                Parameter(names=("spent", "amount_spent")),
            ),
        ),
        Tool(
            id="compute_budget_consumption",
            names=("compute_budget_consumption",),
            descriptions=("Report spending as a percentage of the original budget.",),
            parameters=(
                Parameter(("budget",)),
                Parameter(("spent",)),
            ),
        ),
        Tool(
            id="project_month_end_spend",
            names=("project_month_end_spend",),
            descriptions=("Estimate month-end spending from the current daily rate.",),
            parameters=(
                Parameter(("spent",)),
                Parameter(("days_elapsed",)),
                Parameter(("days_in_month",)),
            ),
        ),
        Tool(
            id="find_required_budget_increase",
            names=("find_required_budget_increase",),
            descriptions=("Return the amount that must be added to cover an overrun.",),
            parameters=(
                Parameter(("budget",)),
                Parameter(("spent",)),
            ),
        ),
        Tool(
            id="calculate_commitment_share",
            names=("calculate_commitment_share",),
            descriptions=(
                "Calculate the portion of a budget reserved by a commitment.",
            ),
            parameters=(
                Parameter(("budget",)),
                Parameter(("committed",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="remaining",
            traces=(
                (
                    User(
                        (
                            "The budget is ${budget} and spending is ${spent}. What is the remaining budget? Use a negative amount if overspent.",
                            "Subtract ${spent} spent from the ${budget} budget; retain a negative balance if spending exceeds budget.",
                            "Calculate ${budget} minus ${spent} in spending, keeping the result negative if overspent.",
                            "What is the signed remaining balance on a ${budget} budget after spending ${spent}? Do not clamp overspending to zero.",
                            "A budget of ${budget} has ${spent} spent. Find the remainder, including a negative balance for overspending.",
                            "How much remains from ${budget} after ${spent} is spent? Report a negative amount if over budget.",
                            "Subtract spending of ${spent} from the ${budget} budget and retain any negative result.",
                            "Find the budget balance for ${budget} allocated and ${spent} spent, allowing negative values.",
                            "With ${budget} budgeted and ${spent} spent, calculate the signed budget remainder.",
                            "Compute budget less spending: ${budget} minus ${spent}; if overspent, give the negative balance.",
                            "What is the remaining budget if the allocation is ${budget} and expenditure is ${spent}? Keep overspending negative.",
                            "Determine the signed difference between a ${budget} budget and ${spent} spent.",
                        )
                    ),
                    Call("finance_budget_remaining"),
                    Assistant(
                        (
                            "The remaining budget is ${result}.",
                            "Budget less spending is ${result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="compute_budget_consumption",
            traces=(
                (
                    User(
                        (
                            "We spent ${spent} against an original ${budget} budget. What percentage have we used? Round to two decimals with no cap.",
                            "What percent of the ${budget} starting budget does ${spent} in actual spending represent? Keep any result above 100% and give two decimal places.",
                        )
                    ),
                    Call("compute_budget_consumption"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="project_month_end_spend",
            traces=(
                (
                    User(
                        (
                            "We spent ${spent} over the first {days_elapsed} days of a {days_in_month}-day month. Estimate total spending at the same daily rate.",
                            "If the first {days_elapsed} days cost ${spent}, what will the whole {days_in_month}-day month cost at that pace?",
                        )
                    ),
                    Call("project_month_end_spend"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_project_month_end_spend,
        ),
        Task(
            id="find_required_budget_increase",
            traces=(
                (
                    User(
                        (
                            "How much must we add to our ${budget} budget to cover ${spent} of spending? Give zero if it already covers the spending.",
                            "What is the smallest nonnegative top-up needed for a ${budget} budget given ${spent} in expenses?",
                        )
                    ),
                    Call("find_required_budget_increase"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_commitment_share",
            traces=(
                (
                    User(
                        (
                            "Of the ${budget} budget, ${committed} is reserved for a pending commitment. What percentage is reserved? Give two decimal places.",
                            "A future commitment uses ${committed} of our ${budget} budget. Give its share of the budget as a percentage to two decimals.",
                        )
                    ),
                    Call("calculate_commitment_share"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_calculate_commitment_share,
        ),
    ),
)


SIMULATIONS = {
    "finance_budget_remaining": (prepare, resolve),
    "compute_budget_consumption": (direct_case, resolve_compute_budget_consumption),
    "project_month_end_spend": (direct_case, resolve_project_month_end_spend),
    "find_required_budget_increase": (
        direct_case,
        resolve_find_required_budget_increase,
    ),
    "calculate_commitment_share": (direct_case, resolve_calculate_commitment_share),
}
