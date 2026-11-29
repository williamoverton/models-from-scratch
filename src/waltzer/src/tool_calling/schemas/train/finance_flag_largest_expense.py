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
        ids = rng.sample([f"EXP-{number}" for number in range(100, 200)], 3)
        amounts = rng.sample(range(20, 1001), 3)
        yield {
            "expenses": ", ".join(
                f"{expense}=${amount}" for expense, amount in zip(ids, amounts)
            )
        }


def prepare(*, task_id, case):
    expenses = (entry.split("=$") for entry in case["expenses"].split(", "))
    expense, _ = max(expenses, key=lambda entry: int(entry[1]))
    return Decision(fields=case, arguments={"expense": expense})


def resolve(expense):
    return f"Flagged expense: {expense}."


def amounts_cases(rng, count):
    for _ in range(count):
        yield {
            "amounts": ", ".join(
                str(rng.randint(20, 1000)) for _ in range(rng.randint(3, 6))
            )
        }


def cases_count_expenses_above_limit(rng, count):
    for case in amounts_cases(rng, count):
        limit = rng.choice(case["amounts"].split(", ") + ["20", "1000"])
        yield {**case, "limit": limit}


def resolve_count_expenses_above_limit(amounts, limit):
    return str(sum(Decimal(amount) > Decimal(limit) for amount in amounts.split(", ")))


def resolve_average_expense_amounts(amounts):
    values = [Decimal(amount) for amount in amounts.split(", ")]
    return f"${sum(values) / len(values):.2f}"


def cases_flag_oldest_expense_claim(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 200), 3)
        days = rng.sample(range(1, 31), 3)
        yield {
            "dated_claims": ", ".join(
                f"EXP-{claim}=2026-06-{day:02d}" for claim, day in zip(ids, days)
            )
        }


def resolve_flag_oldest_expense_claim(dated_claims):
    claim, _ = min(
        (entry.split("=") for entry in dated_claims.split(", ")),
        key=lambda entry: entry[1],
    )
    return f"Flagged claim: {claim}."


def cases_mark_expense_missing_receipt(rng, count):
    statuses = ("not uploaded", "not attached", "not provided", "verified", "uploaded")
    for _ in range(count):
        yield {
            "expense_id": f"EXP-{rng.randint(100, 999)}",
            "receipt_status": rng.choice(statuses),
        }


def resolve_mark_expense_missing_receipt(expense_id, receipt_status):
    if receipt_status in {"verified", "uploaded"}:
        return f"No missing-receipt flag for {expense_id}: receipt {receipt_status}."
    return f"Flagged {expense_id} for a missing receipt ({receipt_status})."


SCHEMA = Schema(
    id="finance_flag_largest_expense",
    tools=(
        Tool(
            id="finance_flag_largest_expense",
            names=(
                "flag_expense",
                "mark_expense_for_review",
                "flag_expense_for_review",
                "mark_expense",
                "record_expense_flag",
                "flag_expense_by_id",
                "mark_expense_id_for_review",
                "register_expense_flag",
                "set_expense_review_flag",
                "identify_flagged_expense",
            ),
            descriptions=(
                "Flag the specified expense for review.",
                "Mark an expense by its ID.",
                "Flag the given expense identifier for review.",
                "Record a review flag for the supplied expense.",
                "Mark the specified expense as flagged.",
                "Return confirmation of the expense selected for flagging.",
                "Flag an expense using its identifier.",
                "Register the specified expense for review.",
                "Mark the given expense ID for review.",
                "Identify the expense that has been flagged.",
            ),
            parameters=(Parameter(names=("expense", "expense_id")),),
        ),
        Tool(
            id="mark_expense_missing_receipt",
            names=("mark_expense_missing_receipt",),
            descriptions=("Flag an expense whose receipt is missing.",),
            parameters=(
                Parameter(("expense_id",)),
                Parameter(("receipt_status",)),
            ),
        ),
        Tool(
            id="average_expense_amounts",
            names=("average_expense_amounts",),
            descriptions=("Report the mean of a list of expense amounts.",),
            parameters=(Parameter(("amounts",)),),
        ),
        Tool(
            id="count_expenses_above_limit",
            names=("count_expenses_above_limit",),
            descriptions=(
                "Count expenses above a stated amount without identifying them.",
            ),
            parameters=(
                Parameter(("amounts",)),
                Parameter(("limit",)),
            ),
        ),
        Tool(
            id="flag_oldest_expense_claim",
            names=("flag_oldest_expense_claim",),
            descriptions=("Flag the expense claim with the earliest submission date.",),
            parameters=(Parameter(("dated_claims",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Expense amounts are {expenses}. Flag the expense with the largest amount.",
                            "From {expenses}, mark the highest-dollar expense for review.",
                            "Compare {expenses} and flag the expense with the greatest amount for review.",
                            "Which expense is largest in {expenses}? Flag it for review.",
                            "Flag the highest-value expense from these amounts: {expenses}.",
                            "Review {expenses} and mark the expense with the largest dollar amount.",
                            "Find and flag the most expensive entry in {expenses}.",
                            "From the expense amounts {expenses}, flag the one with the maximum value.",
                            "Identify the largest expense by amount and mark it for review: {expenses}.",
                            "Please flag the expense with the highest listed amount: {expenses}.",
                            "Select and flag the largest dollar expense among {expenses}.",
                            "Using {expenses}, mark the expense whose amount is greatest for review.",
                        )
                    ),
                    Call("finance_flag_largest_expense"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_expenses_above_limit",
            traces=(
                (
                    User(
                        (
                            "How many listed dollar amounts are strictly above ${limit}: {amounts}? Give only the count; don’t flag anything.",
                            "Count the expenses that exceed ${limit} in this dollar list: {amounts}. Exclude amounts equal to the limit.",
                        )
                    ),
                    Call("count_expenses_above_limit"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_expenses_above_limit,
        ),
        Task(
            id="average_expense_amounts",
            traces=(
                (
                    User(
                        (
                            "What is the arithmetic mean of these expenses in dollars: {amounts}? Round to cents.",
                            "Average these dollar amounts to two decimal places: {amounts}. Do not flag any expense.",
                        )
                    ),
                    Call("average_expense_amounts"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=amounts_cases,
        ),
        Task(
            id="flag_oldest_expense_claim",
            traces=(
                (
                    User(
                        (
                            "Flag the claim with the earliest submission date: {dated_claims}.",
                            "Which claim was submitted first? Mark that claim from these dated entries: {dated_claims}.",
                        )
                    ),
                    Call("flag_oldest_expense_claim"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_flag_oldest_expense_claim,
        ),
        Task(
            id="mark_expense_missing_receipt",
            traces=(
                (
                    User(
                        (
                            "Expense {expense_id} has receipt status `{receipt_status}`. Flag it only if the receipt is missing.",
                            "The intake system shows `{receipt_status}` for {expense_id}. Apply a missing-receipt flag only when appropriate.",
                        )
                    ),
                    Call("mark_expense_missing_receipt"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_mark_expense_missing_receipt,
        ),
    ),
)


SIMULATIONS = {
    "finance_flag_largest_expense": (prepare, resolve),
    "count_expenses_above_limit": (direct_case, resolve_count_expenses_above_limit),
    "average_expense_amounts": (direct_case, resolve_average_expense_amounts),
    "flag_oldest_expense_claim": (direct_case, resolve_flag_oldest_expense_claim),
    "mark_expense_missing_receipt": (direct_case, resolve_mark_expense_missing_receipt),
}
