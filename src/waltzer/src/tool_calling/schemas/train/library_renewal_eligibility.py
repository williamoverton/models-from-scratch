from datetime import date, timedelta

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
        limit = rng.randint(1, 4)
        yield {
            "renewals": str(rng.randint(0, limit + 1)),
            "limit": str(limit),
            "holds": str(rng.randint(0, 3)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(renewals, limit, holds):
    return (
        "eligible" if int(renewals) < int(limit) and int(holds) == 0 else "not eligible"
    )


MEMBERSHIP_TERMS = {
    "standard": "up to 2 renewals of 14 days",
    "student": "up to 3 renewals of 21 days",
    "visitor": "no renewals",
    "extended": "up to 4 renewals of 28 days",
}


def unused_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "renewals_used": case["renewals"],
            "renewal_limit": case["limit"],
            "holds": case["holds"],
        }


def prepare_unused(*, task_id, case):
    return Decision(
        fields=case,
        arguments={key: case[key] for key in ("renewals_used", "renewal_limit")},
    )


def resolve_unused(renewals_used, renewal_limit):
    return str(max(0, int(renewal_limit) - int(renewals_used)))


def pressure_cases(rng, count):
    for _ in range(count):
        yield {
            "hold_count": str(rng.randint(0, 15)),
            "threshold": str(rng.randint(2, 12)),
        }


def resolve_pressure(hold_count, threshold):
    return "high" if int(hold_count) >= int(threshold) else "low"


def policy_cases(rng, count):
    for _ in range(count):
        yield {"membership_tier": rng.choice(tuple(MEMBERSHIP_TERMS))}


def resolve_policy(membership_tier):
    return MEMBERSHIP_TERMS[membership_tier]


def receipt_cases(rng, count):
    for _ in range(count):
        due = date(2026, 1, 1) + timedelta(days=rng.randrange(500))
        yield {"proposed_due_date": due.isoformat()}


def resolve_receipt(proposed_due_date):
    return f"Proposed new due date: {proposed_due_date}"


SCHEMA = Schema(
    id="library_renewal_eligibility",
    tools=(
        Tool(
            id="library_renewal_eligibility",
            names=(
                "check_loan_renewal",
                "assess_renewal_eligibility",
                "determine_loan_renewal_eligibility",
                "check_library_renewal_rule",
                "evaluate_renewal_eligibility",
                "check_renewal_limit_and_holds",
                "determine_if_loan_renewable",
                "assess_library_loan_renewal",
                "evaluate_loan_renewal_status",
                "check_loan_renewability",
            ),
            descriptions=(
                "A loan is renewable only when renewals used are below the limit and there are no holds.",
                "Check the renewal count and outstanding holds against the stated rule.",
                "Determine renewal eligibility from renewals used, the limit, and the number of holds.",
                "A loan qualifies for renewal if its renewal count is less than the limit and its hold count is zero.",
                "Evaluate whether a loan can be renewed under the stated limit and no-holds rule.",
                "Check whether prior renewals are below the allowed maximum and no holds exist.",
                "Assess a library loan's renewal eligibility using the renewal count, limit, and holds.",
                "Return eligible only for a loan below its renewal limit with zero holds.",
                "Apply the renewal policy to a loan's used renewals and outstanding holds.",
                "Determine whether both renewal conditions are met: fewer renewals than the limit and no holds.",
            ),
            parameters=(
                Parameter(names=("renewals", "renewals_used")),
                Parameter(names=("limit", "renewal_limit")),
                Parameter(names=("holds", "hold_count")),
            ),
        ),
        Tool(
            id="count_unused_renewals",
            names=("count_unused_renewals",),
            descriptions=(
                "Return how many renewals remain under the count limit without considering holds.",
            ),
            parameters=(Parameter(("renewals_used",)), Parameter(("renewal_limit",))),
        ),
        Tool(
            id="classify_hold_pressure",
            names=("classify_hold_pressure",),
            descriptions=("Classify a title's outstanding hold count as low or high.",),
            parameters=(Parameter(("hold_count",)), Parameter(("threshold",))),
        ),
        Tool(
            id="read_member_renewal_policy",
            names=("read_member_renewal_policy",),
            descriptions=(
                "Retrieve the standard renewal terms for a membership tier.",
            ),
            parameters=(Parameter(("membership_tier",)),),
        ),
        Tool(
            id="preview_renewal_receipt",
            names=("preview_renewal_receipt",),
            descriptions=(
                "Generate a sample receipt from a proposed due date without checking eligibility.",
            ),
            parameters=(Parameter(("proposed_due_date",)),),
        ),
    ),
    tasks=(
        Task(
            id="eligibility",
            traces=(
                (
                    User(
                        (
                            "A loan has used {renewals} renewals, with a limit of {limit}, and has {holds} holds. It can be renewed only if used renewals are below the limit and holds are zero. Is it eligible?",
                            "Renewal requires fewer than {limit} prior renewals and no holds. This loan has {renewals} renewals and {holds} holds. Is it eligible?",
                            "Can this loan be renewed? It has {renewals} renewals used, a limit of {limit}, and {holds} holds; eligibility requires fewer renewals than the limit and zero holds.",
                            "Given {renewals} used renewals, a {limit} renewal limit, and {holds} holds, determine eligibility: renewals must be strictly below the limit and holds must be zero.",
                            "The policy permits renewal only with no holds and fewer than {limit} prior renewals. This loan has {holds} holds and {renewals} renewals. Is it eligible?",
                            "Evaluate this loan for renewal: {renewals} renewals used, {limit} allowed, {holds} holds. Both fewer than the limit and zero holds are required.",
                            "With {holds} holds and {renewals} renewals already used out of a limit of {limit}, does the loan qualify? Qualification requires zero holds and usage below the limit.",
                            "Is a loan with {renewals} prior renewals and {holds} holds renewable under a limit of {limit}, when renewals must be below the limit and holds must be zero?",
                            "Apply the renewal rule to {renewals} used renewals, limit {limit}, and {holds} holds: eligible only if usage is strictly below the limit and there are no holds.",
                            "A loan has {holds} holds and has used {renewals} of its {limit} renewal limit. Determine eligibility using the rules: no holds and renewals below the limit.",
                            "Check whether renewal is allowed for {renewals} renewals, limit {limit}, and {holds} holds. The count must be less than the limit and holds must equal zero.",
                            "Under a policy requiring zero holds and renewals used strictly below the limit, is a loan with {renewals} renewals, a {limit} limit, and {holds} holds eligible?",
                        )
                    ),
                    Call("library_renewal_eligibility"),
                    Assistant(
                        (
                            "The loan is {result} for renewal.",
                            "Renewal status: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="unused",
            traces=(
                (
                    User(
                        (
                            "The loan has used {renewals_used} of {renewal_limit} renewals and has {holds} holds. How many renewals remain under the limit, ignoring holds?",
                            "Disregard the {holds} holds. With {renewals_used} renewals already used and a cap of {renewal_limit}, how many are still available by count alone?",
                        )
                    ),
                    Call("count_unused_renewals"),
                    Assistant(
                        (
                            "Remaining under the count limit: {result}.",
                            "There are {result} unused renewals by count alone.",
                        )
                    ),
                ),
            ),
            cases=unused_cases,
        ),
        Task(
            id="pressure",
            traces=(
                (
                    User(
                        (
                            "There are {hold_count} holds. A count of {threshold} or more means high demand. Is hold pressure low or high?",
                            "Classify demand for {hold_count} outstanding holds: high if the count meets or exceeds {threshold}, otherwise low.",
                        )
                    ),
                    Call("classify_hold_pressure"),
                    Assistant(
                        (
                            "Hold pressure is {result}.",
                            "Demand classification: {result}.",
                        )
                    ),
                ),
            ),
            cases=pressure_cases,
        ),
        Task(
            id="policy",
            traces=(
                (
                    User(
                        (
                            "What are the standard renewal terms for a {membership_tier} library membership?",
                            "Look up the renewal allowance and term listed for the {membership_tier} tier.",
                        )
                    ),
                    Call("read_member_renewal_policy"),
                    Assistant(
                        (
                            "The standard terms are {result}.",
                            "Tier renewal policy: {result}.",
                        )
                    ),
                ),
            ),
            cases=policy_cases,
        ),
        Task(
            id="receipt",
            traces=(
                (
                    User(
                        (
                            "Draft a renewal receipt with proposed due date {proposed_due_date}. Do not renew the loan or check eligibility.",
                            "Show the text a renewal receipt would print with {proposed_due_date} as the proposed return deadline. Preview only.",
                        )
                    ),
                    Call("preview_renewal_receipt"),
                    Assistant(
                        (
                            "Receipt preview — {result}.",
                            "The draft would read: {result}.",
                        )
                    ),
                ),
            ),
            cases=receipt_cases,
        ),
    ),
)


SIMULATIONS = {
    "library_renewal_eligibility": (prepare, resolve),
    "count_unused_renewals": (prepare_unused, resolve_unused),
    "classify_hold_pressure": (direct_case, resolve_pressure),
    "read_member_renewal_policy": (direct_case, resolve_policy),
    "preview_renewal_receipt": (direct_case, resolve_receipt),
}
