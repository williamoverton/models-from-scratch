from decimal import Decimal, ROUND_HALF_UP
from statistics import median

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
    names = ("Cedar", "Harbor", "Meadow", "Summit", "Willow", "Valley")
    for _ in range(count):
        plans = rng.sample(names, 3)
        costs = rng.sample(range(40, 201), 3)
        yield {
            "options": "; ".join(
                f"{plan}: ${cost}" for plan, cost in zip(plans, costs)
            ),
            "choices": list(zip(plans, costs)),
        }


def prepare(*, task_id, case):
    plan, _ = min(case["choices"], key=lambda choice: choice[1])
    return Decision(fields=case, arguments={"plan": plan})


def resolve(plan):
    return f"Selected plan: {plan}."


EXIT_FEES = {
    "Cedar": "0.00",
    "Harbor": "45.00",
    "Meadow": "25.00",
    "Summit": "60.00",
    "Willow": "15.00",
    "Valley": "35.00",
}

RENEWAL_TERMS = {
    "Cedar": "Rolls onto a monthly plan unless another fixed term is chosen",
    "Harbor": "Ends after twelve months unless the customer opts in again",
    "Meadow": "Renews for six months unless canceled 30 days before expiry",
    "Summit": "Automatically renews monthly with 14 days' notice of price changes",
}


def quote_median_cases(rng, count):
    for _ in range(count):
        count_quotes = rng.randint(3, 6)
        plans = rng.sample(tuple(EXIT_FEES), count_quotes)
        costs = rng.sample(range(40, 201), count_quotes)
        yield {
            "quotes": "; ".join(f"{name}: ${cost}" for name, cost in zip(plans, costs))
        }


def exit_fee_cases(rng, count):
    for _ in range(count):
        yield {"plan": rng.choice(tuple(EXIT_FEES))}


def renewal_cases(rng, count):
    for _ in range(count):
        yield {"plan_name": rng.choice(tuple(RENEWAL_TERMS))}


def daily_cost_cases(rng, count):
    for _ in range(count):
        cents = rng.randint(1000, 20000)
        yield {
            "total_cost": f"{cents // 100}.{cents % 100:02d}",
            "billing_days": str(rng.randrange(28, 32)),
        }


def resolve_calculate_plan_cost_median(quotes):
    costs = [Decimal(item.split(": $", 1)[1]) for item in quotes.split("; ")]
    return f"{median(costs):.2f}"


def resolve_get_plan_exit_fee(plan):
    return EXIT_FEES[plan]


def resolve_read_plan_renewal_terms(plan_name):
    return RENEWAL_TERMS[plan_name]


def resolve_compute_plan_daily_equivalent(total_cost, billing_days):
    daily = Decimal(total_cost) / Decimal(billing_days)
    return str(daily.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


SCHEMA = Schema(
    id="energy_select_lowest_cost_plan",
    tools=(
        Tool(
            id="energy_select_lowest_cost_plan",
            names=(
                "report_cheapest_energy_plan",
                "identify_lowest_plan",
                "record_selected_energy_plan",
                "confirm_plan_choice",
                "report_chosen_plan",
                "acknowledge_energy_plan",
                "select_plan_by_name",
                "record_plan_identifier",
                "confirm_selected_plan",
                "report_energy_plan_choice",
            ),
            descriptions=(
                "Report the selected energy plan identifier.",
                "Acknowledge the chosen energy plan.",
                "Record the supplied plan name.",
                "Confirm the selected energy plan.",
                "Report the plan chosen for its cost.",
                "Acknowledge the provided plan identifier.",
                "Record which energy plan was selected.",
                "Confirm the named plan choice.",
                "Select the supplied energy plan.",
                "Report the chosen plan name.",
            ),
            parameters=(Parameter(names=("plan", "plan_name")),),
        ),
        Tool(
            id="get_plan_exit_fee",
            names=("get_plan_exit_fee",),
            descriptions=("Find the early termination fee for one plan.",),
            parameters=(Parameter(("plan",)),),
        ),
        Tool(
            id="calculate_plan_cost_median",
            names=("calculate_plan_cost_median",),
            descriptions=("Calculate the median quoted plan cost.",),
            parameters=(Parameter(("quotes",)),),
        ),
        Tool(
            id="read_plan_renewal_terms",
            names=("read_plan_renewal_terms",),
            descriptions=("Read renewal terms for a named plan.",),
            parameters=(Parameter(("plan_name",)),),
        ),
        Tool(
            id="compute_plan_daily_equivalent",
            names=("compute_plan_daily_equivalent",),
            descriptions=("Spread one plan's quoted total over its billed days.",),
            parameters=(
                Parameter(("total_cost",)),
                Parameter(("billing_days",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="select",
            traces=(
                (
                    User(
                        (
                            "Which energy plan has the lowest total cost? {options}.",
                            "Choose the cheapest plan by its stated total: {options}.",
                            "Select the energy plan with the smallest total cost from {options}.",
                            "Compare these energy plans by total cost and pick the least expensive: {options}.",
                            "Which plan costs least overall among {options}?",
                            "From the listed totals, choose the lowest-cost energy plan: {options}.",
                            "Find and select the cheapest energy plan based on these total costs: {options}.",
                            "Energy plan totals are {options}. Which is the least expensive?",
                            "Pick the plan with the minimum stated total: {options}.",
                            "Among {options}, identify the energy plan with the lowest total price.",
                            "Please select the energy plan costing the least in total: {options}.",
                            "Review the total costs {options} and choose the cheapest plan.",
                        )
                    ),
                    Call("energy_select_lowest_cost_plan"),
                    Assistant(("{result}", "The choice is confirmed. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="median_cost",
            traces=(
                (
                    User(
                        (
                            "What’s the median quoted total across these plans: {quotes}?",
                            "Find the middle price in {quotes}; if there are two middle quotes, average them.",
                        )
                    ),
                    Call("calculate_plan_cost_median"),
                    Assistant(("The median quote is ${result}.",)),
                ),
            ),
            cases=quote_median_cases,
        ),
        Task(
            id="exit_fee",
            traces=(
                (
                    User(
                        (
                            "How much does it cost to leave the sample {plan} plan before its term ends?",
                            "What early termination charge does the sample contract for {plan} list?",
                        )
                    ),
                    Call("get_plan_exit_fee"),
                    Assistant(("The early exit fee is ${result}.",)),
                ),
            ),
            cases=exit_fee_cases,
        ),
        Task(
            id="renewal_terms",
            traces=(
                (
                    User(
                        (
                            "What happens when the sample {plan_name} plan reaches the end of its term?",
                            "Read the end-of-term renewal conditions listed for {plan_name} in the sample plan guide.",
                        )
                    ),
                    Call("read_plan_renewal_terms"),
                    Assistant(("The renewal terms say: {result}.",)),
                ),
            ),
            cases=renewal_cases,
        ),
        Task(
            id="daily_cost",
            traces=(
                (
                    User(
                        (
                            "An energy plan costs ${total_cost} for {billing_days} billed days. What is the equivalent daily price, rounded to cents?",
                            "Spread ${total_cost} across the {billing_days} days in the quote; what is that per day to the nearest cent?",
                        )
                    ),
                    Call("compute_plan_daily_equivalent"),
                    Assistant(("That is ${result} per billed day.",)),
                ),
            ),
            cases=daily_cost_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_select_lowest_cost_plan": (prepare, resolve),
    "calculate_plan_cost_median": (direct_case, resolve_calculate_plan_cost_median),
    "get_plan_exit_fee": (direct_case, resolve_get_plan_exit_fee),
    "read_plan_renewal_terms": (direct_case, resolve_read_plan_renewal_terms),
    "compute_plan_daily_equivalent": (
        direct_case,
        resolve_compute_plan_daily_equivalent,
    ),
}
