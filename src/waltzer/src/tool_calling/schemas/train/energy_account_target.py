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
    accounts = ("Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fern", "Grove")
    for _ in range(count):
        names = rng.sample(accounts, 3)
        target = rng.randint(50, 500)
        winner = rng.randrange(3)
        rows = [
            (
                name,
                rng.randint(1, target)
                if i == winner
                else rng.randint(target + 1, target + 100),
            )
            for i, name in enumerate(names)
        ]
        yield {
            "rows": rows,
            "target": target,
            "options": "; ".join(f"{name}: {usage} kWh" for name, usage in rows),
        }


def prepare(*, task_id, case):
    account = next(name for name, usage in case["rows"] if usage <= case["target"])
    return Decision(fields=case, arguments={"account": account})


def resolve(account):
    return f"Marked account: {account}."


BILLING_CYCLE_ENDS = {
    "Aster": "2026-03-05",
    "Birch": "2026-03-12",
    "Cedar": "2026-03-19",
    "Dahlia": "2026-03-31",
}


def over_budget_cases(rng, count):
    for _ in range(count):
        names = rng.sample(tuple(BILLING_CYCLE_ENDS), rng.randint(3, 4))
        target_kwh = rng.randint(50, 500)
        readings = [target_kwh + rng.randint(-20, 20) for _ in names]
        readings[rng.randrange(len(names))] = target_kwh
        accounts = "; ".join(
            f"{name}: {reading} kWh" for name, reading in zip(names, readings)
        )
        yield {"accounts": accounts, "target_kwh": str(target_kwh)}


def billing_cycle_cases(rng, count):
    for _ in range(count):
        yield {"account": rng.choice(tuple(BILLING_CYCLE_ENDS))}


def target_conversion_cases(rng, count):
    for _ in range(count):
        yield {"target_kwh": str(rng.randint(50, 500))}


def savings_cases(rng, count):
    for _ in range(count):
        yield {
            "reduction_kwh": str(rng.randint(1, 200)),
            "unit_rate": f"0.{rng.randrange(8, 40):02d}",
        }


def resolve_count_accounts_over_budget(accounts, target_kwh):
    cap = int(target_kwh)
    return str(
        sum(int(row.split(":", 1)[1].split()[0]) > cap for row in accounts.split(";"))
    )


def resolve_read_account_billing_cycle(account):
    return BILLING_CYCLE_ENDS[account]


def resolve_convert_kwh_target_to_wh(target_kwh):
    return str(1000 * int(target_kwh))


def resolve_estimate_target_savings(reduction_kwh, unit_rate):
    return f"{Decimal(reduction_kwh) * Decimal(unit_rate):.2f}"


SCHEMA = Schema(
    id="energy_account_usage_target",
    tools=(
        Tool(
            id="energy_account_usage_target",
            names=(
                "mark_account_meeting_target",
                "flag_account_by_usage",
                "record_target_account",
                "mark_selected_energy_account",
                "flag_selected_account",
                "acknowledge_usage_account",
                "record_account_identifier",
                "mark_usage_target_account",
                "confirm_target_account",
                "flag_energy_account",
            ),
            descriptions=(
                "Mark an account by its identifier.",
                "Flag the specified account.",
                "Record the selected account identifier.",
                "Acknowledge the account chosen for the usage target.",
                "Mark the supplied energy account.",
                "Flag the named account.",
                "Confirm the selected account identifier.",
                "Record which account was selected.",
                "Mark an identified account for the target.",
                "Report the account to be marked.",
            ),
            parameters=(Parameter(names=("account", "account_id")),),
        ),
        Tool(
            id="read_account_billing_cycle",
            names=("read_account_billing_cycle",),
            descriptions=("Look up the end date of an account's billing cycle.",),
            parameters=(Parameter(("account",)),),
        ),
        Tool(
            id="convert_kwh_target_to_wh",
            names=("convert_kwh_target_to_wh",),
            descriptions=("Express a usage target in watt-hours.",),
            parameters=(Parameter(("target_kwh",)),),
        ),
        Tool(
            id="count_accounts_over_budget",
            names=("count_accounts_over_budget",),
            descriptions=("Count accounts above the usage target.",),
            parameters=(
                Parameter(("accounts",)),
                Parameter(("target_kwh",)),
            ),
        ),
        Tool(
            id="estimate_target_savings",
            names=("estimate_target_savings",),
            descriptions=("Estimate savings from a planned kWh reduction.",),
            parameters=(
                Parameter(("reduction_kwh",)),
                Parameter(("unit_rate",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="target",
            traces=(
                (
                    User(
                        (
                            "Mark the account meeting the usage target of at most {target} kWh: {options}.",
                            "Which account used no more than {target} kWh? Mark it: {options}.",
                            "From {options}, mark the account with usage at or below {target} kWh.",
                            "The target is a maximum of {target} kWh. Mark the account meeting it: {options}.",
                            "Identify and mark the account whose usage does not exceed {target} kWh: {options}.",
                            "Account usage: {options}. Which account meets the inclusive {target} kWh maximum? Mark it.",
                            "Mark the account in {options} that used {target} kWh or less.",
                            "Find the account meeting the at-most-{target}-kWh target and mark it: {options}.",
                            "Given {options}, mark the account whose consumption is no greater than {target} kWh.",
                            "Which account is within the usage limit of {target} kWh, inclusive? Mark it: {options}.",
                            "Select and mark the account at or under {target} kWh from {options}.",
                            "The usage target is no more than {target} kWh. Identify and mark the qualifying account: {options}.",
                        )
                    ),
                    Call("energy_account_usage_target"),
                    Assistant(("{result}", "Done. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="over_budget",
            traces=(
                (
                    User(
                        (
                            "The cap is {target_kwh} kWh. Readings: {accounts}. How many accounts went strictly over the cap?",
                            "Count the accounts above {target_kwh} kWh from this list: {accounts}. Do not count a reading equal to the cap.",
                        )
                    ),
                    Call("count_accounts_over_budget"),
                    Assistant(("Accounts over the cap: {result}.",)),
                ),
            ),
            cases=over_budget_cases,
        ),
        Task(
            id="billing_cycle",
            traces=(
                (
                    User(
                        (
                            "When does the billing cycle close for sample account {account}?",
                            "Find the end date of the current billing period in the sample ledger for {account}.",
                        )
                    ),
                    Call("read_account_billing_cycle"),
                    Assistant(("The cycle ends on {result}.",)),
                ),
            ),
            cases=billing_cycle_cases,
        ),
        Task(
            id="target_wh",
            traces=(
                (
                    User(
                        (
                            "Express the usage cap of {target_kwh} kWh in watt-hours.",
                            "Convert the energy target of {target_kwh} kilowatt-hours into Wh.",
                        )
                    ),
                    Call("convert_kwh_target_to_wh"),
                    Assistant(("The target is {result} Wh.",)),
                ),
            ),
            cases=target_conversion_cases,
        ),
        Task(
            id="savings",
            traces=(
                (
                    User(
                        (
                            "At ${unit_rate} per kWh, how much would cutting usage by {reduction_kwh} kWh save on the energy charge?",
                            "Estimate the dollar savings from using {reduction_kwh} fewer kWh at a fixed rate of ${unit_rate} per kWh.",
                        )
                    ),
                    Call("estimate_target_savings"),
                    Assistant(("The energy-charge savings would be ${result}.",)),
                ),
            ),
            cases=savings_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_account_usage_target": (prepare, resolve),
    "count_accounts_over_budget": (direct_case, resolve_count_accounts_over_budget),
    "read_account_billing_cycle": (direct_case, resolve_read_account_billing_cycle),
    "convert_kwh_target_to_wh": (direct_case, resolve_convert_kwh_target_to_wh),
    "estimate_target_savings": (direct_case, resolve_estimate_target_savings),
}
