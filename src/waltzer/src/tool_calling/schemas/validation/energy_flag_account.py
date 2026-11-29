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
        threshold = rng.randrange(200, 1001)
        accounts = rng.sample(("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir"), 3)
        usage = [
            rng.randrange(0, threshold + 1),
            rng.randrange(0, threshold + 1),
            threshold + rng.randrange(1, 201),
        ]
        rng.shuffle(usage)
        yield {
            "readings": "; ".join(
                f"{account}: {value} kWh" for account, value in zip(accounts, usage)
            ),
            "threshold": str(threshold),
            "choices": list(zip(accounts, usage)),
        }


def prepare(*, task_id, case):
    (account,) = (
        account for account, usage in case["choices"] if usage > int(case["threshold"])
    )
    return Decision(fields=case, arguments={"account": account})


def resolve(account):
    return f"Flagged account: {account}."


def excess_cases(rng, count):
    for i in range(count):
        threshold = rng.randint(120, 850)
        values = [
            threshold,
            threshold if i % 3 == 2 else threshold - rng.randint(1, 100),
        ]
        values.extend(
            threshold + rng.randint(1, 200)
            if j < i % 4
            else threshold - rng.randint(1, 100)
            for j in range(3)
        )
        rng.shuffle(values)
        labels = rng.sample(
            ("Kite", "Loft", "Quay", "Reed", "Sedge", "Vale", "Wren"), len(values)
        )
        readings = "; ".join(
            f"{label}: {value} kWh" for label, value in zip(labels, values)
        )
        yield {"readings": readings, "threshold": str(threshold)}


def readings_by_account(readings):
    for entry in readings.split("; "):
        account, value = entry.split(": ")
        yield account, int(value.removesuffix(" kWh"))


def total_excess(readings, threshold):
    limit = int(threshold)
    return str(sum(max(0, value - limit) for _, value in readings_by_account(readings)))


def exact_threshold_accounts(readings, threshold):
    limit = int(threshold)
    return (
        ", ".join(
            account
            for account, value in readings_by_account(readings)
            if value == limit
        )
        or "none"
    )


METER_HISTORY = {
    "Kite": (341, 380, 295, 430, 410, 353),
    "Quay": (212, 327, 315, 390, 280, 301),
    "Sedge": (507, 466, 520, 492, 450, 388),
    "Wren": (180, 235, 190, 214, 239, 260),
}


def meter_history_cases(rng, count):
    for _ in range(count):
        yield {
            "account_name": rng.choice(tuple(METER_HISTORY)),
            "months": str(rng.randint(1, 6)),
        }


def meter_history(account_name, months):
    return ", ".join(
        f"{usage} kWh" for usage in METER_HISTORY[account_name][-int(months) :]
    )


SCHEMA = Schema(
    id="energy_flag_sole_account_above_threshold",
    tools=(
        Tool(
            id="energy_flag_sole_account_above_threshold",
            names=(
                "report_high_usage_account",
                "report_threshold_account",
                "report_flagged_account",
                "acknowledge_selected_account",
                "return_flagged_account_id",
                "report_high_usage_selection",
                "confirm_account_flag",
                "echo_selected_account",
                "show_flagged_account",
                "report_account_for_flagging",
            ),
            descriptions=(
                "Acknowledge the selected account identifier.",
                "Report the account selected for flagging.",
                "Return the provided account name as a flagged account.",
                "Confirm the supplied account as the flagging selection.",
                "Show the selected account name with a flagged label.",
                "Report a flag for the given account name.",
                "Echo the provided account identifier as flagged.",
                "Return the selected account in a flagged-account message.",
                "Present the supplied account as the flagged selection.",
                "Output a flagged-account label for the given account.",
            ),
            parameters=(Parameter(names=("account", "account_name")),),
        ),
        Tool(
            id="sum_kwh_excess",
            names=("sum_kwh_excess",),
            descriptions=(
                "Return the combined kWh above the threshold without identifying individual accounts.",
            ),
            parameters=(Parameter(("readings",)), Parameter(("threshold",))),
        ),
        Tool(
            id="report_lowest_usage_account",
            names=("report_lowest_usage_account",),
            descriptions=("Report the account with the lowest measured kWh usage.",),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="lookup_meter_reading_history",
            names=("lookup_meter_reading_history",),
            descriptions=(
                "List prior monthly meter readings for the specified account.",
            ),
            parameters=(Parameter(("account_name",)), Parameter(("months",))),
        ),
        Tool(
            id="flag_exact_threshold_usage",
            names=("flag_exact_threshold_usage",),
            descriptions=(
                "Flag accounts whose kWh readings equal the threshold exactly.",
            ),
            parameters=(Parameter(("readings",)), Parameter(("threshold",))),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Flag the sole account strictly above {threshold} kWh; equality is not above. Readings: {readings}.",
                            "Which account exceeds {threshold} kWh? Only values greater than the threshold count: {readings}.",
                            "Flag the sole account in {readings} whose usage is strictly greater than {threshold} kWh; equality does not qualify.",
                            "From {readings}, flag the only account exceeding {threshold} kWh, not one equal to it.",
                            "Which account in {readings} is above {threshold} kWh? Flag it; the threshold itself is excluded.",
                            "Compare {readings} against {threshold} kWh and flag the sole account strictly above it.",
                            "Flag the unique account with usage greater than {threshold} kWh in {readings}; equal readings do not count.",
                            "Using {readings}, identify and flag the one account exceeding the {threshold} kWh threshold, exclusively.",
                            "At a cutoff of {threshold} kWh, flag the only account in {readings} over, not equal to, the cutoff.",
                            "The readings are {readings}. Flag the sole account above {threshold} kWh; values at the threshold are excluded.",
                            "Select and flag the account in {readings} with strictly more than {threshold} kWh.",
                            "Which sole account exceeds {threshold} kWh in {readings}? Flag it, excluding equality.",
                        )
                    ),
                    Call("energy_flag_sole_account_above_threshold"),
                    Assistant(("{result}", "The selection is confirmed. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="usage_excess",
            traces=(
                (
                    User(
                        (
                            "Across {readings}, add up only the portion above {threshold} kWh per account. Give the combined excess, without naming accounts.",
                            "The per-account limit is {threshold} kWh. For {readings}, subtract the limit from readings above it and sum those differences. Ignore accounts at or below it.",
                        )
                    ),
                    Call("sum_kwh_excess"),
                    Assistant(
                        (
                            "Combined excess: {result} kWh.",
                            "The total overage is {result} kWh.",
                        )
                    ),
                ),
            ),
            cases=excess_cases,
        ),
        Task(
            id="threshold_matches",
            traces=(
                (
                    User(
                        (
                            "In the sample readings ({readings}), mark accounts exactly at {threshold} kWh, not above or below. List their names in input order.",
                            "For this sample audit, which accounts in {readings} should be flagged for equaling {threshold} kWh? Preserve the order shown.",
                        )
                    ),
                    Call("flag_exact_threshold_usage"),
                    Assistant(
                        ("Exact-match flags: {result}.", "At the threshold: {result}.")
                    ),
                ),
            ),
            cases=excess_cases,
        ),
        Task(
            id="meter_history",
            traces=(
                (
                    User(
                        (
                            "Show the most recent {months} monthly readings for sample account {account_name}, oldest to newest.",
                            "From the sample meter log for {account_name}, return the last {months} monthly kWh values in chronological order.",
                        )
                    ),
                    Call("lookup_meter_reading_history"),
                    Assistant(
                        (
                            "Monthly readings: {result}.",
                            "From oldest to newest: {result}.",
                        )
                    ),
                ),
            ),
            cases=meter_history_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_flag_sole_account_above_threshold": (prepare, resolve),
    "sum_kwh_excess": (direct_case, total_excess),
    "flag_exact_threshold_usage": (direct_case, exact_threshold_accounts),
    "lookup_meter_reading_history": (direct_case, meter_history),
}
