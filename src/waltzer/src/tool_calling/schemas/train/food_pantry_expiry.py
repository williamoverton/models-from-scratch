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
    items = ("oats", "rice", "beans", "flour", "pasta", "lentils", "barley")
    for _ in range(count):
        names = rng.sample(items, 3)
        dates = [
            date(2027, 1, 1) + timedelta(days=n) for n in rng.sample(range(365), 3)
        ]
        rows = list(zip(names, dates))
        yield {
            "rows": rows,
            "options": "; ".join(
                f"{name}: {expiry.isoformat()}" for name, expiry in rows
            ),
        }


def prepare(*, task_id, case):
    name, _ = min(case["rows"], key=lambda row: row[1])
    return Decision(fields=case, arguments={"item": name})


def resolve(item):
    return f"Flagged pantry item: {item}."


OPENED_DATES = {
    "P-11": "2027-02-14",
    "P-23": "2027-03-02",
    "P-34": "2027-04-21",
    "P-45": "2027-05-11",
}


def cases_count_expired_pantry_items(rng, count):
    for _ in range(count):
        reference = date(2027, 1, 1) + timedelta(days=rng.randrange(365))
        offsets = rng.sample(range(-21, 22), rng.randint(2, 6))
        if rng.randrange(2):
            offsets[rng.randrange(len(offsets))] = 0
        expiries = ", ".join(
            (reference + timedelta(days=offset)).isoformat() for offset in offsets
        )
        yield {"expiry_dates": expiries, "reference_date": reference.isoformat()}


def resolve_count_expired_pantry_items(expiry_dates, reference_date):
    reference = date.fromisoformat(reference_date)
    return str(
        sum(
            date.fromisoformat(expiry) < reference
            for expiry in expiry_dates.split(", ")
        )
    )


def cases_read_pantry_opened_date(rng, count):
    for _ in range(count):
        yield {"item_id": rng.choice(tuple(OPENED_DATES))}


def resolve_read_pantry_opened_date(item_id):
    return OPENED_DATES[item_id]


def cases_print_pantry_date_label(rng, count):
    for case in cases(rng, count):
        _, expiry = rng.choice(case["rows"])
        yield {"item_id": f"P-{rng.randint(10, 99)}", "expiry_date": expiry.isoformat()}


def resolve_print_pantry_date_label(item_id, expiry_date):
    return f"{item_id} | EXPIRES {date.fromisoformat(expiry_date).isoformat()}"


PANTRY_PACKAGES = {"P-11": "oats", "P-23": "rice", "P-34": "beans", "P-45": "flour"}


def cases_flag_damaged_pantry_package(rng, count):
    for _ in range(count):
        yield {
            "item_id": rng.choice(tuple(PANTRY_PACKAGES)),
            "seal_note": rng.choice(
                ("corner torn", "seal split", "tab lifted", "crimp punctured")
            ),
        }


def resolve_flag_damaged_pantry_package(item_id, seal_note):
    return f"Flagged {PANTRY_PACKAGES[item_id]} package {item_id} for seal damage: {seal_note}."


SCHEMA = Schema(
    id="food_earliest_pantry_expiry",
    tools=(
        Tool(
            id="food_earliest_pantry_expiry",
            names=(
                "report_flagged_pantry_item",
                "acknowledge_pantry_item_flag",
                "confirm_pantry_item_flag",
                "report_pantry_flag",
                "identify_flagged_pantry_item",
                "return_flagged_pantry_item",
                "confirm_flagged_pantry_item",
                "acknowledge_flagged_pantry_item",
                "report_specified_pantry_flag",
                "report_pantry_item_marker",
            ),
            descriptions=(
                "Report the specified pantry item as flagged.",
                "Acknowledge the supplied pantry item flag.",
                "Return the given pantry item as flagged.",
                "Confirm the named pantry item provided for flagging.",
                "Report which pantry item was supplied to be flagged.",
                "Acknowledge a flag for the named pantry item.",
                "Identify the supplied item as the flagged pantry item.",
                "Return a confirmation naming the flagged pantry item.",
                "Report the provided pantry item in a flag acknowledgment.",
                "Confirm the named pantry item as flagged without comparing dates.",
            ),
            parameters=(Parameter(names=("item", "ingredient")),),
        ),
        Tool(
            id="read_pantry_opened_date",
            names=("read_pantry_opened_date",),
            descriptions=("Look up when a pantry package was first opened.",),
            parameters=(Parameter(("item_id",)),),
        ),
        Tool(
            id="print_pantry_date_label",
            names=("print_pantry_date_label",),
            descriptions=("Format a supplied expiry date as a printable label.",),
            parameters=(
                Parameter(("item_id",)),
                Parameter(("expiry_date",)),
            ),
        ),
        Tool(
            id="count_expired_pantry_items",
            names=("count_expired_pantry_items",),
            descriptions=(
                "Count pantry items past a reference date without identifying them.",
            ),
            parameters=(
                Parameter(("expiry_dates",)),
                Parameter(("reference_date",)),
            ),
        ),
        Tool(
            id="flag_damaged_pantry_package",
            names=("flag_damaged_pantry_package",),
            descriptions=("Flag a pantry package with a damaged seal.",),
            parameters=(
                Parameter(("item_id",)),
                Parameter(("seal_note",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="expiry",
            traces=(
                (
                    User(
                        (
                            "Flag the pantry item with the earliest expiry date (YYYY-MM-DD): {options}.",
                            "Which pantry item expires first? Flag it from these dates: {options}.",
                            "Compare these pantry expiry dates and flag the earliest item: {options}.",
                            "Flag the item that will expire first among {options}.",
                            "Which item has the earliest expiration date? Flag it: {options}.",
                            "From {options}, identify and flag the pantry item with the first expiry.",
                            "Please flag the pantry item with the oldest listed expiry date: {options}.",
                            "Review {options} and flag the item whose expiry comes soonest.",
                            "Which of these pantry items has the minimum expiry date? Flag it: {options}.",
                            "Find and flag the earliest-expiring pantry item: {options}.",
                            "Use the dates in {options} to flag whichever pantry item expires first.",
                            "Select the first expiry in {options} and flag that pantry item.",
                        )
                    ),
                    Call("food_earliest_pantry_expiry"),
                    Assistant(("{result}", "Done. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_expired_pantry_items",
            traces=(
                (
                    User(
                        (
                            "As of {reference_date}, how many labels have expiry dates strictly before today? Dates: {expiry_dates}. Give only the count.",
                            "Count expiry dates earlier than {reference_date} in {expiry_dates}. Do not count entries dated {reference_date}.",
                        )
                    ),
                    Call("count_expired_pantry_items"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_expired_pantry_items,
        ),
        Task(
            id="read_pantry_opened_date",
            traces=(
                (
                    User(
                        (
                            "When was sample pantry package {item_id} first opened?",
                            "Give me the date on record for opening package {item_id}, not its expiry date.",
                        )
                    ),
                    Call("read_pantry_opened_date"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_pantry_opened_date,
        ),
        Task(
            id="print_pantry_date_label",
            traces=(
                (
                    User(
                        (
                            "Format a printable expiry label for package {item_id} using the date {expiry_date}.",
                            "Create the text for an expiry-date sticker: package {item_id}, expiration {expiry_date}.",
                        )
                    ),
                    Call("print_pantry_date_label"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_print_pantry_date_label,
        ),
        Task(
            id="flag_damaged_pantry_package",
            traces=(
                (
                    User(
                        (
                            "Flag sample package {item_id} because its seal is damaged. Inspection note: {seal_note}.",
                            "Mark package {item_id} for a seal defect and include this observation: {seal_note}.",
                        )
                    ),
                    Call("flag_damaged_pantry_package"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_flag_damaged_pantry_package,
        ),
    ),
)


SIMULATIONS = {
    "food_earliest_pantry_expiry": (prepare, resolve),
    "count_expired_pantry_items": (direct_case, resolve_count_expired_pantry_items),
    "read_pantry_opened_date": (direct_case, resolve_read_pantry_opened_date),
    "print_pantry_date_label": (direct_case, resolve_print_pantry_date_label),
    "flag_damaged_pantry_package": (direct_case, resolve_flag_damaged_pantry_package),
}
