from collections import Counter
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
        ids = rng.sample(range(1000, 9999), 3)
        days = rng.sample(range(730), 3)
        rows = [
            f"L-{lot}|{date(2026, 1, 1) + timedelta(days=day)}"
            for lot, day in zip(ids, days)
        ]
        rng.shuffle(rows)
        yield {"lots": "; ".join(rows)}


def prepare(*, task_id, case):
    rows = [row.strip().split("|") for row in case["lots"].split(";")]
    lot = min((expiry, lot) for lot, expiry in rows)[1]
    return Decision(fields=case, arguments={"lot": lot})


def resolve(lot):
    return f"Flagged lot {lot}"


LOT_MANUFACTURE_DATES = {
    "L-1432": "2026-01-03",
    "L-2264": "2026-02-14",
    "L-3817": "2026-04-23",
    "L-5501": "2026-07-06",
    "L-6824": "2026-08-17",
    "L-8241": "2026-11-09",
}
SEALED_PRODUCT_SHELF_LIFE = {
    "P-132": 90,
    "P-247": 180,
    "P-359": 270,
    "P-446": 365,
    "P-632": 540,
    "P-884": 730,
}


def cases_expiry_months(rng, count):
    for _ in range(count):
        months = rng.sample(range(24), rng.randint(2, 4))
        dates = [
            date(2026 + month // 12, month % 12 + 1, rng.randint(1, 28))
            for month in rng.choices(months, k=rng.randint(4, 8))
        ]
        yield {"expiry_dates": ", ".join(day.isoformat() for day in dates)}


def resolve_expiry_months(expiry_dates):
    counts = Counter(day[:7] for day in expiry_dates.split(", "))
    return "; ".join(
        f"{month}: {quantity}" for month, quantity in sorted(counts.items())
    )


def cases_label_audit(rng, count):
    for _ in range(count):
        yield {
            "lot_id": f"L-{rng.randrange(1000, 10000)}",
            "label_issue": rng.choice(("missing", "unreadable")),
        }


def resolve_label_audit(lot_id, label_issue):
    return f"Flagged lot {lot_id} for audit: expiry label {label_issue}"


def cases_manufacture_date(rng, count):
    for _ in range(count):
        yield {"lot_id": rng.choice(tuple(LOT_MANUFACTURE_DATES))}


def resolve_manufacture_date(lot_id):
    return LOT_MANUFACTURE_DATES[lot_id]


def cases_sealed_shelf_life(rng, count):
    for _ in range(count):
        yield {"product_id": rng.choice(tuple(SEALED_PRODUCT_SHELF_LIFE))}


def resolve_sealed_shelf_life(product_id):
    return f"{SEALED_PRODUCT_SHELF_LIFE[product_id]} days"


SCHEMA = Schema(
    id="inventory_earliest_expiring_lot",
    tools=(
        Tool(
            id="inventory_earliest_expiring_lot",
            names=(
                "flag_expiring_lot",
                "flag_inventory_lot",
                "mark_inventory_lot",
                "flag_lot_by_id",
                "mark_lot",
                "tag_inventory_lot",
                "flag_selected_lot",
                "mark_selected_lot",
                "record_lot_flag",
                "set_lot_flag",
            ),
            descriptions=(
                "Flag the supplied lot ID.",
                "Flag an inventory lot by ID.",
                "Mark the specified inventory lot.",
                "Flag the selected lot using its ID.",
                "Apply a flag to the given lot identifier.",
                "Record a flag for the supplied inventory lot.",
                "Mark a lot identified by its ID.",
                "Set a flag on the selected lot.",
                "Flag an inventory lot specified by identifier.",
                "Mark the supplied lot for attention.",
            ),
            parameters=(Parameter(names=("lot", "lot_id")),),
        ),
        Tool(
            id="flag_lot_for_label_audit",
            names=("flag_lot_for_label_audit",),
            descriptions=("Mark a lot whose expiry label is missing or unreadable.",),
            parameters=(
                Parameter(("lot_id",)),
                Parameter(("label_issue",)),
            ),
        ),
        Tool(
            id="read_lot_manufacture_date",
            names=("read_lot_manufacture_date",),
            descriptions=("Retrieve the recorded production date for a lot.",),
            parameters=(Parameter(("lot_id",)),),
        ),
        Tool(
            id="summarize_lot_expiry_months",
            names=("summarize_lot_expiry_months",),
            descriptions=("Count lots per expiry month without giving lot IDs.",),
            parameters=(Parameter(("expiry_dates",)),),
        ),
        Tool(
            id="estimate_sealed_lot_shelf_life",
            names=("estimate_sealed_lot_shelf_life",),
            descriptions=(
                "Read the standard shelf life in days for a sealed product.",
            ),
            parameters=(Parameter(("product_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="expiry",
            traces=(
                (
                    User(
                        (
                            "Flag the lot with the earliest expiry date. Entries are lot ID|expiry date: {lots}.",
                            "From {lots}, flag the lot that expires first; entries are lot ID|expiry date.",
                            "Lots are listed as lot ID|expiry date: {lots}. Flag the one with the earliest expiry.",
                            "Which lot expires soonest? Flag it using these lot ID|expiry date entries: {lots}.",
                            "Identify and flag the first-expiring lot in {lots}; each entry is lot ID|expiry date.",
                            "Given {lots} in lot ID|expiry date format, flag the lot whose expiry date comes first.",
                            "Compare the expiry dates in {lots} and flag the earliest lot. The format is lot ID|expiry date.",
                            "Flag the lot associated with the minimum expiry date in {lots}, where entries are lot ID|expiry date.",
                            "Among these lot ID|expiry date records, flag the earliest expiring lot: {lots}.",
                            "Use the lot ID|expiry date list {lots} to find and flag the lot expiring first.",
                            "The inventory lots and expiry dates are {lots}, formatted lot ID|expiry date. Flag the soonest-expiring one.",
                            "From the records {lots} (lot ID|expiry date), flag the lot with the earliest date.",
                        )
                    ),
                    Call("inventory_earliest_expiring_lot"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="expiry_months",
            traces=(
                (
                    User(
                        (
                            "Group these expiry dates by year and month and give the count for each: {expiry_dates}.",
                            "Summarize {expiry_dates} as counts by YYYY-MM. No lot IDs are needed.",
                        )
                    ),
                    Call("summarize_lot_expiry_months"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_expiry_months,
        ),
        Task(
            id="label_audit",
            traces=(
                (
                    User(
                        (
                            "Flag lot {lot_id} for a label audit because its expiry label is {label_issue}.",
                            "The expiry label on {lot_id} is {label_issue}. Mark it for label inspection, not for an early expiry.",
                        )
                    ),
                    Call("flag_lot_for_label_audit"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_label_audit,
        ),
        Task(
            id="manufacture_date",
            traces=(
                (
                    User(
                        (
                            "When was lot {lot_id} manufactured according to the sample lot log?",
                            "Read the recorded production date for lot {lot_id}, not the expiry date.",
                        )
                    ),
                    Call("read_lot_manufacture_date"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_manufacture_date,
        ),
        Task(
            id="sealed_shelf_life",
            traces=(
                (
                    User(
                        (
                            "What is the standard shelf life in days for unopened product {product_id} in the sample catalog?",
                            "Look up the catalog shelf life of product {product_id} while sealed. Give a duration, not an expiry date.",
                        )
                    ),
                    Call("estimate_sealed_lot_shelf_life"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_sealed_shelf_life,
        ),
    ),
)


SIMULATIONS = {
    "inventory_earliest_expiring_lot": (prepare, resolve),
    "summarize_lot_expiry_months": (direct_case, resolve_expiry_months),
    "flag_lot_for_label_audit": (direct_case, resolve_label_audit),
    "read_lot_manufacture_date": (direct_case, resolve_manufacture_date),
    "estimate_sealed_lot_shelf_life": (direct_case, resolve_sealed_shelf_life),
}
