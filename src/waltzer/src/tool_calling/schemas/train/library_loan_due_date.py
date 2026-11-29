from decimal import Decimal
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
        borrowed = date(2025, 11, 1) + timedelta(days=rng.randrange(500))
        yield {
            "borrowed": borrowed.isoformat(),
            "days": str(rng.choice((7, 14, 21, 28, 42))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(borrowed, days):
    return (date.fromisoformat(borrowed) + timedelta(days=int(days))).isoformat()


MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
BRANCH_CLOSURES = {
    ("Central", "2026-03"): ("2026-03-12", "2026-03-23"),
    ("Central", "2026-04"): ("2026-04-06",),
    ("North", "2026-03"): (),
    ("North", "2026-04"): ("2026-04-06", "2026-04-10"),
    ("East", "2026-03"): ("2026-03-08",),
    ("East", "2026-04"): (),
}


def receipt_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "checkout_date": case["borrowed"],
            "locale": rng.choice(("en-GB", "en-US")),
        }


def resolve_receipt(checkout_date, locale):
    checkout = date.fromisoformat(checkout_date)
    month = MONTHS[checkout.month - 1]
    if locale == "en-GB":
        return f"{checkout.day} {month} {checkout.year}"
    return f"{month} {checkout.day}, {checkout.year}"


def weekdays_cases(rng, count):
    for _ in range(count):
        start = date(2025, 11, 1) + timedelta(days=rng.randrange(500))
        end = start + timedelta(days=rng.randint(1, 45))
        yield {"start_date": start.isoformat(), "end_date": end.isoformat()}


def resolve_weekdays(start_date, end_date):
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    weeks, remaining = divmod((end - start).days, 7)
    return str(
        5 * weeks
        + sum((start.weekday() + offset) % 7 < 5 for offset in range(1, remaining + 1))
    )


def charge_cases(rng, count):
    for _ in range(count):
        yield {
            "days_overdue": str(rng.randint(1, 45)),
            "daily_charge": rng.choice(("0.10", "0.25", "0.40", "0.50", "0.75")),
        }


def resolve_charge(days_overdue, daily_charge):
    return f"${int(days_overdue) * Decimal(daily_charge):.2f}"


def closures_cases(rng, count):
    for _ in range(count):
        branch_id, month = rng.choice(tuple(BRANCH_CLOSURES))
        yield {"branch_id": branch_id, "month": month}


def resolve_closures(branch_id, month):
    return ", ".join(BRANCH_CLOSURES[branch_id, month]) or "none"


SCHEMA = Schema(
    id="library_loan_due_date",
    tools=(
        Tool(
            id="library_loan_due_date",
            names=(
                "calculate_library_due_date",
                "add_loan_period",
                "compute_library_loan_due_date",
                "find_loan_due_date",
                "calculate_book_due_date",
                "add_calendar_days_to_checkout",
                "derive_library_due_date",
                "compute_checkout_due_date",
                "find_book_return_date",
                "determine_loan_due_date",
            ),
            descriptions=(
                "Add a loan period in calendar days to the checkout date.",
                "Calculate a book loan's due date using calendar days.",
                "Find the due date by adding the loan's calendar days to its checkout date.",
                "Compute a library loan's return date from checkout and loan duration.",
                "Add the specified number of calendar days to the borrowed date.",
                "Determine when a library loan is due from its checkout date and period in days.",
                "Calculate the date after the stated number of calendar days following checkout.",
                "Work out a book's due date by adding the loan period to the checkout date.",
                "Return the library due date for a checkout date and calendar-day duration.",
                "Determine the loan due date using elapsed calendar days.",
            ),
            parameters=(
                Parameter(names=("borrowed", "checkout_date")),
                Parameter(names=("days", "loan_days")),
            ),
        ),
        Tool(
            id="count_business_days_between_dates",
            names=("count_business_days_between_dates",),
            descriptions=("Count weekdays between two supplied dates.",),
            parameters=(Parameter(("start_date",)), Parameter(("end_date",))),
        ),
        Tool(
            id="estimate_daily_overdue_charge",
            names=("estimate_daily_overdue_charge",),
            descriptions=("Calculate the charge for a given number of days overdue.",),
            parameters=(Parameter(("days_overdue",)), Parameter(("daily_charge",))),
        ),
        Tool(
            id="find_branch_closure_dates",
            names=("find_branch_closure_dates",),
            descriptions=("List branch closures in a specified calendar month.",),
            parameters=(Parameter(("branch_id",)), Parameter(("month",))),
        ),
        Tool(
            id="format_checkout_receipt_date",
            names=("format_checkout_receipt_date",),
            descriptions=("Format the checkout date for a printed loan receipt.",),
            parameters=(Parameter(("checkout_date",)), Parameter(("locale",))),
        ),
    ),
    tasks=(
        Task(
            id="due",
            traces=(
                (
                    User(
                        (
                            "A library loan starts on {borrowed} and lasts {days} calendar days. Add that many days to the checkout date; when is it due?",
                            "What is the due date {days} calendar days after the {borrowed} checkout?",
                            "Calculate the due date by adding {days} calendar days to checkout on {borrowed}.",
                            "A book checked out on {borrowed} is due {days} calendar days later. Give its due date.",
                            "Starting with the checkout date {borrowed}, advance {days} calendar days to find the library loan's due date.",
                            "When must a loan checked out {borrowed} be returned if its term is {days} calendar days?",
                            "The loan period is {days} calendar days after {borrowed}. On what date is the library loan due?",
                            "Determine the library due date for a {borrowed} checkout and a {days}-calendar-day loan.",
                            "Add {days} calendar days to {borrowed}, the checkout date, and report the loan due date.",
                            "A library item was borrowed on {borrowed} for {days} calendar days. What date is its loan due?",
                            "For a checkout on {borrowed}, find the date that falls {days} calendar days later as the due date.",
                            "How does the due date work out when {days} calendar days are added to the {borrowed} checkout date?",
                        )
                    ),
                    Call("library_loan_due_date"),
                    Assistant(("The loan is due {result}.", "Due date: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="receipt",
            traces=(
                (
                    User(
                        (
                            "Print the checkout date {checkout_date} in {locale} style, with the full month name.",
                            "For a loan receipt set to {locale}, write {checkout_date} with the month spelled out.",
                        )
                    ),
                    Call("format_checkout_receipt_date"),
                    Assistant(
                        (
                            "Receipt date: {result}.",
                            "Print the checkout date as {result}.",
                        )
                    ),
                ),
            ),
            cases=receipt_cases,
        ),
        Task(
            id="weekdays",
            traces=(
                (
                    User(
                        (
                            "How many Mon–Fri days are strictly after {start_date} through {end_date} inclusive? Ignore holidays.",
                            "Between {start_date} (not counted) and {end_date} (counted if a weekday), how many weekdays are there, ignoring holidays?",
                        )
                    ),
                    Call("count_business_days_between_dates"),
                    Assistant(
                        (
                            "Weekday count: {result}.",
                            "There are {result} Monday–Friday days in that interval.",
                        )
                    ),
                ),
            ),
            cases=weekdays_cases,
        ),
        Task(
            id="charge",
            traces=(
                (
                    User(
                        (
                            "The book is {days_overdue} days late and the daily fine is ${daily_charge}. What is the total charge?",
                            "At ${daily_charge} per overdue day, what does a {days_overdue}-day delay cost?",
                        )
                    ),
                    Call("estimate_daily_overdue_charge"),
                    Assistant(
                        ("The overdue charge is {result}.", "Total fine: {result}.")
                    ),
                ),
            ),
            cases=charge_cases,
        ),
        Task(
            id="closures",
            traces=(
                (
                    User(
                        (
                            "On which dates is the {branch_id} branch closed in {month}? Use the sample closure calendar.",
                            "Check the published exceptions for {branch_id}, month {month}: what closure dates are on file?",
                        )
                    ),
                    Call("find_branch_closure_dates"),
                    Assistant(
                        (
                            "Scheduled closures: {result}.",
                            "Closure dates on file: {result}.",
                        )
                    ),
                ),
            ),
            cases=closures_cases,
        ),
    ),
)


SIMULATIONS = {
    "library_loan_due_date": (prepare, resolve),
    "format_checkout_receipt_date": (direct_case, resolve_receipt),
    "count_business_days_between_dates": (direct_case, resolve_weekdays),
    "estimate_daily_overdue_charge": (direct_case, resolve_charge),
    "find_branch_closure_dates": (direct_case, resolve_closures),
}
