from datetime import date, timedelta

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        checkout_day = rng.randrange(1, 30)
        days = rng.randrange(1, 31 - checkout_day)
        yield {"days": str(days), "checkout_day": str(checkout_day)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def reminder_cases(rng, count):
    for i in range(count):
        year, month = rng.randint(2027, 2032), rng.randint(1, 12)
        if i % 4 == 0:
            month = 1
        day = rng.randint(1, 5) if i % 2 == 0 else rng.randint(6, 28)
        yield {
            "due_date": date(year, month, day).isoformat(),
            "notice_days": str(rng.randint(5, 16)),
        }


def loan_reminder(due_date, notice_days):
    return (date.fromisoformat(due_date) - timedelta(days=int(notice_days))).isoformat()


def overdue_fee_cases(rng, count):
    for i in range(count):
        due = date(2029, 1, 1) + timedelta(days=rng.randrange(365))
        offset = rng.randint(1, 24) if i % 3 else -rng.randint(0, 7)
        yield {
            "due_date": due.isoformat(),
            "return_date": (due + timedelta(days=offset)).isoformat(),
        }


def overdue_fee(due_date, return_date):
    late_days = max(
        0, (date.fromisoformat(return_date) - date.fromisoformat(due_date)).days
    )
    cents = min(300, late_days * 25)
    return f"${cents // 100}.{cents % 100:02d}"


RETURN_SLOTS = {
    "Canal": ("06:00-22:00", "08:00-18:00", "unavailable"),
    "Hearth": ("open 24 hours", "open 24 hours", "open 24 hours"),
    "Mosaic": ("07:30-20:00", "09:00-19:00", "10:00-16:00"),
    "Walnut": ("08:00-21:00", "10:00-15:00", "unavailable"),
}
RETURN_DAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def return_slot_cases(rng, count):
    for _ in range(count):
        yield {
            "branch": rng.choice(tuple(RETURN_SLOTS)),
            "day_of_week": rng.choice(RETURN_DAYS),
        }


def return_slot_hours(branch, day_of_week):
    index = RETURN_DAYS.index(day_of_week)
    return RETURN_SLOTS[branch][max(0, index - 4)]


STANDARD_LOANS = {
    "visitor": {"paperback": 10, "audiobook": 7, "periodical": 3},
    "resident": {"paperback": 28, "audiobook": 21, "periodical": 7},
    "educator": {"paperback": 42, "audiobook": 35, "periodical": 14},
}


def standard_loan_cases(rng, count):
    for _ in range(count):
        borrower = rng.choice(tuple(STANDARD_LOANS))
        yield {
            "borrower_category": borrower,
            "item_category": rng.choice(tuple(STANDARD_LOANS[borrower])),
        }


def standard_loan_days(borrower_category, item_category):
    return str(STANDARD_LOANS[borrower_category][item_category])


SCHEMA = Schema(
    id="library_loan_due",
    tools=(
        Tool(
            id="library_loan_due",
            names=(
                "loan_due_day",
                "library_due",
                "calculate_april_due_date",
                "april_loan_due",
                "compute_library_due_date",
                "get_april_loan_due_date",
                "calculate_loan_due_day",
                "find_library_due_day",
                "add_loan_days_to_checkout",
                "april_checkout_due_date",
            ),
            descriptions=(
                "Calculate the April due date for a sample library loan from its checkout day and loan length.",
                "Add a library loan period to an April checkout date.",
                "Compute the April due day from an April checkout day and a loan duration that stays in April.",
                "Find the sample library loan’s April due date by adding its length to the checkout day.",
                "Return the April due date for a checkout day and loan period ending in April.",
                "Determine the sample due day in April from the checkout day and number of loan days.",
                "Add the loan duration to the April checkout day to get an April due date.",
                "Calculate a sample loan’s due date within April from its checkout day and duration.",
                "Get the April date due for a library loan whose checkout and due dates are in April.",
                "Compute an April library due date by adding loan days to the checkout day.",
            ),
            parameters=(
                Parameter(names=("days", "loan_days")),
                Parameter(names=("checkout_day", "day")),
            ),
        ),
        Tool(
            id="standard_library_loan_length",
            names=("standard_library_loan_length",),
            descriptions=(
                "Return the standard number of loan days for a borrower and item category.",
            ),
            parameters=(
                Parameter(("borrower_category",)),
                Parameter(("item_category",)),
            ),
        ),
        Tool(
            id="estimate_book_overdue_fee",
            names=("estimate_book_overdue_fee",),
            descriptions=(
                "Calculate a fee from an existing due date and an actual return date.",
            ),
            parameters=(Parameter(("due_date",)), Parameter(("return_date",))),
        ),
        Tool(
            id="calculate_loan_reminder_date",
            names=("calculate_loan_reminder_date",),
            descriptions=(
                "Find when to send a reminder by subtracting its lead time from a known due date.",
            ),
            parameters=(Parameter(("due_date",)), Parameter(("notice_days",))),
        ),
        Tool(
            id="get_library_return_slot_hours",
            names=("get_library_return_slot_hours",),
            descriptions=("Look up when a branch's book return slot is accessible.",),
            parameters=(Parameter(("branch",)), Parameter(("day_of_week",))),
        ),
    ),
    tasks=(
        Task(
            id="due",
            traces=(
                (
                    User(
                        (
                            "A book was checked out on April {checkout_day} for {days} days. When is it due?",
                            "What is the due date for an April {checkout_day} checkout with a {days}-day loan?",
                            "Find the due date for a book checked out April {checkout_day} for {days} days.",
                            "A {days}-day loan begins on April {checkout_day}; what date is it due?",
                            "Add {days} loan days to an April {checkout_day} checkout to find the due date.",
                            "When is an April {checkout_day} library checkout due after {days} days?",
                            "Calculate the library due date for checkout April {checkout_day} and loan length {days} days.",
                            "For a checkout on April {checkout_day}, determine the due date after {days} days.",
                            "What April due date results from a {days}-day loan starting April {checkout_day}?",
                            "A library book was borrowed on April {checkout_day} for {days} days; give its due date.",
                            "Compute the due date by adding {days} days to April {checkout_day}.",
                            "With checkout April {checkout_day} and a {days}-day loan, when is the book due?",
                        )
                    ),
                    Call("library_loan_due"),
                    Assistant(("It is due {result}.", "The due date is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="reminder",
            traces=(
                (
                    User(
                        (
                            "This book is already due on {due_date}. The reminder goes out {notice_days} calendar days earlier. What date should it go out?",
                            "Backdate the reminder by {notice_days} calendar days from the recorded loan due date {due_date}. Give the full date.",
                        )
                    ),
                    Call("calculate_loan_reminder_date"),
                    Assistant(
                        (
                            "Send the reminder on {result}.",
                            "The reminder date is {result}.",
                        )
                    ),
                ),
            ),
            cases=reminder_cases,
        ),
        Task(
            id="overdue_fee",
            traces=(
                (
                    User(
                        (
                            "The book was due {due_date} and returned {return_date}. Estimate the sample fee at 25 cents per late calendar day, capped at $3.00.",
                            "What is the overdue charge for a {return_date} return against a {due_date} deadline? The sample rate is $0.25 per late day, at most $3.00; there is no fee on time.",
                        )
                    ),
                    Call("estimate_book_overdue_fee"),
                    Assistant(
                        (
                            "Estimated overdue fee: {result}.",
                            "The fee comes to {result}.",
                        )
                    ),
                ),
            ),
            cases=overdue_fee_cases,
        ),
        Task(
            id="return_slot",
            traces=(
                (
                    User(
                        (
                            "When can I use the exterior book drop at the sample {branch} branch on {day_of_week}? I do not need the building hours.",
                            "Check access to the sample {branch} book return slot for {day_of_week}. What hours is the slot usable?",
                        )
                    ),
                    Call("get_library_return_slot_hours"),
                    Assistant(
                        (
                            "Book drop access: {result}.",
                            "The return slot schedule shows: {result}.",
                        )
                    ),
                ),
            ),
            cases=return_slot_cases,
        ),
        Task(
            id="standard_loan",
            traces=(
                (
                    User(
                        (
                            "Under the sample lending policy, what is the standard loan period in days for a {borrower_category} borrowing a {item_category}?",
                            "I am setting up the loan rules for {borrower_category} accounts. How many days does the sample policy allow for a {item_category} checkout?",
                        )
                    ),
                    Call("standard_library_loan_length"),
                    Assistant(
                        (
                            "The standard loan is {result} days.",
                            "Standard loan period: {result} days.",
                        )
                    ),
                ),
            ),
            cases=standard_loan_cases,
        ),
    ),
)


def resolve(days, checkout_day):
    return f"April {int(checkout_day) + int(days)}"


SIMULATIONS = {
    "library_loan_due": (prepare, resolve),
    "calculate_loan_reminder_date": (prepare, loan_reminder),
    "estimate_book_overdue_fee": (prepare, overdue_fee),
    "get_library_return_slot_hours": (prepare, return_slot_hours),
    "standard_library_loan_length": (prepare, standard_loan_days),
}
