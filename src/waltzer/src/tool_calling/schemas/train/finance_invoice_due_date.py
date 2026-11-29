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
        invoice_date = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {
            "invoice_date": invoice_date.isoformat(),
            "terms_days": str(rng.choice((7, 14, 30, 45, 60, 90))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(invoice_date, terms_days):
    due = date.fromisoformat(invoice_date) + timedelta(days=int(terms_days))
    return due.isoformat()


def cases_count_invoice_term_weekdays(rng, count):
    for case in cases(rng, count):
        issued = date.fromisoformat(case["invoice_date"])
        due = issued + timedelta(days=rng.randint(1, 60))
        yield {"invoice_date": issued.isoformat(), "due_date": due.isoformat()}


def resolve_count_invoice_term_weekdays(invoice_date, due_date):
    issued = date.fromisoformat(invoice_date)
    term = (date.fromisoformat(due_date) - issued).days
    weeks, days = divmod(term, 7)
    return str(
        weeks * 5
        + sum((issued.weekday() + offset) % 7 < 5 for offset in range(1, days + 1))
    )


def cases_read_invoice_statement_period(rng, count):
    for case in cases(rng, count):
        yield {"invoice_date": case["invoice_date"]}


def resolve_read_invoice_statement_period(invoice_date):
    return date.fromisoformat(invoice_date).strftime("%Y-%m")


def cases_format_net_terms_caption(rng, count):
    for case in cases(rng, count):
        yield {"terms_days": case["terms_days"]}


def resolve_format_net_terms_caption(terms_days):
    return f"Net {terms_days}"


def cases_count_days_past_due(rng, count):
    for case in cases(rng, count):
        due = date.fromisoformat(case["invoice_date"])
        reference = due + timedelta(days=rng.randint(-20, 60))
        yield {"due_date": due.isoformat(), "as_of_date": reference.isoformat()}


def resolve_count_days_past_due(due_date, as_of_date):
    return str(
        max(0, (date.fromisoformat(as_of_date) - date.fromisoformat(due_date)).days)
    )


SCHEMA = Schema(
    id="finance_invoice_due_date",
    tools=(
        Tool(
            id="finance_invoice_due_date",
            names=(
                "calculate_invoice_due_date",
                "add_invoice_terms",
                "compute_invoice_due_date",
                "find_invoice_due_date",
                "get_invoice_payment_due_date",
                "apply_invoice_payment_terms",
                "calculate_payment_deadline",
                "add_payment_days_to_invoice_date",
                "resolve_invoice_due_date",
                "compute_due_date_from_terms",
            ),
            descriptions=(
                "Calculate the due date by adding calendar-day terms to an invoice date.",
                "Add payment terms in calendar days to an invoice date.",
                "Compute an invoice's due date from its date and terms in days.",
                "Find the payment due date by adding the stated calendar days.",
                "Determine the invoice deadline using calendar-day payment terms.",
                "Add the payment-days value to the invoice date.",
                "Return the ISO date obtained by adding the invoice terms.",
                "Calculate when payment is due based on the invoice date and number of days.",
                "Resolve the invoice due date using the supplied calendar-day terms.",
                "Find the date a given number of calendar days after the invoice date.",
            ),
            parameters=(
                Parameter(names=("invoice_date", "date")),
                Parameter(names=("terms_days", "payment_days")),
            ),
        ),
        Tool(
            id="count_invoice_term_weekdays",
            names=("count_invoice_term_weekdays",),
            descriptions=(
                "Count weekdays between an invoice date and its already known deadline.",
            ),
            parameters=(
                Parameter(("invoice_date",)),
                Parameter(("due_date",)),
            ),
        ),
        Tool(
            id="read_invoice_statement_period",
            names=("read_invoice_statement_period",),
            descriptions=("Get the statement month containing an invoice date.",),
            parameters=(Parameter(("invoice_date",)),),
        ),
        Tool(
            id="format_net_terms_caption",
            names=("format_net_terms_caption",),
            descriptions=("Render a net terms label for an invoice.",),
            parameters=(Parameter(("terms_days",)),),
        ),
        Tool(
            id="count_days_past_due",
            names=("count_days_past_due",),
            descriptions=(
                "Find overdue days using an already known payment deadline.",
            ),
            parameters=(
                Parameter(("due_date",)),
                Parameter(("as_of_date",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="due",
            traces=(
                (
                    User(
                        (
                            "An invoice is dated {invoice_date} with net {terms_days} calendar-day terms. What is its due date?",
                            "Add {terms_days} calendar days to the invoice date {invoice_date}; what date is payment due?",
                            "Calculate the due date for an invoice dated {invoice_date} with {terms_days} calendar days of payment terms.",
                            "When is payment due if the invoice date is {invoice_date} and the terms are net {terms_days} calendar days?",
                            "Find the date {terms_days} calendar days after the invoice date {invoice_date}.",
                            "An invoice from {invoice_date} has {terms_days}-calendar-day terms. Give its due date.",
                            "Determine the payment deadline by adding {terms_days} calendar days to {invoice_date}.",
                            "What due date results from {terms_days} calendar days of terms on an invoice dated {invoice_date}?",
                            "For the invoice dated {invoice_date}, apply {terms_days} calendar-day terms and report the due date.",
                            "The invoice date is {invoice_date}; payment is due {terms_days} calendar days later. What is the date?",
                            "Compute the invoice deadline for {invoice_date} plus {terms_days} calendar days.",
                            "With net {terms_days} calendar-day terms starting on invoice date {invoice_date}, when is the invoice due?",
                        )
                    ),
                    Call("finance_invoice_due_date"),
                    Assistant(
                        ("The due date is {result}.", "Payment is due {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_invoice_term_weekdays",
            traces=(
                (
                    User(
                        (
                            "An invoice issued {invoice_date} has a known deadline of {due_date}. Count Monday–Friday days after issue through that deadline, including the deadline if it is a weekday. Ignore holidays.",
                            "How many weekdays fall after {invoice_date} and up to and including {due_date}? Exclude Saturdays and Sundays only.",
                        )
                    ),
                    Call("count_invoice_term_weekdays"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_invoice_term_weekdays,
        ),
        Task(
            id="read_invoice_statement_period",
            traces=(
                (
                    User(
                        (
                            "The invoice date is {invoice_date}. Which statement month contains it? Give YYYY-MM.",
                            "For the invoice dated {invoice_date}, give the enclosing calendar month as year-month.",
                        )
                    ),
                    Call("read_invoice_statement_period"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_invoice_statement_period,
        ),
        Task(
            id="format_net_terms_caption",
            traces=(
                (
                    User(
                        (
                            "What net-terms label should go on an invoice with {terms_days} payment days? No date calculation.",
                            "Render a short caption starting with “Net” for payment terms of {terms_days} days.",
                        )
                    ),
                    Call("format_net_terms_caption"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_format_net_terms_caption,
        ),
        Task(
            id="count_days_past_due",
            traces=(
                (
                    User(
                        (
                            "Payment was due {due_date}. How many calendar days overdue as of {as_of_date}? Report zero on or before the deadline.",
                            "Given a deadline of {due_date}, return the nonnegative number of days past due on {as_of_date}.",
                        )
                    ),
                    Call("count_days_past_due"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_days_past_due,
        ),
    ),
)


SIMULATIONS = {
    "finance_invoice_due_date": (prepare, resolve),
    "count_invoice_term_weekdays": (direct_case, resolve_count_invoice_term_weekdays),
    "read_invoice_statement_period": (
        direct_case,
        resolve_read_invoice_statement_period,
    ),
    "format_net_terms_caption": (direct_case, resolve_format_net_terms_caption),
    "count_days_past_due": (direct_case, resolve_count_days_past_due),
}
