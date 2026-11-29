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
        ids = rng.sample([f"INV-{number}" for number in range(100, 200)], 3)
        unpaid = rng.randrange(3)
        yield {
            "invoices": ", ".join(
                f"{invoice}={'unpaid' if index == unpaid else 'paid'}"
                for index, invoice in enumerate(ids)
            )
        }


def prepare(*, task_id, case):
    invoices = (entry.split("=") for entry in case["invoices"].split(", "))
    invoice = next(invoice for invoice, status in invoices if status == "unpaid")
    return Decision(fields=case, arguments={"invoice": invoice})


def resolve(invoice):
    return f"Reminder recorded for invoice {invoice}."


NUDGE_TEMPLATES = {
    "friendly": "Hi! A quick reminder that invoice {invoice_id} is still open. Thanks for taking a look!",
    "formal": "Please arrange payment for outstanding invoice {invoice_id} at your earliest convenience.",
    "concise": "Payment is pending for invoice {invoice_id}.",
}
PAYMENT_NOTES = {
    "INV-102": "Partial payment received; balance pending.",
    "INV-134": "Bank transfer cleared on 2026-06-08.",
    "INV-156": "Cheque received; clearing not yet confirmed.",
    "INV-173": "Payment reconciled against the June statement.",
}


def prepare_preview_invoice_nudge(*, task_id, case):
    invoice_id = prepare(task_id=task_id, case=case).arguments["invoice"]
    return Decision(
        fields=case, arguments={"invoice_id": invoice_id, "tone": case["tone"]}
    )


def cases_preview_invoice_nudge(rng, count):
    for case in cases(rng, count):
        yield {**case, "tone": rng.choice(tuple(NUDGE_TEMPLATES))}


def resolve_preview_invoice_nudge(invoice_id, tone):
    return NUDGE_TEMPLATES[tone].format(invoice_id=invoice_id)


def cases_count_outstanding_invoices(rng, count):
    for _ in range(count):
        yield {
            "payment_statuses": ", ".join(
                rng.choice(("paid", "unpaid")) for _ in range(rng.randint(3, 8))
            )
        }


def resolve_count_outstanding_invoices(payment_statuses):
    return str(payment_statuses.split(", ").count("unpaid"))


def cases_read_last_payment_note(rng, count):
    for _ in range(count):
        yield {"invoice_id": rng.choice(tuple(PAYMENT_NOTES))}


def resolve_read_last_payment_note(invoice_id):
    return PAYMENT_NOTES[invoice_id]


PAID_INVOICES = {
    "INV-134": "2026-06-08",
    "INV-173": "2026-06-30",
    "INV-185": "2026-07-07",
}


def cases_add_settlement_reference(rng, count):
    for _ in range(count):
        yield {
            "invoice_id": rng.choice(tuple(PAID_INVOICES)),
            "reference": f"SET-{rng.randint(10000, 99999)}",
        }


def resolve_add_settlement_reference(invoice_id, reference):
    return f"Attached {reference} to invoice {invoice_id}, paid on {PAID_INVOICES[invoice_id]}."


SCHEMA = Schema(
    id="finance_remind_unpaid_invoice",
    tools=(
        Tool(
            id="finance_remind_unpaid_invoice",
            names=(
                "remind_invoice",
                "record_invoice_reminder",
                "log_invoice_reminder",
                "create_invoice_reminder",
                "record_reminder_for_invoice",
                "note_invoice_reminder",
                "register_invoice_reminder",
                "mark_invoice_reminder",
                "save_invoice_reminder",
                "record_invoice_reminder_by_id",
            ),
            descriptions=(
                "Record a reminder for the specified invoice.",
                "Record an invoice reminder by ID.",
                "Log a reminder for the given invoice identifier.",
                "Record that a reminder was made for an invoice.",
                "Create a reminder record for the supplied invoice ID.",
                "Register an invoice reminder using its identifier.",
                "Note a reminder for the specified invoice.",
                "Save a reminder record for an invoice by ID.",
                "Return confirmation that the named invoice's reminder was recorded.",
                "Record an invoice reminder for the provided invoice.",
            ),
            parameters=(Parameter(names=("invoice", "invoice_id")),),
        ),
        Tool(
            id="preview_invoice_nudge",
            names=("preview_invoice_nudge",),
            descriptions=("Preview reminder wording without recording a reminder.",),
            parameters=(
                Parameter(("invoice_id",)),
                Parameter(("tone",)),
            ),
        ),
        Tool(
            id="count_outstanding_invoices",
            names=("count_outstanding_invoices",),
            descriptions=("Report the number of invoices that have not been paid.",),
            parameters=(Parameter(("payment_statuses",)),),
        ),
        Tool(
            id="read_last_payment_note",
            names=("read_last_payment_note",),
            descriptions=("Retrieve the most recent payment note for an invoice.",),
            parameters=(Parameter(("invoice_id",)),),
        ),
        Tool(
            id="add_settlement_reference",
            names=("add_settlement_reference",),
            descriptions=("Attach a settlement reference to a paid invoice.",),
            parameters=(
                Parameter(("invoice_id",)),
                Parameter(("reference",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="remind",
            traces=(
                (
                    User(
                        (
                            "Invoice payment statuses: {invoices}. Record a reminder for the unpaid invoice.",
                            "From {invoices}, choose the invoice still unpaid and record its reminder.",
                            "Find the unpaid invoice in {invoices} and record a reminder for it.",
                            "Review these invoice statuses and record a reminder for the unpaid one: {invoices}.",
                            "Which invoice in {invoices} remains unpaid? Record its reminder.",
                            "Record an invoice reminder for the entry marked unpaid: {invoices}.",
                            "From the following statuses, select the unpaid invoice and log a reminder: {invoices}.",
                            "Identify the unpaid invoice among {invoices} and record a reminder.",
                            "Please record a reminder for whichever invoice is unpaid in {invoices}.",
                            "Use {invoices} to locate the unpaid invoice and register its reminder.",
                            "Log a reminder for the invoice with unpaid status in {invoices}.",
                            "Check {invoices} and record a reminder for the invoice that has not been paid.",
                        )
                    ),
                    Call("finance_remind_unpaid_invoice"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="preview_invoice_nudge",
            traces=(
                (
                    User(
                        (
                            "From this status list, draft a {tone} reminder for the unpaid invoice: {invoices}. Show wording only; do not send or record it.",
                            "Using a {tone} tone, show what we could write to the customer whose invoice is unpaid. Do not log or send the draft. Statuses: {invoices}.",
                        )
                    ),
                    Call("preview_invoice_nudge"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_preview_invoice_nudge,
        ),
        Task(
            id="count_outstanding_invoices",
            traces=(
                (
                    User(
                        (
                            "Count the unpaid entries, not their IDs, in this status list: {payment_statuses}.",
                            "How many invoices are still unpaid? Here are all their statuses: {payment_statuses}.",
                        )
                    ),
                    Call("count_outstanding_invoices"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_outstanding_invoices,
        ),
        Task(
            id="read_last_payment_note",
            traces=(
                (
                    User(
                        (
                            "What is the latest payment note on file for sample invoice {invoice_id}? Quote the stored note.",
                            "Show the most recent payment comment for invoice {invoice_id} in the demo ledger.",
                        )
                    ),
                    Call("read_last_payment_note"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_last_payment_note,
        ),
        Task(
            id="add_settlement_reference",
            traces=(
                (
                    User(
                        (
                            "Sample invoice {invoice_id} is paid. Attach settlement reference {reference} to it.",
                            "Record settlement reference {reference} against paid invoice {invoice_id} in the sample ledger.",
                        )
                    ),
                    Call("add_settlement_reference"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_add_settlement_reference,
        ),
    ),
)


SIMULATIONS = {
    "finance_remind_unpaid_invoice": (prepare, resolve),
    "preview_invoice_nudge": (
        prepare_preview_invoice_nudge,
        resolve_preview_invoice_nudge,
    ),
    "count_outstanding_invoices": (direct_case, resolve_count_outstanding_invoices),
    "read_last_payment_note": (direct_case, resolve_read_last_payment_note),
    "add_settlement_reference": (direct_case, resolve_add_settlement_reference),
}
