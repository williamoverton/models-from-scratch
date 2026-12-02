"""Assemble unsent dispute notes without treating absent evidence as a billing error."""

from hashlib import blake2s

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _cases(rng, count):
    for _ in range(count):
        work = rng.choice(
            (
                "floor plan",
                "photo editing",
                "stock count",
                "flyer layout",
                "transcription",
                "venue setup",
            )
        )
        billed = rng.randint(3, 26)
        signed = billed + rng.choice((-2, -1, 0, 0, 1, 2))
        sheet = rng.choice((f"signed {signed}h", f"unsigned {signed}h", "missing"))
        billed_rate = rng.choice((28, 35, 40, 50, 65, 75))
        agreed_rate = billed_rate + rng.choice((-5, 0, 0, 5, 10))
        yield {
            "invoice": f"I{rng.randrange(10000, 99999)}",
            "work": work,
            "line": f"{billed}h at ${billed_rate}/h",
            "billed": str(billed),
            "sheet": sheet,
            "billed_rate": str(billed_rate),
            "agreed_rate": str(agreed_rate),
        }


def _read_line(line):
    hours, rate = line.split("h at $")
    return {"billed": hours, "rate": rate.removesuffix("/h")}


def _inspect_sheet(sheet):
    if sheet.startswith("signed "):
        return {
            "evidence": "signed",
            "hours": sheet.removeprefix("signed ").removesuffix("h"),
        }
    return {"evidence": "unsigned" if sheet.startswith("unsigned ") else "missing"}


def _compare_hours(billed, sheet):
    evidence = _inspect_sheet(sheet)
    if evidence["evidence"] != "signed":
        return {
            "note": f"Timesheet {evidence['evidence']}. Request signed hours; no billing conclusion."
        }
    signed = evidence["hours"]
    delta = int(billed) - int(signed)
    if delta:
        return {
            "note": f"Billed {billed}h vs signed {signed}h ({delta:+d}h). Ask for reconciliation."
        }
    return {
        "note": f"Billed and signed hours match at {signed}h. No hours discrepancy shown."
    }


def _compare_rate(billed_rate, agreed_rate):
    return {"difference": format(int(billed_rate) - int(agreed_rate), "+d")}


def _stage_packet(invoice, work, note):
    receipt = blake2s(f"{invoice}:{work}:{note}".encode(), digest_size=4).hexdigest()
    return {"receipt": receipt, "status": "staged, not sent"}


LINE = Parameter(("line", "invoice_entry"))
BILLED = Parameter(("billed", "invoice_hours"))
SHEET = Parameter(("sheet", "timesheet_entry"))
TOOLS = (
    Tool(
        "line",
        ("read_invoice_line", "parse_billed_line"),
        (
            "Extract hours and rate from one invoice entry.",
            "Read the billed quantity and unit rate.",
        ),
        (LINE,),
    ),
    Tool(
        "sheet",
        ("inspect_timesheet", "read_time_evidence"),
        (
            "Identify signed, unsigned, or missing time evidence.",
            "Find approved hours on a signed timesheet.",
        ),
        (SHEET,),
    ),
    Tool(
        "hours",
        ("compare_billed_hours", "reconcile_line_hours"),
        (
            "Compare billed hours with signed time evidence.",
            "Report an hours mismatch or missing signed evidence.",
        ),
        (BILLED, SHEET),
    ),
    Tool(
        "rate",
        ("compare_hourly_rates", "check_line_rate"),
        (
            "Compare invoice rate to the agreed rate.",
            "Compute billed minus contracted hourly price.",
        ),
        (
            Parameter(("billed_rate", "invoice_rate")),
            Parameter(("agreed_rate", "contract_rate")),
        ),
    ),
    Tool(
        "packet",
        ("stage_dispute_packet", "save_reconcile_draft"),
        (
            "Stage an unsent line-item reconciliation note.",
            "Save a draft evidence packet without contacting anyone.",
        ),
        (
            Parameter(("invoice", "bill_ref")),
            Parameter(("work", "line_label")),
            Parameter(("note", "finding")),
        ),
    ),
)

SCHEMA = Schema(
    "bookkeeper_invoice_dispute_packet",
    TOOLS,
    (
        Task(
            "stage_evidence_packet",
            (
                (
                    User(
                        (
                            "Stage an unsent hours review for {invoice}, {work}. Invoice: {line}; timesheet: {sheet}. Compare hours only if signed; flag missing evidence instead.",
                            "For {work} on {invoice}, the charge is {line} and the time record is {sheet}. Save a draft of the hours finding or the evidence still needed. Don't send.",
                            "Leave a draft packet for {invoice}'s {work}: billed line {line}, sheet {sheet}. Compare the hours if verified; otherwise note what to request. Keep it internal.",
                        )
                    ),
                    Call("line", line="{line}", save_as="entry"),
                    Call(
                        "hours",
                        billed="{entry.billed}",
                        sheet="{sheet}",
                        save_as="comparison",
                    ),
                    Call(
                        "packet",
                        invoice="{invoice}",
                        work="{work}",
                        note="{comparison.note}",
                    ),
                    Assistant(("{work}: packet {result.status}. {comparison.note}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_billed_line",
            (
                (
                    User(
                        (
                            "What's the hours and rate breakdown on this {work} charge: {line}?",
                            "Pull just the billed hours and unit price from {line} for {work}.",
                            "Read this line without opening a dispute: {work}, {line}. How many hours and at what rate?",
                        )
                    ),
                    Call("line", line="{line}"),
                    Assistant(
                        (
                            "{work} was billed at {result.billed} hours and ${result.rate}/h.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_time_evidence",
            (
                (
                    User(
                        (
                            "Timesheet entry for {work}: {sheet}. Is there signed time evidence? Don't prepare a dispute yet.",
                            "Before I challenge anything for {work}, check only whether this sheet is signed: {sheet}.",
                            "For the timesheet review on {work}, the file says {sheet}. Tell me the evidence status; no draft.",
                        )
                    ),
                    Call("sheet", sheet="{sheet}"),
                    Assistant(
                        (
                            "Timesheet evidence for {work}: {result.evidence}. No packet staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "report_hour_comparison",
            (
                (
                    User(
                        (
                            "Compare {work}: {billed}h billed, timesheet {sheet}. Report only; no draft.",
                            "For {work}, do {billed} invoiced hours agree with {sheet} on the time record? Don't save anything.",
                            "I'm reviewing the hours on {work}: the invoice says {billed}h and the sheet says {sheet}. What can we conclude?",
                        )
                    ),
                    Call("hours", billed="{billed}", sheet="{sheet}"),
                    Assistant(("{result.note} No packet staged.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "report_rate_comparison",
            (
                (
                    User(
                        (
                            "{work} was billed at ${billed_rate}/h; the purchase order says ${agreed_rate}/h. What's billed minus agreed?",
                            "Check just the unit rate for {work}: contract ${agreed_rate}/h, invoice ${billed_rate}/h.",
                            "How does the ${billed_rate}/h charge for {work} compare to the agreed ${agreed_rate}/h? Don't start a claim.",
                        )
                    ),
                    Call(
                        "rate", billed_rate="{billed_rate}", agreed_rate="{agreed_rate}"
                    ),
                    Assistant(
                        (
                            "Invoice rate minus agreed rate: {result.difference} dollars per hour.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "line": (direct_case, _read_line),
    "sheet": (direct_case, _inspect_sheet),
    "hours": (direct_case, _compare_hours),
    "rate": (direct_case, _compare_rate),
    "packet": (direct_case, _stage_packet),
}
