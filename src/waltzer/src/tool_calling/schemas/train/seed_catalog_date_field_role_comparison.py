"""Distinguish printed, accession, and donor receipt dates by document role."""

from datetime import date, timedelta
from random import Random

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


def _fixtures():
    """Draw same-date and different-date filings, missing documents, and audit conflicts."""
    rng = Random(270603)
    refs = iter(rng.sample(range(13000, 97000), 6000))
    maps, imprints, ledgers, receipts, audits = {}, {}, {}, {}, {}
    start = date(1938, 1, 1)
    for _ in range(1200):
        accession, packet, ledger, slip, audit = (f"AR{next(refs)}" for _ in range(5))
        day = start + timedelta(days=rng.randrange(27000))
        printed = day + timedelta(days=rng.choice((0, 0, -7, -35)))
        received = day + timedelta(days=rng.choice((0, 0, -3, -12)))
        recorded = day + timedelta(days=rng.choice((0, 0, 0, 0, 1)))
        audited = day + timedelta(days=rng.choice((0, 0, -1, 1)))
        maps[accession] = {"packet": packet, "ledger": ledger, "receipt": slip}
        imprints[packet] = {
            "date": printed.isoformat(),
            "field": rng.choice(("Date", "Dated")),
        }
        ledgers[ledger] = {
            "date": recorded.isoformat(),
            "field": rng.choice(("Date", "Received")),
            "audit": audit,
        }
        receipts[slip] = {
            "date": received.isoformat() if rng.random() < 0.78 else "not documented",
            "field": rng.choice(("Date", "Received")),
        }
        audits[audit] = audited.isoformat() if rng.random() < 0.85 else None
    return maps, imprints, ledgers, receipts, audits


MAPS, IMPRINTS, LEDGERS, RECEIPTS, AUDITS = _fixtures()


def _cases(rng, count):
    """Offer multiple views of the same archive records without encoding state in refs."""
    for accession in rng.sample(tuple(MAPS), count):
        yield {"accession": accession, **MAPS[accession]}


def _documents(accession):
    """Read the finding aid's references, classified by document role."""
    return MAPS[accession]


def _imprint(packet):
    """Read the date in the printed packet text."""
    return IMPRINTS[packet]


def _ledger(ledger):
    """Read the date of registration in the accession ledger."""
    return LEDGERS[ledger]


def _receipt(receipt):
    """Read the donor handover date only when the acknowledgment documents it."""
    row = RECEIPTS[receipt]
    if row["date"] == "not documented":
        return {"date": row["date"]}
    return row


def _audit(audit, recorded):
    """Test the ledger date against an independent registrar's daybook."""
    second = AUDITS[audit]
    if second is None:
        return {
            "finding": f"Ledger: {recorded}. No independent daybook date is available."
        }
    if second == recorded:
        return {
            "finding": f"Ledger and daybook independently agree on accession date {recorded}."
        }
    return {
        "finding": f"Ledger: {recorded}; daybook: {second}. Leave the accession date dispute open."
    }


def _task(task_id, prompts, *steps, reply):
    """Use shared prompt wording whether dates agree, conflict, or are absent."""
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "seed_catalog_date_field_role_comparison",
    (
        Tool(
            "documents",
            ("find_date_documents", "accession_sources"),
            (
                "Read packet, ledger and donor document refs.",
                "Find source IDs by archival role.",
            ),
            (Parameter(("accession", "catalog_record")),),
        ),
        Tool(
            "imprint",
            ("read_packet_imprint", "printed_date"),
            ("Read the packet's printed date.", "Fetch the date from packet printing."),
            (Parameter(("packet", "imprint_ref")),),
        ),
        Tool(
            "ledger",
            ("read_accession_ledger", "registration_date"),
            (
                "Read registrar's accession date and audit link.",
                "Look up the registration date in its ledger.",
            ),
            (Parameter(("ledger", "ledger_ref")),),
        ),
        Tool(
            "receipt",
            ("read_donor_acknowledgment", "donor_receipt_date"),
            (
                "Read donor handover date from its acknowledgment.",
                "Check the donor document for receipt date.",
            ),
            (Parameter(("receipt", "ack_ref")),),
        ),
        Tool(
            "audit",
            ("compare_accession_daybook", "verify_registration_date"),
            (
                "Compare an accession date with the independent daybook.",
                "Check a ledger date against the registrar's second record.",
            ),
            (
                Parameter(("audit", "daybook_ref")),
                Parameter(("recorded", "ledger_date")),
            ),
        ),
    ),
    (
        _task(
            "print_only",
            (
                "For imprint {packet}, what date was printed on the packet itself?",
                "Read the date on packet {packet}, not the registrar or donor date.",
                "Which value is on the printed label at {packet}? Just the packet date.",
            ),
            Call("imprint", packet="{packet}"),
            reply="Printed date: {result.date} (field ‘{result.field}’).",
        ),
        _task(
            "ledger_only",
            (
                "What day did the registrar log the accession in ledger row {ledger}?",
                "Only accession registration, please: read the date from {ledger}.",
                "Use ledger {ledger} to report the registration date, not donor handover.",
            ),
            Call("ledger", ledger="{ledger}"),
            reply="Accession date: {result.date} (ledger field ‘{result.field}’).",
        ),
        _task(
            "donor_only",
            (
                "Which receipt date does the donor acknowledgment {receipt} document?",
                "For {receipt}, report when the donor's packet was received, if documented there.",
                "Find the donor handover date in {receipt}; don't substitute a ledger date.",
            ),
            Call("receipt", receipt="{receipt}"),
            reply="Donor receipt date: {result.date}.",
        ),
        _task(
            "assign_roles",
            (
                "Assign the printed, accession and donor receipt dates for {accession} from their respective records. No edits.",
                "Read the three linked date sources for {accession}. Keep their roles distinct even if dates match.",
                "Which dates belong in each of the three date fields for {accession}? Cite the linked source IDs.",
            ),
            Call("documents", save_as="sources", accession="{accession}"),
            Call("imprint", save_as="imprint", packet="{sources.packet}"),
            Call("ledger", save_as="entry", ledger="{sources.ledger}"),
            Call("receipt", receipt="{sources.receipt}"),
            reply="Printed ({sources.packet}): {imprint.date}. Accession ({sources.ledger}): {entry.date}. Donor receipt ({sources.receipt}): {result.date}.",
        ),
        _task(
            "hold_receipt",
            (
                "I only have ledger {ledger}. Can its date fill the donor receipt field? Check the ledger's date role before anything changes.",
                "Someone wants to copy the date from {ledger} into donor receipt. Read it but don't edit; no donor paperwork was supplied.",
                "Look up what date ledger {ledger} records. I don't have evidence to put it into the donor field.",
            ),
            Call("ledger", ledger="{ledger}"),
            reply="{result.date} documents accession registration. That alone doesn't establish donor receipt; leave the donor field unchanged.",
        ),
        _task(
            "verify_ledger",
            (
                "Verify ledger {ledger} against its linked independent daybook. Don't change either date.",
                "Read {ledger} and check whether the registrar's daybook supports its accession date.",
                "Can the date in {ledger} be corroborated by its daybook entry? Retain any disagreement.",
            ),
            Call("ledger", save_as="entry", ledger="{ledger}"),
            Call("audit", audit="{entry.audit}", recorded="{entry.date}"),
            reply="{result.finding}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "documents": (direct_case, _documents),
    "imprint": (direct_case, _imprint),
    "ledger": (direct_case, _ledger),
    "receipt": (direct_case, _receipt),
    "audit": (direct_case, _audit),
}
