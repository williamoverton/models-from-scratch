"""Distinguish a filter inspection from a documented replacement."""

from datetime import date, timedelta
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


def _cases(rng, count, *, agrees=True):
    for _ in range(count):
        unit = rng.choice(
            ("hall return", "attic return", "office purifier", "bedroom purifier")
        )
        last = date(2025, 1, 1) + timedelta(days=rng.randrange(350))
        visit = last + timedelta(days=rng.randrange(30, 65))
        installed = visit - timedelta(days=rng.randrange(1, 6))
        observed = (
            installed if agrees else installed - timedelta(days=rng.randrange(1, 6))
        )
        period = rng.choice((60, 90, 120))
        yield {
            "unit": unit,
            "ledger": f"{last} replaced; {visit} inspected",
            "slip": f"{visit} / inspected",
            "closed_slip": f"{visit} / replaced on {installed}",
            "slip_install": str(installed),
            "log": f"{unit} / new filter fitted {observed}",
            "plan": f"{period} days",
        }


def _conflict_cases(rng, count):
    yield from _cases(rng, count, agrees=False)


def _history(ledger):
    entries = [item.split() for item in ledger.split("; ")]
    return {
        "last": max(day for day, event in entries if event == "replaced"),
        "events": ledger,
    }


def _read_slip(slip):
    visit, work = slip.split(" / ")
    return {
        "visit": visit,
        "install": work.removeprefix("replaced on ")
        if work.startswith("replaced on ")
        else "none",
    }


def _verify_fit(unit, recorded_install, household_log):
    observed_unit, record = household_log.split(" / ")
    observed_day = record.removeprefix("new filter fitted ")
    confirmed = observed_unit == unit and recorded_install == observed_day
    return {
        "observed": observed_day,
        "effective": recorded_install if confirmed else "unverified",
    }


def _record_fit(unit, effective_date):
    day = date.fromisoformat(effective_date)
    entry = blake2s(f"{unit}/{day}".encode(), digest_size=4).hexdigest()
    return {"entry": entry, "effective": str(day), "previous_entries": "unchanged"}


def _review_due(last_install, interval):
    return {
        "due": str(
            date.fromisoformat(last_install) + timedelta(days=int(interval.split()[0]))
        )
    }


def _param(name, alias):
    return Parameter((name, alias))


TOOLS = (
    Tool(
        "history",
        ("filter_history", "read_filter_ledger"),
        (
            "Find the latest replacement in the dated ledger.",
            "Separate replacement dates from other filter events.",
        ),
        (_param("ledger", "event_list"),),
    ),
    Tool(
        "slip",
        ("read_service_slip", "extract_filter_work"),
        (
            "Read the visit and actual install dates from a slip.",
            "Extract filter work without updating the ledger.",
        ),
        (_param("slip", "work_note"),),
    ),
    Tool(
        "verify",
        ("verify_filter_install", "compare_fit_evidence"),
        (
            "Compare the slip install date with the household log.",
            "Confirm a fit date only when both records agree for the unit.",
        ),
        (
            _param("unit", "filter_location"),
            _param("recorded_install", "slip_install_day"),
            _param("household_log", "home_entry"),
        ),
    ),
    Tool(
        "record",
        ("record_filter_replacement", "append_verified_fit"),
        (
            "Append a verified replacement at its effective date.",
            "Save a confirmed install without rewriting history.",
        ),
        (_param("unit", "filter_location"), _param("effective_date", "fit_day")),
    ),
    Tool(
        "due",
        ("calculate_filter_due", "advance_fit_date"),
        (
            "Add the stated interval to the last install date.",
            "Calculate the next review from the replacement anchor.",
        ),
        (_param("last_install", "anchor_day"), _param("interval", "review_period")),
    ),
)

HISTORY = Call("history", ledger="{ledger}", save_as="history")
VERIFY_AND_RECORD = User(
    (
        "For {unit}, append a replacement only if these agree: service slip {closed_slip}; household log {log}. Keep the old history.",
        "Check the fit date for {unit}. Slip: {closed_slip}. Home log: {log}. If they agree, add the replacement without editing old entries.",
        "Update {unit} with a new replacement entry only if the slip ({closed_slip}) and home log ({log}) confirm the same fit date.",
    )
)
EVIDENCE = (
    Call("slip", slip="{closed_slip}", save_as="work"),
    Call(
        "verify",
        unit="{unit}",
        recorded_install="{work.install}",
        household_log="{log}",
        save_as="fit",
    ),
)

SCHEMA = Schema(
    "home_filter_service_record_interval",
    TOOLS,
    (
        Task(
            "past_events",
            (
                (
                    User(
                        (
                            "Show the recorded filter history for {unit}, not a schedule: {ledger}.",
                            "Which entry last changed the filter in this {unit} ledger? {ledger}.",
                            "Read back the past events and flag the last replacement for {unit}: {ledger}.",
                        )
                    ),
                    HISTORY,
                    Assistant(
                        ("{unit}: {history.events}. Last replacement: {history.last}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspection_only",
            (
                (
                    User(
                        (
                            "For {unit} the slip says {slip}. Can I count it as a new filter?",
                            "Does this {unit} slip document a replacement? {slip}. Don't change the log.",
                            "Look at {slip} for {unit}. Is there an install date on it?",
                        )
                    ),
                    Call("slip", slip="{slip}", save_as="work"),
                    Assistant(
                        (
                            "The {work.visit} visit has no documented installation. It doesn't reset the interval, and I didn't change the ledger.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "scheduled_review",
            (
                (
                    User(
                        (
                            "On {unit}, the filter interval is {plan} from replacement. When is the next review? Ledger: {ledger}.",
                            "Work out the next filter review for {unit} using {plan} from the most recent replacement in {ledger}.",
                            "The schedule for {unit} runs {plan} from a new filter, not an inspection. Use {ledger} to get the next date.",
                        )
                    ),
                    HISTORY,
                    Call("due", last_install="{history.last}", interval="{plan}"),
                    Assistant(
                        (
                            "Next review: {result.due}, based on the {history.last} replacement.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "record_agreement",
            (
                (
                    VERIFY_AND_RECORD,
                    *EVIDENCE,
                    Call("record", unit="{unit}", effective_date="{fit.effective}"),
                    Assistant(
                        (
                            "Added replacement {result.entry} effective {result.effective}, not the slip's {work.visit} visit date. Prior entries are unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preserve_conflict",
            (
                (
                    VERIFY_AND_RECORD,
                    *EVIDENCE,
                    Assistant(
                        (
                            "I left the ledger unchanged. The slip says {work.install}, but the household log says {fit.observed}. The effective date isn't verified.",
                        )
                    ),
                ),
            ),
            _conflict_cases,
        ),
        Task(
            "preview_review_after_verified_fit",
            (
                (
                    User(
                        (
                            "Verify {unit}'s slip install date {slip_install} against {log}. Compare the ledger ({ledger}) and confirmed-fit review dates at {plan} from replacement. No edits.",
                            "First check {unit}'s slip date {slip_install} against the home log ({log}). Then compare review dates from {ledger} and the confirmed fit, using {plan}. Don't save.",
                            "Does {log} confirm the slip's {slip_install} fit for {unit}? Compare its review date with the one from {ledger}, both {plan} after replacement. No writes.",
                        )
                    ),
                    Call(
                        "verify",
                        unit="{unit}",
                        recorded_install="{slip_install}",
                        household_log="{log}",
                        save_as="fit",
                    ),
                    HISTORY,
                    Call(
                        "due",
                        last_install="{history.last}",
                        interval="{plan}",
                        save_as="current_review",
                    ),
                    Call(
                        "due",
                        last_install="{fit.effective}",
                        interval="{plan}",
                        save_as="revised_review",
                    ),
                    Assistant(
                        (
                            "Ledger ({history.last}): {current_review.due}. Confirmed fit ({fit.effective}): {revised_review.due}. No edits.",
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
    "history": (direct_case, _history),
    "slip": (direct_case, _read_slip),
    "verify": (direct_case, _verify_fit),
    "record": (direct_case, _record_fit),
    "due": (direct_case, _review_due),
}
