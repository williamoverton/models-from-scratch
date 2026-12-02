"""Separate plans, observed press runs, and gaps in paper print records."""

from datetime import date, timedelta
from functools import partial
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


def _records():
    rng = Random(5077)
    base = date(1972, 2, 1)
    states = [
        (planned, observed, agrees, base + timedelta(days=offset))
        for planned, observed, agrees in (
            (True, True, True),
            (True, True, False),
            (True, False, False),
            (False, True, False),
            (False, False, False),
        )
        for offset in rng.sample(range(365), 190)
    ]
    rng.shuffle(states)
    ids = iter(rng.sample(range(1000, 9999), len(states) * 3))
    plans, logs, scopes, catalog = {}, {}, {}, {}
    for planned, observed, agrees, day in states:
        print_id, assigned, other = (f"R{next(ids)}" for _ in range(3))
        planned_day = day - timedelta(days=rng.randint(1, 4)) if observed else day
        plans[print_id] = (
            {"run": assigned, "date": planned_day.isoformat()}
            if planned
            else {"run": "not listed"}
        )
        logs[print_id] = (
            {"run": assigned if agrees else other, "date": day.isoformat()}
            if observed
            else {"run": "no entry"}
        )
        window_end = day + timedelta(days=rng.randint(7, 21))
        scopes[print_id] = {
            "window": f"{day.isoformat()} to {window_end.isoformat()}",
            "coverage": rng.choice(
                ("complete for that window", "loose pages only", "one week missing")
            ),
        }
        catalog[print_id] = {
            "note": rng.choice(
                ("original impression", "impression undated", "edition unresolved")
            )
        }
    return plans, logs, scopes, catalog


_PLANS, _LOGS, _SCOPES, _CATALOG = _records()


def _state(print_id):
    plan, logged = _PLANS[print_id]["run"], _LOGS[print_id]["run"]
    return plan != "not listed", logged != "no entry", plan == logged


def _cases(rng, count, *, state=None):
    return (
        {"print_id": key}
        for key in rng.sample(
            [key for key in _PLANS if state is None or _state(key) == state], count
        )
    )


def _plan(print_id):
    return _PLANS[print_id]


def _log(print_id):
    return _LOGS[print_id]


def _scope(print_id):
    return _SCOPES[print_id]


def _note(print_id):
    return _CATALOG[print_id]


def _confirm(print_id, run):
    if _state(print_id) != (True, True, True) or _LOGS[print_id]["run"] != run:
        raise ValueError("confirmation requires the same run in both sources")
    return {"status": "confirmation filed"}


PLAN = Call("plan", print_id="{print_id}", save_as="plan")
LOG = Call("log", print_id="{print_id}", save_as="log")
CONFIRM = User(
    (
        "Check the plan and press log for decorative print {print_id}. Mark a planned reprint confirmed only if the log records that exact run. Otherwise tell me what you found.",
        "Did a scheduled reprint for {print_id} actually run? Compare the plan with the press log; only file confirmation for a run in both.",
        "For {print_id}, reconcile the schedule and recorded press runs. File the planned-reprint confirmation if the run references agree; don't edit on other evidence.",
    )
)


def _reconcile(task_id, state, reply):
    _, observed, agrees = state
    if agrees:
        calls = (Call("confirm", print_id="{print_id}", run="{log.run}"),)
    elif not observed:
        calls = (Call("scope", print_id="{print_id}", save_as="coverage"),)
    else:
        calls = ()
    return Task(
        task_id,
        ((CONFIRM, PLAN, LOG, *calls, Assistant((reply,))),),
        partial(_cases, state=state),
    )


PRINT = Parameter(("print_id", "paper_badge"))
SIMULATIONS = {
    "plan": (direct_case, _plan),
    "log": (direct_case, _log),
    "scope": (direct_case, _scope),
    "note": (direct_case, _note),
    "confirm": (direct_case, _confirm),
}
SCHEMA = Schema(
    id="museum_badge_archive_reprint_negative_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "plan",
            ("read_reprint_plan", "planned_run"),
            (
                "Read the run reference in the reprint schedule.",
                "Look up planned work, not observed printing.",
            ),
            (PRINT,),
        ),
        Tool(
            "log",
            ("read_press_log", "observed_reprint_run"),
            (
                "Read an observed reprint reference from the press log.",
                "Get the recorded run, or report no entry.",
            ),
            (PRINT,),
        ),
        Tool(
            "scope",
            ("read_log_coverage", "press_log_scope"),
            (
                "Read the available press log's dates and completeness.",
                "Get the window and gaps of the log consulted for a print.",
            ),
            (PRINT,),
        ),
        Tool(
            "note",
            ("read_catalog_edition_note", "current_impression_note"),
            (
                "Read the current catalog note on one paper print.",
                "Fetch the filed impression note without evaluating press evidence.",
            ),
            (PRINT,),
        ),
        Tool(
            "confirm",
            ("file_reprint_confirmation", "confirm_planned_run"),
            (
                "File confirmation for a planned run corroborated by the log.",
                "Record a confirmed planned reprint by exact run reference.",
            ),
            (PRINT, Parameter(("run", "run_ref"))),
        ),
    ),
    tasks=(
        _reconcile(
            "confirmed",
            (True, True, True),
            "{result.status}: scheduled run {log.run} was logged on {log.date}.",
        ),
        _reconcile(
            "different_run",
            (True, True, False),
            "The log records {log.run} on {log.date}, not scheduled run {plan.run}. No confirmation filed.",
        ),
        _reconcile(
            "plan_only",
            (True, False, False),
            "Run {plan.run} was planned for {plan.date}. No entry in {coverage.window} ({coverage.coverage}); that doesn't prove it never ran. No confirmation filed.",
        ),
        _reconcile(
            "log_only",
            (False, True, False),
            "The log records {log.run} on {log.date}, but there is no documented plan. No planned-run confirmation filed.",
        ),
        _reconcile(
            "undocumented",
            (False, False, False),
            "No plan and no entry in {coverage.window} ({coverage.coverage}). Status is undocumented, not disproved. No confirmation filed.",
        ),
        Task(
            "schedule_only",
            (
                (
                    User(
                        (
                            "Read the proposed reprint schedule entry for {print_id}; I don't need evidence of printing.",
                            "What does the reprint plan list for {print_id}, if anything?",
                            "Show just the planned run reference for paper print {print_id}.",
                        )
                    ),
                    PLAN,
                    Assistant(("Schedule entry for {print_id}: {plan.run}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "log_only_read",
            (
                (
                    User(
                        (
                            "What does the press log record for {print_id}? Ignore the proposed schedule.",
                            "Pull just the observed reprint entry for {print_id} from the press log.",
                            "Read the run logged for {print_id}, reporting any missing entry as a gap in the log.",
                        )
                    ),
                    LOG,
                    Assistant(("Press-log entry for {print_id}: {log.run}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_coverage",
            (
                (
                    User(
                        (
                            "Before I interpret a missing entry for {print_id}, what dates and gaps does the available log cover?",
                            "Give me the press log's coverage for {print_id}, not its run entry.",
                            "How complete is the available log consulted for {print_id}, and for what window?",
                        )
                    ),
                    Call("scope", print_id="{print_id}"),
                    Assistant(("Coverage for {result.window}: {result.coverage}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "note_not_proof",
            (
                (
                    User(
                        (
                            "Read the existing edition note on {print_id}. Someone mentioned a reprint, but I haven't supplied evidence to change it.",
                            "What impression note is currently filed for {print_id}? Leave it as is; the run isn't verified.",
                            "Show the catalog wording on {print_id}. A rumor about a rerun isn't a reason to replace it.",
                        )
                    ),
                    Call("note", print_id="{print_id}"),
                    Assistant(("Current note: {result.note}. I didn't change it.",)),
                ),
            ),
            _cases,
        ),
    ),
)
