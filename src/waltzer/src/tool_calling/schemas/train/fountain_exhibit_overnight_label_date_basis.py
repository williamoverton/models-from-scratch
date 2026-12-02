"""Allocate overnight archival run time to exhibit days, not assumed calendar days."""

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


_DAY = 1440


def _time(minutes):
    hour, minute = divmod(minutes, 60)
    return f"{hour:02d}:{minute:02d}"


def _stamp(day, minutes):
    offset, minute = divmod(minutes, _DAY)
    return f"{day + timedelta(days=offset)} {_time(minute)}"


def _split(start, end, cutoff):
    parts = []
    cursor = start
    while cursor < end:
        label = (cursor - cutoff) // _DAY
        limit = min(end, (label + 1) * _DAY + cutoff)
        parts.append((label, limit - cursor))
        cursor = limit
    return tuple(parts)


def _desk_daily(opened, closed, boundary):
    first = (opened - boundary) // _DAY
    last = (closed - 1 - boundary) // _DAY
    return tuple(
        (
            label,
            min(closed, (label + 1) * _DAY + boundary)
            - max(opened, label * _DAY + boundary),
        )
        for label in range(first, last + 1)
    )


def _show_parts(day, parts):
    return ", ".join(
        f"{day + timedelta(days=offset)} {minutes}m" for offset, minutes in parts
    )


def _fixtures():
    rng = Random(107069)
    outcomes = ["match", "mismatch", "unresolved"] * 220
    rng.shuffle(outcomes)
    for key, state in zip(rng.sample(range(1 << 36), len(outcomes)), outcomes):
        day = date(1982, 1, 2) + timedelta(days=rng.randrange(12000))
        cutoff = rng.choice((0, 120, 240, 360))
        start = rng.choice(
            (cutoff, cutoff - rng.choice((15, 45, 90)), rng.randrange(1040, 1439))
        )
        end = rng.choice(
            (
                cutoff + _DAY,
                cutoff + _DAY + rng.randrange(5, 245),
                _DAY + rng.randrange(0, 180),
            )
        )
        choices = (
            (0, cutoff or rng.choice((120, 240, 360)))
            if state == "unresolved"
            else (cutoff,)
        )
        # The desk's separate transcription can disagree in clock time or rollover.
        desk_end, desk_cutoff = end, cutoff
        if state == "mismatch":
            if rng.randrange(2):
                desk_end += rng.choice((-15, 15, 30))
            else:
                desk_cutoff = rng.choice([c for c in (0, 120, 240, 360) if c != cutoff])
        desk = (
            desk_cutoff,
            desk_end - start,
            _desk_daily(start, desk_end, desk_cutoff),
        )
        proof = f"{rng.getrandbits(45):012x}"
        yield f"{key:09x}", (day, start, end, choices, desk, proof)


_RUNS = dict(_fixtures())


def _clock(run):
    day, start, end, _, _, _ = _RUNS[run]
    return {
        "opened": _stamp(day, start),
        "closed": _stamp(day, end),
        "elapsed_m": end - start,
    }


def _basis(run):
    _, _, _, choices, _, _ = _RUNS[run]
    return {
        "boundary": " or ".join(map(_time, choices)),
        "status": "stated" if len(choices) == 1 else "unresolved",
    }


def _report(run):
    day, start, end, choices, _, proof = _RUNS[run]
    return {
        "elapsed_m": end - start,
        "days": "; ".join(
            f"{_time(c)} → {_show_parts(day, _split(start, end, c))}" for c in choices
        ),
        "boundary_status": "stated" if len(choices) == 1 else "unresolved",
        "desk_ref": proof,
    }


def _compare(run, desk_ref):
    _, start, end, choices, desk, proof = _RUNS[run]
    if desk_ref != proof:
        return {"status": "unlinked"}
    if len(choices) != 1:
        return {"status": "unresolved"}
    cutoff = choices[0]
    if (cutoff, end - start, _split(start, end, cutoff)) != desk:
        detail = (
            f"rollover {_time(desk[0])}" if cutoff != desk[0] else f"elapsed {desk[1]}m"
        )
        return {"status": "mismatch", "desk": detail}
    return {"status": "match"}


def _file(run, desk_ref):
    if _compare(run, desk_ref)["status"] != "match":
        return {"status": "not filed"}
    return {"receipt": f"days/{run}"}


def _cases(rng, count, *, status=None):
    pool = [
        run
        for run, record in _RUNS.items()
        if status is None or _compare(run, record[-1])["status"] == status
    ]
    for run in rng.sample(pool, count):
        yield {"run": run, "desk_ref": _RUNS[run][-1]}


_CLOCK = Call("clock", run="{run}")
_BASIS = Call("basis", run="{run}")
_REPORT = Call("report", run="{run}", save_as="report")
_AUDIT = User(
    (
        "Work out {run}'s exhibit-day durations. File them only with a resolved rollover and matching desk totals.",
        "For {run}, give elapsed and label-day minutes; only archive a settled split that the desk confirms.",
        "Calculate {run}'s rollover-based report. Record it only if the boundary is settled and the linked desk ledger agrees.",
    )
)


def _audit(status):
    steps = (_REPORT,)
    if status != "unresolved":
        steps += (
            Call("compare", run="{run}", desk_ref="{report.desk_ref}", save_as="audit"),
        )
    if status == "match":
        steps += (Call("file", run="{run}", desk_ref="{report.desk_ref}"),)
        suffix = " Desk agrees; filed as {result.receipt}."
    elif status == "mismatch":
        suffix = " Desk differs ({audit.desk}); nothing filed."
    else:
        suffix = " Rollover unresolved; these are alternatives. Nothing filed."
    return Task(
        status,
        (
            (
                _AUDIT,
                *steps,
                Assistant(("Elapsed {report.elapsed_m}m. {report.days}." + suffix,)),
            ),
        ),
        partial(_cases, status=status),
    )


def _read(id, prompts, call, reply):
    return Task(id, ((User(prompts), call, Assistant((reply,))),), _cases)


_RUN = Parameter(("run", "run_ref"))
_REF = Parameter(("desk_ref", "ledger_ref"))
SCHEMA = Schema(
    "fountain_exhibit_overnight_label_date_basis",
    (
        Tool(
            "clock",
            ("read_run_clock", "open_timesheet"),
            (
                "Read fixed-offset wall-clock times and elapsed minutes.",
                "Look up opening, closing and elapsed time before exhibit-day allocation.",
            ),
            (_RUN,),
        ),
        Tool(
            "basis",
            ("read_day_basis", "get_exhibit_rollover"),
            (
                "Read the stated or unresolved local exhibit-day boundary.",
                "Find the cutoff that starts the date on an exhibit label.",
            ),
            (_RUN,),
        ),
        Tool(
            "report",
            ("allocate_exhibit_minutes", "split_label_day_time"),
            (
                "Allocate elapsed minutes to starting-date labels, showing unresolved alternatives.",
                "Compute day durations from the run and its rollover, with desk reference.",
            ),
            (_RUN,),
        ),
        Tool(
            "compare",
            ("compare_desk_durations", "audit_overnight_split"),
            (
                "Compare allocation with independent desk clock records.",
                "Check rollover, elapsed time and daily totals against the linked desk ledger.",
            ),
            (_RUN, _REF),
        ),
        Tool(
            "file",
            ("file_exhibit_durations", "archive_day_totals"),
            (
                "File a resolved split only when the desk corroborates it.",
                "Record matching archival day durations.",
            ),
            (_RUN, _REF),
        ),
    ),
    (
        *(_audit(status) for status in ("match", "mismatch", "unresolved")),
        _read(
            "elapsed_only",
            (
                "How long was {run} open by the clock? No label-day breakdown.",
                "Give {run}'s recorded opening and closing times and total minutes.",
                "For {run}, report elapsed time only, not the display-date allocation.",
            ),
            _CLOCK,
            "{result.opened} to {result.closed} at a fixed offset: {result.elapsed_m} minutes.",
        ),
        _read(
            "basis_only",
            (
                "What local time resets the date on {run}'s label?",
                "Read the exhibit-day cutoff for {run}, including uncertainty.",
                "For {run}, is midnight the recorded rollover or is there another basis?",
            ),
            _BASIS,
            "Rollover {result.status}: {result.boundary}; each day uses its start date.",
        ),
        _read(
            "preview_only",
            (
                "Before I decide what goes in the archive, show me {run}'s day split.",
                "Preview elapsed and exhibit-day minutes for {run}; no approval to file yet.",
                "Show {run}'s date allocation, including alternatives if needed. Leave records alone.",
            ),
            _REPORT,
            "Elapsed {report.elapsed_m}m. {report.days}. Boundary {report.boundary_status}. Nothing filed.",
        ),
        _read(
            "ledger_check",
            (
                "Does {run}'s split match desk ledger {desk_ref}? Don't file.",
                "Check {run}'s exhibit-day totals against {desk_ref} without archiving anything.",
                "For {run}, compare its boundary and durations with desk entry {desk_ref}; give me only the verdict.",
            ),
            Call("compare", run="{run}", desk_ref="{desk_ref}"),
            "Comparison: {result.status}. Nothing filed.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("clock", _clock),
        ("basis", _basis),
        ("report", _report),
        ("compare", _compare),
        ("file", _file),
    )
}
