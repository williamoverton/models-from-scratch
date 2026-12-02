"""Keep observed common-day usage separate from documented whole-period averages."""

from fractions import Fraction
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
    rng = Random(731829)
    refs = rng.sample(range(100000, 999999), 512)
    coverage = [True, False] * 256
    rng.shuffle(coverage)
    for ref, complete in zip(refs, coverage):
        offset = rng.randint(1, 3)
        a = {
            day: rng.randint(0, 15) for day in range(1, offset + rng.randint(2, 7) + 1)
        }
        b = {
            day: rng.randint(0, 15)
            for day in range(offset + 1, offset + rng.randint(2, 8) + 1)
        }
        shared = sorted(a.keys() & b.keys())
        audit = sum(b[day] - a[day] for day in shared) + rng.choice((0, 0, -3, 2))
        totals = tuple(
            rng.choice((sum(days.values()), sum(days.values()), None))
            for days in (a, b)
        )
        for days in (a, b):
            for day in days:
                if day not in shared and rng.randrange(7) == 0:
                    days[day] = None
        if not complete:
            for days, day in rng.sample(
                [(days, day) for days in (a, b) for day in shared],
                rng.randint(1, 2 * len(shared)),
            ):
                days[day] = None
        yield f"N{ref}", (a, b, totals, audit)


_FILES = dict(_fixtures())


def _coverage(file):
    a, b, _, _ = _FILES[file]
    return {"windows": f"A days {min(a)}–{max(a)}; B days {min(b)}–{max(b)}"}


def _gaps(file):
    a, b, _, _ = _FILES[file]
    return {
        label: ", ".join(str(day) for day, value in days.items() if value is None)
        or "none"
        for label, days in (("a", a), ("b", b))
    }


def _common(file):
    a, b, _, _ = _FILES[file]
    days = sorted(a.keys() & b.keys())
    paired = [day for day in days if a[day] is not None and b[day] is not None]
    left, right = sum(a[day] for day in paired), sum(b[day] for day in paired)
    values = (
        f"{left} vs {right} units, B−A {right - left:+}"
        if paired
        else "no paired totals"
    )
    return {
        "paired": f"{len(paired)}/{len(days)} common days: {values}",
        "delta": str(right - left) if len(paired) == len(days) else "unknown",
    }


def _averages(file):
    a, b, totals, _ = _FILES[file]

    def basis(days, total):
        return (
            f"{total}/{len(days)} = {Fraction(total, len(days))} units/day"
            if total is not None
            else f"unknown ({len(days)} days; no documented total)"
        )

    return {"a": basis(a, totals[0]), "b": basis(b, totals[1])}


def _audit(file, delta):
    saved = _FILES[file][3]
    status = "matches" if int(delta) == saved else "differs from"
    return {
        "finding": f"Observed {delta} {status} the independently filed B−A of {saved} units."
    }


def _cases(rng, count):
    for file in rng.sample(tuple(_FILES), count):
        yield {"file": file}


def _audit_cases(complete):
    def cases(rng, count):
        eligible = [
            file for file in _FILES if (_common(file)["delta"] != "unknown") == complete
        ]
        for file in rng.sample(eligible, count):
            yield {"file": file}

    return cases


_AUDIT_PROMPTS = User(
    (
        "For {file}, compute the common-day change and check it against the filed worksheet.",
        "Reconcile {file}'s observed overlap delta with the separate tally; don't fill gaps.",
        "Audit the overlap for {file}: derive B minus A from readings and compare with the worksheet.",
    )
)


_FILE = Parameter(("file", "comparison_ref"))
_SHARED = Assistant(
    (
        "{result.paired}. Full common-day delta: {result.delta}. Missing readings aren't zero.",
    )
)
_SCENARIOS = (
    (
        "windows",
        "coverage",
        (
            "What days does each period in {file} cover? I only need the windows.",
            "List A and B's recorded date spans for {file}, not the usage.",
            "Read {file}'s period boundaries; no consumption calculation yet.",
        ),
        Assistant(("{result.windows}.",)),
    ),
    (
        "gaps",
        "gaps",
        (
            "Before we discuss filling anything in {file}, which daily readings are missing in each period?",
            "Find the blank days in A and B for {file}; I don't have replacement readings yet.",
            "Just check {file} for unread days. Leave any blanks as they are.",
        ),
        Assistant(
            (
                "Missing A days: {result.a}. Missing B days: {result.b}. No readings filled.",
            )
        ),
    ),
    (
        "paired_usage",
        "common",
        (
            "Compare A and B in {file} only on shared days with both actual readings.",
            "For {file}, compare like-for-like daily usage; leave unmatched readings unknown.",
            "Give the observed paired-day totals for {file}, not whole-period averages.",
        ),
        _SHARED,
    ),
    (
        "period_rate",
        "averages",
        (
            "For {file}, use the documented totals to get the two whole-period daily averages.",
            "What are the A and B units per day across their own full windows in {file}?",
            "Normalize each full total in {file} by its period length; don't use the overlap.",
        ),
        Assistant(("Whole-period averages — A: {result.a}; B: {result.b}.",)),
    ),
)

SCHEMA = Schema(
    "household_utility_shared_days_normalization",
    (
        Tool(
            "coverage",
            ("read_period_windows", "billing_spans"),
            ("Read both day ranges.", "Show A and B coverage dates."),
            (_FILE,),
        ),
        Tool(
            "gaps",
            ("list_missing_days", "reading_gaps"),
            (
                "Find absent daily readings by period.",
                "List blanks without filling them.",
            ),
            (_FILE,),
        ),
        Tool(
            "common",
            ("compare_paired_days", "overlap_usage"),
            (
                "Compare actual readings on shared days.",
                "Total only days observed in both windows.",
            ),
            (_FILE,),
        ),
        Tool(
            "averages",
            ("full_period_averages", "documented_daily_rates"),
            (
                "Divide documented totals by full window lengths.",
                "Compute separate whole-window daily averages.",
            ),
            (_FILE,),
        ),
        Tool(
            "audit",
            ("check_filed_overlap", "audit_overlap_delta"),
            (
                "Check full overlap delta against a separate worksheet.",
                "Compare supplied B−A with the independent overlap tally.",
            ),
            (_FILE, Parameter(("delta", "observed_change"))),
        ),
    ),
    tuple(
        Task(name, ((User(prompts), Call(tool), reply),), _cases)
        for name, tool, prompts, reply in _SCENARIOS
    )
    + (
        Task(
            "separate_normalizations",
            (
                (
                    User(
                        (
                            "For {file}, give the observed paired-day comparison and the documented whole-period daily averages separately.",
                            "Compare actual usage on matched days in {file}, then report each full-window daily average on its own basis.",
                            "Show both views for {file}: totals on days with two readings, and daily rates from the documented full periods.",
                        )
                    ),
                    Call("common"),
                    Call("averages", save_as="full", file="{file}"),
                    Assistant(
                        (
                            "{result.paired}. Separately, whole-period averages — A: {full.a}; B: {full.b}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "independent_overlap_check",
            (
                (
                    _AUDIT_PROMPTS,
                    Call("common"),
                    Call(
                        "audit", save_as="audit", file="{file}", delta="{result.delta}"
                    ),
                    Assistant(("{result.paired}. {audit.finding}",)),
                ),
            ),
            _audit_cases(True),
        ),
        Task(
            "incomplete_overlap_check",
            (
                (
                    _AUDIT_PROMPTS,
                    Call("common"),
                    Assistant(
                        (
                            "{result.paired}. At least one common day lacks a paired reading, so the full delta "
                            "is unknown and can't be checked against the worksheet.",
                        )
                    ),
                ),
            ),
            _audit_cases(False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("coverage", _coverage),
        ("gaps", _gaps),
        ("common", _common),
        ("averages", _averages),
        ("audit", _audit),
    )
}
