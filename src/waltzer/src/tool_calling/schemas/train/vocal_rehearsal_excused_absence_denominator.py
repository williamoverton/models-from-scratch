"""Audit participation over held dates without writing attendance marks."""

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
    rng = Random(80751)
    for _ in range(420):
        key = f"P{rng.getrandbits(40):010x}"
        days = rng.sample(range(1, 29), 4)
        cancelled = set(rng.sample(days, rng.randrange(4)))
        excused = set(rng.sample(days, rng.randrange(5)))
        marks = {day: rng.choice(("present", "absent", "open")) for day in days}
        yield (
            key,
            {
                "singer": rng.choice(("Sam", "Jules", "Devon", "Inez", "Tess", "Lee")),
                "days": days,
                "cancelled": cancelled,
                "excused": excused,
                "marks": marks,
                "omit": rng.choice((True, False)),
                "minimum": rng.choice((Fraction(1, 2), Fraction(2, 3), Fraction(3, 4))),
                "observer": rng.choice(("present", "absent")),
            },
        )


ROWS = dict(_fixtures())


def _dates(days):
    return ", ".join(f"Jun {day}" for day in sorted(days)) or "none"


def _calendar(period):
    row = ROWS[period]
    held = set(row["days"]) - row["cancelled"]
    return {
        "held": _dates(held),
        "cancelled": _dates(row["cancelled"]),
        "last_held": f"Jun {max(held)}",
    }


def _policy(period):
    row = ROWS[period]
    excuse = "omit excused dates" if row["omit"] else "count excused dates as misses"
    return f"Omit cancelled dates; {excuse} regardless of roll marks. Pass at or above {row['minimum']}."


def _person(period, singer):
    row = ROWS[period]
    if row["singer"] != singer:
        raise ValueError("Singer not on this participation sheet")
    return row


def _excuses(period, singer):
    return _dates(_person(period, singer)["excused"])


def _roll(period, singer):
    marks = _person(period, singer)["marks"]
    return "; ".join(
        f"{mark}: {_dates(day for day, status in marks.items() if status == mark)}"
        for mark in ("present", "absent", "open")
    )


def _observer(period, singer, date):
    row = _person(period, singer)
    if date != _calendar(period)["last_held"]:
        raise ValueError("Observer slip is for the latest held rehearsal")
    return row["observer"]


def _cases(rng, count):
    for period in rng.sample(list(ROWS), count):
        row = ROWS[period]
        held = set(row["days"]) - row["cancelled"]
        denominator = len(held - row["excused"] if row["omit"] else held)
        ordinary = held - row["excused"]
        low = sum(row["marks"][day] == "present" for day in ordinary)
        high = low + sum(row["marks"][day] == "open" for day in ordinary)
        if denominator == 0:
            summary = "No dates count (denominator 0), so the rate and threshold decision are undefined."
        else:
            minimum = row["minimum"]
            lower, upper = Fraction(low, denominator), Fraction(high, denominator)
            if lower >= minimum:
                outcome = "guaranteed to meet it"
            elif upper < minimum:
                outcome = "cannot meet it"
            else:
                outcome = "could meet it, but not guaranteed"
            summary = f"{low}/{denominator} to {high}/{denominator}; against the inclusive {minimum} minimum: {outcome}."
        latest = row["marks"][max(held)]
        check = (
            "the roll is open, so there is no roll mark to verify"
            if latest == "open"
            else "they agree"
            if latest == row["observer"]
            else "they disagree"
        )
        yield {
            "period": period,
            "singer": row["singer"],
            "summary": summary,
            "latest_mark": latest,
            "check": check,
        }


PERIOD = Parameter(("period", "review_ref"))
SINGER = Parameter(("singer", "member_name"))
DATES = Call("calendar", period="{period}", save_as="dates")
POLICY = Call("policy", period="{period}", save_as="policy")
EXCUSES = Call("excuses", period="{period}", singer="{singer}", save_as="excuses")
ROLL = Call("roll", period="{period}", singer="{singer}", save_as="roll")

SCHEMA = Schema(
    id="vocal_rehearsal_excused_absence_denominator",
    offer_all_tools=True,
    tools=(
        Tool(
            "calendar",
            ("rehearsal_dates", "held_and_cancelled"),
            (
                "Read held and cancelled dates.",
                "Find actual rehearsal dates and the latest held date.",
            ),
            (PERIOD,),
        ),
        Tool(
            "policy",
            ("participation_rule", "rate_policy"),
            (
                "Read absence treatment and participation threshold.",
                "Get the denominator policy and exact pass rate.",
            ),
            (PERIOD,),
        ),
        Tool(
            "excuses",
            ("approved_excuses", "excuse_dates"),
            (
                "Read dated approved excuses for a singer.",
                "List dates excused by the coordinator.",
            ),
            (PERIOD, SINGER),
        ),
        Tool(
            "roll",
            ("attendance_roll", "singer_roll"),
            (
                "Read raw present, absent and open dates.",
                "Look up a singer's recorded attendance by date.",
            ),
            (PERIOD, SINGER),
        ),
        Tool(
            "observer",
            ("rehearsal_observer", "independent_slip"),
            (
                "Read a separate observer slip for the latest held date.",
                "Get independent presence for the latest rehearsal date.",
            ),
            (PERIOD, SINGER, Parameter(("date", "held_day"))),
        ),
    ),
    tasks=(
        Task(
            "participation_range",
            (
                (
                    User(
                        (
                            "For {singer} in {period}, bound the participation rate and say if it meets the filed minimum. Leave open dates unmarked.",
                            "Compute the low and high participation fractions for {singer}, {period}; apply the actual cancellation and excuse rules. No roll changes.",
                            "Could {singer} make the attendance threshold for {period}? Use the filed dates and rules, and give the range without filling in unknowns.",
                        )
                    ),
                    DATES,
                    POLICY,
                    EXCUSES,
                    ROLL,
                    Assistant(("{summary} No attendance marks were changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "What does the {period} policy say about cancelled rehearsals and excused absences? Include the cutoff, not a singer's marks.",
                            "Find the denominator rule and exact pass minimum for {period}. No individual calculation.",
                            "Before I review {period}, read me the filed participation rule, including how excuses count.",
                        )
                    ),
                    POLICY,
                    Assistant(("{policy}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "excuses_only",
            (
                (
                    User(
                        (
                            "Which dates were approved excuses for {singer} in {period}? Don't treat the approvals as roll entries.",
                            "Pull just {singer}'s excused dates from {period}; no edits or participation calculation.",
                            "What dates did the coordinator excuse for {singer}, {period}? Leave the roll alone.",
                        )
                    ),
                    EXCUSES,
                    Assistant(("Approved excuse dates: {excuses}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "roll_only",
            (
                (
                    User(
                        (
                            "Show {singer}'s raw roll in {period}. Don't fill gaps or reinterpret the marks.",
                            "For {singer}, give the recorded present, absent and open dates in {period}; no rate yet.",
                            "Pull the dated attendance marks as filed for {singer} in {period}, including unresolved dates.",
                        )
                    ),
                    ROLL,
                    Assistant(("Raw roll: {roll}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_latest",
            (
                (
                    User(
                        (
                            "Compare {singer}'s filed mark with the independent observer slip for the latest held rehearsal in {period}. Don't resolve discrepancies.",
                            "Did the latest actual rehearsal in {period} give the same attendance for {singer} on the roll and the observer slip? Read only.",
                            "Spot-check {singer} on the newest held date in {period} against the separate observer record. Don't mark the roll.",
                        )
                    ),
                    DATES,
                    ROLL,
                    Call(
                        "observer",
                        period="{period}",
                        singer="{singer}",
                        date="{dates.last_held}",
                        save_as="slip",
                    ),
                    Assistant(
                        (
                            "{dates.last_held}: roll {latest_mark}; observer {slip}; {check}. No mark changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("calendar", _calendar),
        ("policy", _policy),
        ("excuses", _excuses),
        ("roll", _roll),
        ("observer", _observer),
    )
}
