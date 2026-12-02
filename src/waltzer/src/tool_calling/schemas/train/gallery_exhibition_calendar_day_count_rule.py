"""Count exhibition open days without double-counting openings or closures."""

from datetime import date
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

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _eligible(start, end, weekdays, public, closed):
    return {
        day
        for day in range(start, end + 1)
        if date(2027, 4, day).weekday() in weekdays or day in public
    } - closed


def _fixtures():
    rng = Random(415063)
    ids = iter(rng.sample(range(1000, 10000), 3 * 512))
    exhibits, rules, ledgers = {}, {}, {}
    for _ in range(512):
        show, rule, ledger = (f"{next(ids)}" for _ in range(3))
        start = rng.randint(1, 12)
        earliest, latest = start, start + rng.choice((0, 0, 1, 3))
        finish = start + rng.randint(7, 13)
        first_end, last_end = finish, finish + rng.choice((0, 0, 2))
        weekdays = set(rng.sample(range(7), rng.randint(2, 5)))
        public = set(rng.sample(range(start, finish + 1), 3))
        closed = {min(public), rng.randint(start, finish), finish + 3}
        exhibits[show] = {"rule": rule, "ledger": ledger}
        rules[rule] = earliest, latest, first_end, last_end, weekdays, public, closed
        # The ticket desk records open dates independently of the published rule.
        days = _eligible(latest, first_end, weekdays, public, closed)
        if days and rng.choice((True, False, False)):
            days.remove(rng.choice(sorted(days)))
            if rng.choice((True, False)):
                days.add(
                    rng.choice(
                        sorted(set(range(latest, first_end + 1)) - days - closed)
                        or [first_end + 1]
                    )
                )
        ledgers[ledger] = rule, days
    return exhibits, rules, ledgers


EXHIBITS, RULES, LEDGERS = _fixtures()


def _cases(rng, count):
    for show in rng.sample(tuple(EXHIBITS), count):
        yield {"show": show, **EXHIBITS[show]}


def _show(show):
    return EXHIBITS[show]


def _days(days):
    return ",".join(map(str, sorted(days))) or "none"


def _boundary(low, high):
    return str(low) if low == high else f"{low}–{high} (unconfirmed)"


def _rule(rule):
    start, last_start, end, last_end, weekdays, public, closed = RULES[rule]
    return {
        "span": f"Apr 2027, start {_boundary(start, last_start)}, inclusive end {_boundary(end, last_end)}",
        "weekdays": ",".join(WEEKDAYS[n] for n in sorted(weekdays)),
        "public": _days(public),
        "closures": _days(closed),
    }


def _desk(ledger):
    _, days = LEDGERS[ledger]
    return {"open": _days(days), "total": len(days)}


def _range(rule):
    start, last_start, end, last_end, weekdays, public, closed = RULES[rule]
    certain = _eligible(last_start, end, weekdays, public, closed)
    possible = _eligible(start, last_end, weekdays, public, closed)
    return certain, possible


def _count(rule):
    certain, possible = _range(rule)
    finding = (
        f"Exactly {len(certain)} open days."
        if certain == possible
        else f"{len(certain)}–{len(possible)} open days; exact count depends on the unconfirmed boundary."
    )
    return {"finding": finding}


def _compare(rule, ledger):
    recorded_rule, actual = LEDGERS[ledger]
    if recorded_rule != rule:
        return {"finding": "That desk ledger is not for this calendar."}
    certain, possible = _range(rule)
    if certain == possible:
        predicted, observed = len(certain), len(actual)
        if certain == actual:
            note = "Same count and same dates."
        else:
            relation = (
                "Same count, different dates"
                if predicted == observed
                else "Different counts"
            )
            note = f"{relation}: desk-only {_days(actual - certain)}; rule-only {_days(certain - actual)}."
        return {"finding": f"Rule {predicted}, desk {observed}. {note}"}
    missing, extra = certain - actual, actual - possible
    scope = (
        f"Rule {len(certain)}–{len(possible)}, desk {len(actual)}. No exact rule count."
    )
    if missing or extra:
        scope += f" Missing guaranteed dates: {_days(missing)}. Outside possible dates: {_days(extra)}."
    else:
        # An intermediate date set can still be impossible for any contiguous span.
        start, last_start, end, last_end, weekdays, public, closed = RULES[rule]
        fits = any(
            _eligible(lo, hi, weekdays, public, closed) == actual
            for lo in range(start, last_start + 1)
            for hi in range(end, last_end + 1)
        )
        scope += (
            " Desk dates fit a possible span."
            if fits
            else " No possible span fits the desk dates."
        )
    return {"finding": scope}


def _task(name, prompts, *calls, reply):
    return Task(name, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "gallery_exhibition_calendar_day_count_rule",
    (
        Tool(
            "show",
            ("find_calendar_refs", "read_show_calendar"),
            (
                "Find a show's opening rule and desk ledger IDs.",
                "Look up calendar sources for an exhibition.",
            ),
            (Parameter(("show", "exhibition")),),
        ),
        Tool(
            "rule",
            ("read_opening_rule", "calendar_inputs"),
            (
                "Read span, weekday schedule, public dates and closures.",
                "Inspect the calendar rule, not its totals.",
            ),
            (Parameter(("rule", "calendar_id")),),
        ),
        Tool(
            "count",
            ("count_open_days", "apply_calendar_rule"),
            (
                "Count weekday or public dates, minus applicable closures.",
                "Compute exact or bounded open days from a rule.",
            ),
            (Parameter(("rule", "calendar_id")),),
        ),
        Tool(
            "desk",
            ("read_open_day_ledger", "desk_open_dates"),
            (
                "Read open dates recorded at the desk.",
                "List the desk's observed openings and count.",
            ),
            (Parameter(("ledger", "desk_id")),),
        ),
        Tool(
            "compare",
            ("compare_calendar_ledger", "verify_open_days"),
            (
                "Compare computed openings with independently observed dates.",
                "Check calendar totals and dates against the desk ledger.",
            ),
            (Parameter(("rule", "calendar_id")), Parameter(("ledger", "desk_id"))),
        ),
    ),
    (
        _task(
            "show_count",
            (
                "How many days is exhibition {show} scheduled to open? Bound the total if the dates aren't settled.",
                "Find the open-day total for {show}. Count weekday and public openings once and account for closures.",
                "For {show}, count openings from its calendar rule, not desk turnout or a listing change.",
            ),
            Call("show", show="{show}", save_as="sources"),
            Call("count", rule="{sources.rule}"),
            reply="{result.finding}",
        ),
        _task(
            "rule_count",
            (
                "Apply rule {rule}: count the union of weekday and public openings, then exclude closures within it.",
                "How many open dates does calendar {rule} permit? Give a range if you can't get an exact count.",
                "Count distinct scheduled openings under {rule}; a closure on a doubly eligible day cancels only one opening.",
            ),
            Call("count", rule="{rule}"),
            reply="{result.finding}",
        ),
        _task(
            "rule_inputs",
            (
                "What span, weekdays, exceptions and closures are written in rule {rule}? Don't update the listing.",
                "Before anyone publishes, read back calendar rule {rule} including any provisional boundaries.",
                "Inspect {rule}'s inputs without recalculating anything; the listing hasn't been approved.",
            ),
            Call("rule", rule="{rule}"),
            reply="{result.span}. Weekdays: {result.weekdays}. Public dates: {result.public}. Closures: {result.closures}.",
        ),
        _task(
            "desk_only",
            (
                "Give the dates the desk actually logged as open in {ledger}.",
                "How many openings did the desk record in ledger {ledger}, and on which dates?",
                "Read the desk ledger {ledger}, not the expected schedule.",
            ),
            Call("desk", ledger="{ledger}"),
            reply="Desk logged {result.total} openings in April 2027: {result.open}.",
        ),
        _task(
            "compare",
            (
                "Compare calendar rule {rule} with desk ledger {ledger}. Do counts and dates agree exactly?",
                "Audit {rule} against {ledger}; don't treat equal totals as proof of equal dates.",
                "Reconcile {rule} and the desk's {ledger}. Flag any mismatch or unknown exact total.",
            ),
            Call("compare", rule="{rule}", ledger="{ledger}"),
            reply="{result.finding}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "show": (direct_case, _show),
    "rule": (direct_case, _rule),
    "count": (direct_case, _count),
    "desk": (direct_case, _desk),
    "compare": (direct_case, _compare),
}
