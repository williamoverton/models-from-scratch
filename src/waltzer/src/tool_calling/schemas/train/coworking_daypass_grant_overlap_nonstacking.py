"""Partition fictional grant dates by their possible nonstacking winners."""

from datetime import date
from functools import partial
from itertools import groupby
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


RULE = "Inclusive dates; add-on overrides base wherever effective; no stacking."


def _wins(day, start, base, addon):
    lo, hi, base_qty = base
    _, _, end, addon_qty = addon
    if start <= day <= end:
        return f"A{addon_qty}"
    return f"B{base_qty}" if lo <= day <= hi else "none"


def _possible(day, base, addon):
    first, last, _, _ = addon
    return tuple(
        sorted({_wins(day, start, base, addon) for start in range(first, last + 1)})
    )


def _records():
    rng = Random(40627)
    refs = rng.sample(range(1000, 10000), 2 * 480)
    for i in range(0, len(refs), 2):
        packet, revision = f"G{refs[i]}", f"V{refs[i + 1]}"
        month = date(2026, rng.randint(1, 12), 1).strftime("%Y-%m")
        lo = rng.randint(2, 6)
        hi = lo + rng.randint(5, 9)
        first = hi - rng.randint(1, 5)
        last = first + rng.randint(0, 5)
        base = (lo, hi, rng.randint(1, 5))
        addon = (first, last, max(hi, last) + rng.randint(1, 4), rng.randint(1, 5))
        days = range(min(lo, first) - 1, addon[2] + 2)
        # The filed calendar is a separate transcription. It can use one
        # unconfirmed start, stack both grants, or mix two plausible starts.
        chosen = rng.choice((first, last, rng.randint(first, last)))
        mode = rng.choice(("single", "single", "stack", "mixed"))
        posted = []
        for day in days:
            if mode == "stack" and max(lo, chosen) <= day <= hi:
                label = f"stack{base[2] + addon[3]}"
            elif mode == "mixed" and last - first >= 2:
                label = _wins(day, first if day == first else last, base, addon)
            else:
                label = _wins(day, chosen, base, addon)
            posted.append(label)
        yield packet, (revision, month, base, addon, days, tuple(posted))


FILES = dict(_records())
BY_REVISION = {record[0]: packet for packet, record in FILES.items()}


def _days(first, last):
    return str(first) if first == last else f"{first}–{last}"


def _segments(days, labels):
    spans = []
    for label, rows in groupby(zip(days, labels, strict=True), key=lambda row: row[1]):
        start, *rest = (day for day, _ in rows)
        spans.append(f"{_days(start, rest[-1] if rest else start)}:{label}")
    return "; ".join(spans)


def _base(packet):
    _, month, (first, last, qty), _, _, _ = FILES[packet]
    return {"month": month, "base_days": _days(first, last), "passes_per_day": qty}


def _amendment(packet):
    revision, month, _, (first, last, end, qty), _, _ = FILES[packet]
    return {
        "revision": revision,
        "month": month,
        "start_day": _days(first, last),
        "end_day": end,
        "passes_per_day": qty,
    }


def _policy(packet):
    return {"rule": RULE, "legend": "B=base; A=add-on; number=passes/day."}


def _partition(revision):
    packet = BY_REVISION[revision]
    _, _, base, addon, days, _ = FILES[packet]
    spans = _segments(days, ("/".join(_possible(day, base, addon)) for day in days))
    return {
        "days": spans,
        "key": "B=base, A=add-on; number=passes/day; slash=possible alternatives",
    }


def _calendar(packet):
    _, month, _, _, days, posted = FILES[packet]
    return {"month": month, "days": _segments(days, posted)}


def _comparison(packet):
    _, _, base, addon, days, posted = FILES[packet]
    ambiguous = False
    for day, actual in zip(days, posted, strict=True):
        options = _possible(day, base, addon)
        if actual not in options:
            return "conflict", {
                "day": str(day),
                "posted_grant": actual,
                "allowed_grants": "/".join(options),
            }
        ambiguous |= len(options) > 1
    first, last, end, quantity = addon
    matching_start = next(
        (
            start
            for start in range(first, last + 1)
            if all(
                _wins(day, start, base, addon) == actual
                for day, actual in zip(days, posted, strict=True)
            )
        ),
        None,
    )
    if matching_start is None:
        addon_label = f"A{quantity}"
        first_addon = next(
            day
            for day, actual in zip(days, posted, strict=True)
            if actual == addon_label
        )
        gap = next(
            day
            for day, actual in zip(days, posted, strict=True)
            if first_addon < day <= end and actual != addon_label
        )
        return "inconsistent_start", {"first_addon": str(first_addon), "gap": str(gap)}
    if not ambiguous:
        return "confirmed", {}
    return "possible", {"matching_start": str(matching_start)}


def _cases(rng, count, *, verdict=None):
    pool = [
        (packet, witness)
        for packet in FILES
        for outcome, witness in (_comparison(packet),)
        if verdict is None or outcome == verdict
    ]
    for packet, witness in rng.choices(pool, k=count):
        yield {"packet": packet, **witness}


AMEND = Call("amendment", packet="{packet}", save_as="amend")
PARTITION = Call("partition", revision="{amend.revision}", save_as="segments")
CALENDAR = Call("calendar", packet="{packet}", save_as="published")
AUDIT = User(
    (
        "Compare {packet}'s posted calendar with the nonstacking grants. Is it proved, possible, or contradicted?",
        "Check whether {packet}'s calendar follows the grant periods, allowing for an unclear add-on start.",
        "Audit the calendar on {packet} against the nonstacking calculation. Don't change it.",
    )
)


def _audit(verdict, reply):
    return Task(
        f"audit_{verdict}",
        ((AUDIT, AMEND, PARTITION, CALENDAR, Assistant((reply,))),),
        partial(_cases, verdict=verdict),
    )


PACKET = Parameter(("packet", "grant_ref"))
SCHEMA = Schema(
    id="coworking_daypass_grant_overlap_nonstacking",
    offer_all_tools=True,
    tools=(
        Tool(
            "base",
            ("read_base_grant", "get_standard_period"),
            (
                "Read base grant dates and daily passes.",
                "Get the original grant, not its amendment.",
            ),
            (PACKET,),
        ),
        Tool(
            "amendment",
            ("read_grant_amendment", "get_addon_effective_dates"),
            (
                "Read add-on effective dates and revision ref.",
                "Get the add-on's earliest and latest start, end and rate.",
            ),
            (PACKET,),
        ),
        Tool(
            "policy",
            ("read_overlap_policy", "get_nonstacking_terms"),
            (
                "Read the grant precedence and date convention.",
                "Get the overlap rule, without calculating a schedule.",
            ),
            (PACKET,),
        ),
        Tool(
            "partition",
            ("partition_grant_days", "calculate_entitlement_windows"),
            (
                "Compute certain and possible grant days by revision.",
                "Split the inclusive calendar by possible nonstacking winners.",
            ),
            (Parameter(("revision", "amendment_ref")),),
        ),
        Tool(
            "calendar",
            ("read_posted_calendar", "get_filed_schedule"),
            (
                "Read the filed daily grant windows.",
                "Get the independent calendar transcription.",
            ),
            (PACKET,),
        ),
    ),
    tasks=(
        Task(
            "base_only",
            (
                (
                    User(
                        (
                            "What dates and daily rate did the base grant on {packet} specify?",
                            "For {packet}, pull just the original grant terms.",
                            "Read the standard grant for {packet}, not the add-on.",
                        )
                    ),
                    Call("base", packet="{packet}"),
                    Assistant(
                        (
                            "{result.month} days {result.base_days}: {result.passes_per_day} passes/day.",
                        )
                    ),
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
                            "On {packet}, do overlapping grants stack and are endpoints inclusive?",
                            "What's the precedence rule for {packet}? No calendar needed.",
                            "Read the overlap terms for {packet} without calculating the days.",
                        )
                    ),
                    Call("policy", packet="{packet}"),
                    Assistant(("{result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_calendar",
            (
                (
                    User(
                        (
                            "I may revise {packet}, but no change yet. What did the calendar publish?",
                            "Before choosing any fix for {packet}, tell me what's filed.",
                            "Show the published windows on {packet}; don't pick an effective date for me.",
                        )
                    ),
                    CALENDAR,
                    Assistant(
                        (
                            "Filed for {published.month}: {published.days}. Nothing revised.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "partition",
            (
                (
                    User(
                        (
                            "Split {packet} into certain and possible grant windows without stacking them.",
                            "For {packet}, where does base or add-on apply and which days are uncertain?",
                            "Calculate the inclusive nonstacking schedule for {packet}; don't invent a start day.",
                        )
                    ),
                    AMEND,
                    PARTITION,
                    Assistant(
                        ("{amend.month} days: {segments.days}. {segments.key}.",)
                    ),
                ),
            ),
            _cases,
        ),
        _audit(
            "confirmed",
            "The filed calendar agrees on every day with the only supported schedule.",
        ),
        _audit(
            "possible",
            "An add-on start on day {matching_start} supports the entire filing, but the actual effective day is still unresolved.",
        ),
        _audit(
            "conflict",
            "Day {day} shows {posted_grant}, but the grant dates support only {allowed_grants}. Nothing changed.",
        ),
        _audit(
            "inconsistent_start",
            "No single effective start supports the filing. It shows the add-on on day {first_addon}, then omits it on day {gap} before it has ended.",
        ),
    ),
)
SIMULATIONS = {
    "base": (direct_case, _base),
    "amendment": (direct_case, _amendment),
    "policy": (direct_case, _policy),
    "partition": (direct_case, _partition),
    "calendar": (direct_case, _calendar),
}
