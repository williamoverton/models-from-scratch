"""Audit gallery access windows and simultaneous headcount from offline records."""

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

TEAMS = ("Rig", "Photo", "Paint", "Light", "Label", "Glass", "AV", "Crates")


def _profile(windows, cutoff):
    events = {cutoff: [0, 0]}
    for start, finish, latest, size in windows.values():
        begin = events.setdefault(start, [0, 0])
        begin[0] += size
        begin[1] += size
        events.setdefault(finish, [0, 0])[0] -= size
        events.setdefault(latest, [0, 0])[1] -= size
    times = sorted(events)
    low = high = 0
    spans = []
    for start, end in zip(times, times[1:]):
        change_low, change_high = events[start]
        low += change_low
        high += change_high
        if spans and spans[-1][2:] == (low, high):
            spans[-1] = spans[-1][0], end, low, high
        else:
            spans.append((start, end, low, high))
    return spans


def _fixtures():
    rng = Random(584013)
    ids = iter(rng.sample(range(1000, 10000), 3 * 512))
    shows, plans, logs = {}, {}, {}
    for _ in range(512):
        show, plan, log = (f"{next(ids)}" for _ in range(3))
        a, b, c = rng.sample(TEAMS, 3)
        t = rng.randint(32, 44)
        cutoff = t + 8
        start_b = t + rng.choice((1, 3, 4))
        windows = {
            a: (t, t + 3, t + 3, rng.randint(2, 5)),
            b: (
                start_b,
                t + 5,
                cutoff if rng.randrange(3) == 0 else t + 5,
                rng.randint(2, 6),
            ),
            c: (t + 5, t + 7, t + 7, rng.randint(1, 5)),
        }
        cap = rng.choice((4, 6, 8, 10, None))
        shows[show] = {"plan": plan}
        plans[plan] = cutoff, cap, windows
        ticks = sorted(rng.sample(range(t, cutoff), 2))
        observed = {}
        for tick in ticks:
            # Desk counts have their own observation error / unlisted visitors.
            count = sum(
                size
                for start, end, latest, size in windows.values()
                if start <= tick < rng.randint(end, latest)
            )
            observed[tick] = max(0, count + rng.choice((-2, 0, 0, 0, 1, 3)))
        logs[log] = plan, observed
    return shows, plans, logs


SHOWS, PLANS, LOGS = _fixtures()


def _cases(rng, count):
    logs = {plan: log for log, (plan, _) in LOGS.items()}
    for show in rng.sample(tuple(SHOWS), count):
        plan = SHOWS[show]["plan"]
        yield {"show": show, "plan": plan, "log": logs[plan]}


def _time(tick):
    return f"{tick // 4:02d}:{tick % 4 * 15:02d}"


def _interval(start, end):
    return f"{_time(start)}–{_time(end)}"


def _band(low, high):
    return str(low) if low == high else f"{low}–{high}"


def _show(show):
    return SHOWS[show]


def _plan(plan):
    cutoff, cap, windows = PLANS[plan]
    entries = []
    for team, (start, end, latest, size) in windows.items():
        interval = _interval(start, end)
        if end != latest:
            interval += " confirmed; end unlogged"
        entries.append(f"{team} {size}: {interval}")
    return {
        "entries": "; ".join(entries),
        "cutoff": _time(cutoff),
        "limit": cap if cap is not None else "none recorded",
    }


def _log(log):
    _, observed = LOGS[log]
    return {
        "counts": ", ".join(
            f"{_time(tick)}: {count}" for tick, count in observed.items()
        )
    }


def _periods(spans, predicate):
    periods = []
    for start, end, low, high in spans:
        if predicate(low, high):
            if periods and periods[-1][1] == start:
                periods[-1] = periods[-1][0], end
            else:
                periods.append((start, end))
    return ", ".join(_interval(start, end) for start, end in periods) or "none"


def _audit(plan):
    cutoff, cap, windows = PLANS[plan]
    spans = _profile(windows, cutoff)
    loads = "; ".join(
        f"{_interval(start, end)}: {_band(low, high)}"
        for start, end, low, high in spans
    )
    if cap is None:
        finding = "No simultaneous limit recorded; cannot assess breaches."
    else:
        definite = _periods(spans, lambda low, high: low > cap)
        possible = _periods(spans, lambda low, high: low <= cap < high)
        finding = (
            f"Limit {cap}; definite excess: {definite}; possible only: {possible}."
        )
    return {"loads": loads, "finding": finding, "cutoff": _time(cutoff)}


def _verify(plan, log):
    recorded_plan, counts = LOGS[log]
    if recorded_plan != plan:
        return {"finding": "That count log is not for this access plan."}
    cutoff, _, windows = PLANS[plan]
    spans = _profile(windows, cutoff)
    notes = []
    for tick, actual in counts.items():
        low, high = next(
            ((lo, hi) for start, end, lo, hi in spans if start <= tick < end), (0, 0)
        )
        if not low <= actual <= high:
            status = "mismatch"
        else:
            status = "matches" if low == high else "within range, not an exact match"
        notes.append(f"{_time(tick)} desk {actual}, plan {_band(low, high)} ({status})")
    return {"finding": "; ".join(notes)}


def _task(name, prompts, *calls, reply):
    return Task(name, ((User(prompts), *calls, Assistant((reply,))),), _cases)


AUDIT = "Plan-derived headcount estimates through {result.cutoff} (ranges reflect unknown ends): {result.loads}. {result.finding}"

SCHEMA = Schema(
    "gallery_exhibition_access_window_capacity",
    (
        Tool(
            "show",
            ("find_access_plan", "show_access_ref"),
            (
                "Find the access plan filed for an exhibition.",
                "Look up a show's access plan reference.",
            ),
            (Parameter(("show", "exhibition")),),
        ),
        Tool(
            "plan",
            ("read_access_windows", "planned_access_roster"),
            (
                "Read teams, sizes, windows and concurrent limit.",
                "Inspect raw windows, including unlogged ends.",
            ),
            (Parameter(("plan", "plan_id")),),
        ),
        Tool(
            "log",
            ("read_door_counts", "desk_headcounts"),
            (
                "Read independent headcount snapshots from the door log.",
                "List headcounts observed by staff.",
            ),
            (Parameter(("log", "count_log")),),
        ),
        Tool(
            "audit",
            ("audit_access_capacity", "aggregate_access_load"),
            (
                "Compute concurrent loads and excess periods from a plan.",
                "Calculate occupancy and assess any recorded limit.",
            ),
            (Parameter(("plan", "plan_id")),),
        ),
        Tool(
            "verify",
            ("compare_door_to_plan", "check_access_counts"),
            (
                "Compare logged headcounts with plan bounds at matching times.",
                "Check actual counts against expected access load.",
            ),
            (Parameter(("plan", "plan_id")), Parameter(("log", "count_log"))),
        ),
    ),
    (
        _task(
            "exhibition_audit",
            (
                "Audit concurrent access for exhibition {show}. Give the time ranges and any definite or possible excess; don't revise the schedule.",
                "For {show}, find the access plan and check total headcount over time. Distinguish an absent limit from cleared capacity.",
                "Can you audit the aggregate load for {show}, including unresolved end times and periods over any recorded cap?",
            ),
            Call("show", show="{show}", save_as="reference"),
            Call("audit", plan="{reference.plan}"),
            reply=AUDIT,
        ),
        _task(
            "plan_audit",
            (
                "Calculate occupancy periods directly from plan {plan}. Treat an end and start at the same time as nonoverlapping.",
                "Audit plan {plan} for simultaneous headcount and cap breaches. Show ranges for missing ends.",
                "Use access plan {plan} to find when loads change and whether any recorded limit is exceeded.",
            ),
            Call("audit", plan="{plan}"),
            reply=AUDIT,
        ),
        _task(
            "roster_only",
            (
                "Read the individual access entries and any limit for plan {plan}; nobody has approved edits.",
                "What windows and party sizes does {plan} list? I only want the roster, not a capacity check.",
                "Pull the source access windows for {plan} and say which end times aren't logged. Don't reschedule anyone.",
            ),
            Call("plan", plan="{plan}"),
            reply="{result.entries}. Audit cutoff {result.cutoff}; simultaneous limit: {result.limit}.",
        ),
        _task(
            "door_only",
            (
                "What did door staff count in log {log}? No estimates from the plan.",
                "Read the timestamped headcounts in {log}, not the planned load.",
                "List the staff's actual snapshot counts from {log}.",
            ),
            Call("log", log="{log}"),
            reply="Recorded headcounts: {result.counts}.",
        ),
        _task(
            "reconcile",
            (
                "Check if plan {plan} agrees with actual headcounts from log {log}. Distinguish a match from being within a range.",
                "Compare {plan} with door log {log} at each observation time; flag observed counts outside plan bounds.",
                "Do the door counts in {log} corroborate access plan {plan}? Report each check separately.",
            ),
            Call("verify", plan="{plan}", log="{log}"),
            reply="{result.finding}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "show": (direct_case, _show),
    "plan": (direct_case, _plan),
    "log": (direct_case, _log),
    "audit": (direct_case, _audit),
    "verify": (direct_case, _verify),
}
