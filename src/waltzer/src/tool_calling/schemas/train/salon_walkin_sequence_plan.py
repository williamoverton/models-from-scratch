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


NAMES = ("Inez", "Jo", "Luz", "Noor", "Pia", "Remy", "Sol", "Tess")
SERVICES = ("trim", "wash", "fringe", "blowdry")


def _shift_records():
    refs, data = Random(4711), Random(91)
    for number in refs.sample(range(10000, 100000), 320):
        names = data.sample(NAMES, data.choice((3, 4)))
        services = data.sample(SERVICES, len(names))
        minutes = {
            service: data.choice((8, 12, 16, 24, 32, "?")) for service in services
        }
        yield f"S{number}", (dict(zip(names, services)), minutes)


SHIFTS = dict(_shift_records())


def _compact(entries):
    return ", ".join(f"{key}:{value}" for key, value in entries.items())


def _parse(entries):
    return dict(entry.split(":") for entry in entries.split(", "))


def _queue(shift):
    queue, _ = SHIFTS[shift]
    return {"arrivals": _compact(queue), "count": len(queue)}


def _estimates(shift):
    return {"minutes": _compact(SHIFTS[shift][1])}


def _plan(arrivals, estimates, window, *, maximize):
    minutes = _parse(estimates)
    jobs = [
        (name, minutes.get(service, "?")) for name, service in _parse(arrivals).items()
    ]
    if maximize:
        jobs.sort(key=lambda job: float("inf") if job[1] == "?" else int(job[1]))
    order = []
    left = int(window)
    for name, duration in jobs:
        if duration == "?" or int(duration) > left:
            break
        order.append(name)
        left -= int(duration)
    unknown = [name for name, duration in jobs if duration == "?"]
    deferred = [
        name for name, duration in jobs if duration != "?" and name not in order
    ]
    return {
        "sequence": ", ".join(order) or "none",
        "finishes": len(order),
        "minutes_left": left,
        "unknown": ", ".join(unknown) or "none",
        "deferred": ", ".join(deferred) or "none",
    }


def _fair(arrivals, estimates, window):
    return _plan(arrivals, estimates, window, maximize=False)


def _throughput(arrivals, estimates, window):
    return _plan(arrivals, estimates, window, maximize=True)


def _compare(ledger_count, observed_count):
    gap = int(ledger_count) - int(observed_count)
    if gap == 0:
        return {"finding": "The two counts agree"}
    direction = "more" if gap > 0 else "fewer"
    return {
        "finding": f"The queue lists {abs(gap)} {direction} than the floor count; check the discrepancy"
    }


def _cases(rng, count):
    for shift in rng.sample(tuple(SHIFTS), count):
        queue, minutes = SHIFTS[shift]
        yield {
            "shift": shift,
            "arrivals": _compact(queue),
            "estimates": _compact(minutes),
            "window": str(rng.choice((20, 28, 36, 44))),
            "observed": str(len(queue) + rng.choice((-1, 0, 0, 1))),
        }


SHIFT = Parameter(("shift", "walkin_board"))
PLAN_ARGS = (
    Parameter(("arrivals", "ordered_requests")),
    Parameter(("estimates", "service_minutes")),
    Parameter(("window", "minutes_open")),
)
ARRIVALS = User(
    (
        "Who's on the walk-in list for {shift}, in arrival order? Just read it.",
        "Show me the arrival board for {shift}, including the requested services. No plan yet.",
        "Pull the waiting list for {shift}. I only need who arrived when relative to the others and what they want.",
    )
)
ESTIMATES = User(
    (
        "Read the service durations for {shift}. Keep unavailable estimates visible.",
        "What's the timing board for {shift} showing in minutes? Flag blanks.",
        "Before choosing anyone, give me the posted minutes per service on {shift}, including unknowns.",
    )
)
FAIR = User(
    (
        "Queue in order: {arrivals}. Service minutes: {estimates} (? unknown). One chair for {window} min. Plan strictly in order; stop if the next service won't fit or has no estimate. No bookings.",
        "{arrivals} are waiting in arrival order. We have {window} min and estimates {estimates}; ? means blank. Suggest the feasible prefix without skipping anyone or making bookings.",
        "Use first come, first served on {arrivals} with {window} min on one chair. Times: {estimates} (? unknown). No passing an unknown or a job too long; plan only.",
    )
)
THROUGHPUT = User(
    (
        "Queue in order: {arrivals}. Service minutes: {estimates} (? unknown). Plan the most finishes on one chair in {window} min; defer unknowns, ties by arrival. Don't book.",
        "From {arrivals} in arrival order and estimates {estimates}, maximize completed services in {window} min on one chair. Exclude ?, keep arrival order for equal durations. Suggest only.",
        "With {window} min left, how many walk-ins can one chair get through? Order: {arrivals}; minutes: {estimates}. Set aside blanks (?) and use arrival for ties. No bookings.",
    )
)
LIVE = User(
    (
        "On {shift}, read the line and times. Plan for the most completions in {window} min on one chair, unknowns aside and ties by arrival. No bookings.",
        "Use the boards for {shift} to fit the most finished services into {window} min. One chair; skip unknown times and break equal-duration ties by arrival. Plan only.",
        "For {shift}, fetch arrivals and durations and suggest a one-chair order maximizing finishes in {window} min. Defer blanks, ties to earlier arrivals. Don't book anyone.",
    )
)
RECONCILE = User(
    (
        "I counted {observed} people waiting on the floor at {shift}. Compare with the queue count; don't drop anyone if it differs.",
        "The desk's physical headcount for {shift} is {observed}. Check it against the walk-in list, no changes.",
        "Check whether the waiting list for {shift} matches my floor count of {observed}. Report any gap, not guesses about who left.",
    )
)
PLAN_REPLY = Assistant(
    (
        "Suggested order: {result.sequence}. Finishes: {result.finishes}; minutes left: {result.minutes_left}. Unknown times: {result.unknown}. Other deferrals: {result.deferred}. No bookings made.",
    )
)


SCHEMA = Schema(
    id="salon_walkin_sequence_plan",
    offer_all_tools=True,
    tools=(
        Tool(
            "queue",
            ("read_walkin_queue", "arrival_board"),
            (
                "Read arrivals in order and their requested services.",
                "Fetch the waiting list and its count.",
            ),
            (SHIFT,),
        ),
        Tool(
            "estimates",
            ("read_service_times", "duration_board"),
            (
                "Fetch posted minutes by service; ? is unknown.",
                "Read service estimates, including blanks.",
            ),
            (SHIFT,),
        ),
        Tool(
            "fair",
            ("plan_fifo_services", "fair_chair_order"),
            (
                "Plan the feasible arrival prefix; stop at a blocked job.",
                "Keep first-come order without booking.",
            ),
            PLAN_ARGS,
        ),
        Tool(
            "throughput",
            ("plan_most_finishes", "maximize_chair_completions"),
            (
                "Fit the most known jobs in one chair window, ties by arrival.",
                "Suggest shortest known services first; no bookings.",
            ),
            PLAN_ARGS,
        ),
        Tool(
            "compare",
            ("reconcile_waiting_counts", "check_floor_tally"),
            (
                "Compare list count with an independent floor count.",
                "Report gaps between records and headcount; no edits.",
            ),
            (
                Parameter(("ledger_count", "queue_total")),
                Parameter(("observed_count", "floor_total")),
            ),
        ),
    ),
    tasks=(
        Task(
            "arrivals",
            (
                (
                    ARRIVALS,
                    Call("queue", shift="{shift}"),
                    Assistant(("Waiting in order: {result.arrivals}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "estimates",
            (
                (
                    ESTIMATES,
                    Call("estimates", shift="{shift}"),
                    Assistant(
                        ("Posted minutes: {result.minutes}; ? means no estimate.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "strict_fairness",
            (
                (
                    FAIR,
                    Call(
                        "fair",
                        arrivals="{arrivals}",
                        estimates="{estimates}",
                        window="{window}",
                    ),
                    PLAN_REPLY,
                ),
            ),
            _cases,
        ),
        Task(
            "throughput_from_notes",
            (
                (
                    THROUGHPUT,
                    Call(
                        "throughput",
                        arrivals="{arrivals}",
                        estimates="{estimates}",
                        window="{window}",
                    ),
                    PLAN_REPLY,
                ),
            ),
            _cases,
        ),
        Task(
            "throughput_from_boards",
            (
                (
                    LIVE,
                    Call("queue", save_as="line", shift="{shift}"),
                    Call("estimates", save_as="timing", shift="{shift}"),
                    Call(
                        "throughput",
                        arrivals="{line.arrivals}",
                        estimates="{timing.minutes}",
                        window="{window}",
                    ),
                    PLAN_REPLY,
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_waiting",
            (
                (
                    RECONCILE,
                    Call("queue", save_as="line", shift="{shift}"),
                    Call(
                        "compare",
                        ledger_count="{line.count}",
                        observed_count="{observed}",
                    ),
                    Assistant(("{result.finding}. I left the list unchanged.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "queue": (direct_case, _queue),
    "estimates": (direct_case, _estimates),
    "fair": (direct_case, _fair),
    "throughput": (direct_case, _throughput),
    "compare": (direct_case, _compare),
}
