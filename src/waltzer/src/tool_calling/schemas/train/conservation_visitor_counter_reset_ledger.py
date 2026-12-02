"""Reconcile a fictional trail counter without treating a falling display as visitors."""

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


def _intervals():
    rng = Random(40031)
    for number in rng.sample(range(1000, 10000), 960):
        start = rng.randrange(120, 600)
        last = start + rng.randrange(0, 55)
        after = rng.choice((0, 1, 2))
        end = after + rng.randrange(0, 80)
        kind = rng.choice(
            ("steady", "reset", "reset", "patrol_gap", "different", "drop")
        )
        log = {
            "ref": f"E{rng.randrange(10000, 99999)}",
            "event": "reset",
            "before": last,
            "after": after,
        }
        patrol = {
            "ref": f"N{rng.randrange(10000, 99999)}",
            "event": "reset",
            "before": last,
            "after": after,
        }
        if kind in ("steady", "drop"):
            log = {"ref": log["ref"], "event": "none"}
            patrol = {"ref": patrol["ref"], "event": "none"}
            if kind == "steady":
                end = start + rng.randrange(0, 130)
        elif kind == "patrol_gap":
            patrol = {"ref": patrol["ref"], "event": "coverage gap"}
        elif kind == "different":
            key = rng.choice(("before", "after"))
            patrol[key] += rng.randrange(1, 6)
        reading = {"start": start, "end": end}
        status = rng.choice(("pending count", "awaiting handover", "under review"))
        yield f"V{number}", (reading, log, patrol, status)


INTERVALS = dict(_intervals())


def _reading(interval):
    return INTERVALS[interval][0]


def _events(interval):
    return INTERVALS[interval][1]


def _patrol(interval):
    return INTERVALS[interval][2]


def _ledger(interval):
    return {"status": INTERVALS[interval][3]}


def _calculate(interval):
    reading, log, patrol, _ = INTERVALS[interval]
    if patrol["event"] == "coverage gap":
        return "patrol_gap", None
    if any(log.get(key) != patrol.get(key) for key in ("event", "before", "after")):
        return "different", None
    start, end = reading["start"], reading["end"]
    if log["event"] == "reset" and log["before"] >= start and end >= log["after"]:
        return "reset", log["before"] - start + end - log["after"]
    if log["event"] == "none" and end >= start:
        return "steady", end - start
    return "drop", None


def _post(interval, visits, event_ref, patrol_ref):
    _, total = _calculate(interval)
    if total is None or (visits, event_ref, patrol_ref) != (
        str(total),
        _events(interval)["ref"],
        _patrol(interval)["ref"],
    ):
        return {"status": "not posted"}
    return {"status": "posted", "visits": total}


def _cases(rng, count, *, outcomes=None):
    pool = tuple(
        interval
        for interval in INTERVALS
        if outcomes is None or _calculate(interval)[0] in outcomes
    )
    for interval in rng.choices(pool, k=count):
        _, total = _calculate(interval)
        yield {"interval": interval, "total": total}


INTERVAL = Parameter(("interval", "shift_ref"))
READING = Call("reading", interval="{interval}", save_as="reading")
EVENTS = Call("events", interval="{interval}", save_as="events")
PATROL = Call("patrol", interval="{interval}", save_as="patrol")
POST = User(
    (
        "Post the visits for {interval} only if the device reset log and patrol notes agree. With a reset, add the gains before and after it; leave a gap or unexplained drop pending.",
        "Can you record the count for {interval}? Check endpoint reads, device events and patrol notes. Use end minus start without a reset, or add both gains around one confirmed reset. Don't post a guess.",
        "For {interval}, authorize a ledger total only with complete, consistent device and patrol evidence. Add the separate increments if they confirm a reset. If either record leaves a gap, keep the total pending.",
    )
)


def _post_task(outcome):
    if outcome in ("reset", "steady"):
        detail = (
            "From {reading.start} to {events.before} before reset, plus {events.after} to {reading.end} after"
            if outcome == "reset"
            else "{reading.end} minus {reading.start}, with no reset"
        )
        tail = (
            Call(
                "post",
                interval="{interval}",
                visits="{total}",
                event_ref="{events.ref}",
                patrol_ref="{patrol.ref}",
            ),
            Assistant((f"{detail}: {{result.visits}} visits {{result.status}}.",)),
        )
    else:
        reply = {
            "patrol_gap": "The device shows a reset, but the patrol notes leave a gap. No total posted.",
            "different": "Device reset reads were {events.before}/{events.after}; patrol recorded {patrol.before}/{patrol.after}. No total posted.",
            "drop": "The display fell from {reading.start} to {reading.end} without a documented reset. That doesn't establish a count; no total posted.",
        }[outcome]
        tail = (Assistant((reply,)),)
    return Task(
        f"post_{outcome}",
        ((POST, READING, EVENTS, PATROL, *tail),),
        partial(_cases, outcomes=(outcome,)),
    )


EVENT_ONLY = User(
    (
        "Did the device itself log a reset for {interval}? If so, what were the two readings?",
        "Check the counter event log for {interval}, not the human patrol notes or daily total.",
        "For {interval}, what does the device report about resets? Don't post a count.",
    )
)

SCHEMA = Schema(
    id="conservation_visitor_counter_reset_ledger",
    offer_all_tools=True,
    tools=(
        Tool(
            "reading",
            ("read_counter_endpoints", "get_display_reads"),
            (
                "Read raw opening and closing values.",
                "Get display values, not the visit total.",
            ),
            (INTERVAL,),
        ),
        Tool(
            "events",
            ("read_counter_reset_events", "get_device_reset_log"),
            (
                "Read device reset events and adjacent readings.",
                "Get counter-recorded reset evidence.",
            ),
            (INTERVAL,),
        ),
        Tool(
            "patrol",
            ("read_counter_patrol", "get_patrol_coverage_note"),
            (
                "Read independent patrol reset and coverage notes.",
                "Get human observations, including any patrol gap.",
            ),
            (INTERVAL,),
        ),
        Tool(
            "ledger",
            ("read_visitor_ledger_status", "get_tally_stage"),
            (
                "Read the tally's current processing status.",
                "Check the visit ledger without posting.",
            ),
            (INTERVAL,),
        ),
        Tool(
            "post",
            ("post_visit_increment", "record_counter_total"),
            (
                "Post the verified nonnegative interval total with device and patrol refs.",
                "Record visits backed by both reset evidence sources.",
            ),
            (
                INTERVAL,
                Parameter(("visits", "total")),
                Parameter(("event_ref", "device_log")),
                Parameter(("patrol_ref", "note")),
            ),
        ),
    ),
    tasks=(
        *(
            _post_task(outcome)
            for outcome in ("steady", "reset", "patrol_gap", "different", "drop")
        ),
        Task(
            "raw_reads",
            (
                (
                    User(
                        (
                            "What opening and closing numbers did the display show in {interval}? No tally needed.",
                            "For {interval}, just pull the recorded endpoint reads, not a calculated count.",
                            "I need the two raw display readings for {interval}. Don't enter a total.",
                        )
                    ),
                    READING,
                    Assistant(
                        (
                            "The display started at {reading.start} and ended at {reading.end}. Those are raw readings.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "device_reset",
            (
                (
                    EVENT_ONLY,
                    EVENTS,
                    Assistant(
                        (
                            "The device reset log shows {events.before} just before and {events.after} just after.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcomes=("reset", "different", "patrol_gap")),
        ),
        Task(
            "device_no_reset",
            (
                (
                    EVENT_ONLY,
                    EVENTS,
                    Assistant(("No reset is logged by the device for {interval}.",)),
                ),
            ),
            partial(_cases, outcomes=("steady", "drop")),
        ),
        Task(
            "patrol_note",
            (
                (
                    User(
                        (
                            "What does the patrol note say about reset coverage in {interval}?",
                            "Read the patrol's reset mark for {interval}; I don't need the device log.",
                            "Did the patrol record a reset, no reset, or a gap for {interval}? Don't update the ledger.",
                        )
                    ),
                    PATROL,
                    Assistant(("Patrol note {patrol.ref}: {patrol.event}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pending_only",
            (
                (
                    User(
                        (
                            "I haven't approved a count for {interval}. Can you check the ledger status?",
                            "Is the tally for {interval} still waiting on something? Just read its status.",
                            "I don't have the readings to sign off on {interval}. What stage is the ledger entry at?",
                        )
                    ),
                    Call("ledger", interval="{interval}"),
                    Assistant(
                        ("Ledger status: {result.status}. I didn't post a count.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "reading": (direct_case, _reading),
    "events": (direct_case, _events),
    "patrol": (direct_case, _patrol),
    "ledger": (direct_case, _ledger),
    "post": (direct_case, _post),
}
