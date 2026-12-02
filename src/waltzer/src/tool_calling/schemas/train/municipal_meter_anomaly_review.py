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


def _read_interval(interval):
    rng = Random(interval)
    modulus = rng.choice((10000, 100000))
    prior = rng.randrange(300, modulus - 500)
    current = prior + rng.randrange(300)
    provenance = "both observed"
    event = "none"
    mode = rng.randrange(5)
    if mode == 1:
        prior = modulus - rng.randrange(1, 100)
        current = rng.randrange(100)
        event = "rollover confirmed"
    elif mode == 2:
        current = rng.randrange(150)
        event = "register reset"
    elif mode == 3:
        current = prior + rng.randrange(-130, 350)
        provenance = rng.choice(("prior estimated", "current estimated"))
    elif mode == 4:
        current = prior - rng.randrange(1, 200)
    return {
        "prior": prior,
        "current": current,
        "modulus": modulus,
        "provenance": provenance,
        "event": event,
    }


def _interpret(prior, current, modulus, provenance, event):
    start, end, cycle = int(prior), int(current), int(modulus)
    if provenance != "both observed":
        return {"basis": provenance, "usage": "undetermined (get an observed reading)"}
    if event == "register reset":
        return {
            "basis": "reset in interval",
            "usage": "undetermined (need pre-reset and restart values)",
        }
    if event == "rollover confirmed" and 0 <= end < start < cycle:
        return {"basis": "confirmed rollover", "usage": f"{cycle - start + end} units"}
    if event == "none" and 0 <= start <= end < cycle:
        return {"basis": "observed increase", "usage": f"{end - start} units"}
    return {
        "basis": "inconsistent register sequence",
        "usage": "undetermined (review register history)",
    }


def _history(interval):
    event = _read_interval(interval)["event"]
    if event == "none":
        return {"entry": "No counter event documented in this interval."}
    ticket = f"CE-{Random(interval + '/event').randrange(100000, 1000000)}"
    return {
        "reference": ticket,
        "entry": f"{event.capitalize()} documented in this interval.",
    }


def _open_investigation(event_ref):
    return {
        "event_ref": event_ref,
        "status": "meter investigation queued; billing record unchanged",
    }


def _compare_band(confirmed_usage, band_top):
    usage, top = int(confirmed_usage), int(band_top)
    return {
        "finding": "above the ceiling" if usage > top else "at or below the ceiling",
        "difference": usage - top,
    }


def _cases(with_event=False):
    def build(rng, count):
        for _ in range(count):
            interval = f"MI-{rng.randrange(100000, 1000000)}"
            while with_event and _read_interval(interval)["event"] == "none":
                interval = f"MI-{rng.randrange(100000, 1000000)}"
            band_top = rng.randrange(100, 400)
            yield {
                "interval": interval,
                "confirmed_usage": str(band_top + rng.randrange(-60, 61)),
                "band_top": str(band_top),
            }

    return build


_READ = Call("read", save_as="register", interval="{interval}")
_INTERPRET = Call(
    "interpret",
    prior="{register.prior}",
    current="{register.current}",
    modulus="{register.modulus}",
    provenance="{register.provenance}",
    event="{register.event}",
)
_HISTORY = Call("history", save_as="history", interval="{interval}")

SCHEMA = Schema(
    id="municipal_meter_anomaly_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "read",
            ("read_meter_interval", "fetch_register_pair"),
            (
                "Retrieve the two raw readings, provenance, counter modulus and event marker for an interval.",
                "Read archived register endpoints and their context without changing the source readings.",
            ),
            (Parameter(("interval", "interval_id")),),
        ),
        Tool(
            "interpret",
            ("interpret_meter_delta", "resolve_register_usage"),
            (
                "Derive actual usage from endpoints, register modulus, reading provenance and event; preserve unknown usage.",
                "Distinguish observed movement from estimates, resets and rollovers without editing the meter register.",
            ),
            (
                Parameter(("prior", "start_reading")),
                Parameter(("current", "end_reading")),
                Parameter(("modulus", "cycle_size")),
                Parameter(("provenance", "reading_sources")),
                Parameter(("event", "counter_event")),
            ),
        ),
        Tool(
            "history",
            ("read_counter_event_history", "find_meter_event_entry"),
            (
                "Look up the documented event and its reference for an interval, if present.",
                "Read the device maintenance history for a counter event during this meter interval.",
            ),
            (Parameter(("interval", "interval_id")),),
        ),
        Tool(
            "investigate",
            ("queue_register_investigation", "open_meter_event_review"),
            (
                "Queue an investigation of a documented event by reference after user authorization.",
                "Open a meter-desk review for a specific maintenance entry; do not change any bill or reading.",
            ),
            (Parameter(("event_ref", "maintenance_entry")),),
        ),
        Tool(
            "band",
            ("compare_confirmed_usage_band", "check_meter_usage_band"),
            (
                "Check already confirmed usage against the stated upper end of its comparison band.",
                "Compare a known interval total to a review benchmark, not a raw register or invoice amount.",
            ),
            (
                Parameter(("confirmed_usage", "actual_units")),
                Parameter(("band_top", "upper_units")),
            ),
        ),
    ),
    tasks=(
        Task(
            "reconcile_interval",
            (
                (
                    User(
                        (
                            "For {interval}, determine actual usage if the evidence supports it. Leave estimated or unresolved values alone.",
                            "Review meter interval {interval}. What's the usable delta, and how do the read sources and counter history affect it? No edits.",
                            "Does {interval} give us a defensible consumption total? Tell me the basis, or why the total is unknown.",
                        )
                    ),
                    _READ,
                    _INTERPRET,
                    Assistant(
                        (
                            "Basis: {result.basis}. Actual interval usage: {result.usage}. No record was changed.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "hand_over_register_pair",
            (
                (
                    User(
                        (
                            "Send the archived endpoint values and their read provenance for {interval}; my worksheet will do its own arithmetic.",
                            "For {interval}, pull both raw register values, register cycle size and event marker. Include whether either read was estimated; no delta needed.",
                            "What exactly did the archive retain for {interval}? I need the two register numbers, their provenance, the modulus and any recorded event, not usage.",
                        )
                    ),
                    _READ,
                    Assistant(
                        (
                            "Archive: {register.prior} then {register.current}; {register.provenance}. The modulus is {register.modulus}; event marker: {register.event}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "maintenance_history",
            (
                (
                    User(
                        (
                            "Read the counter event history for {interval}. Was anything documented in that interval? Don't open any new work.",
                            "Maintenance history only: what entry, if any, is on file for {interval}?",
                            "Can you find whether {interval} has a documented counter event? This is just a lookup.",
                        )
                    ),
                    _HISTORY,
                    Assistant(("{history.entry}",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "dispatch_after_review",
            (
                (
                    User(
                        (
                            "What did maintenance document for {interval}, and what is its entry reference? I need to see the record first.",
                            "Look up the maintenance entry and reference for {interval} before I decide what to do with it.",
                            "Show me the event and its reference for {interval}. Hold off on opening an investigation for now.",
                        )
                    ),
                    _HISTORY,
                    Assistant(
                        (
                            "{history.entry} The maintenance reference is {history.reference}.",
                        )
                    ),
                    User(
                        (
                            "Please open a meter investigation for that maintenance reference now. Leave billing alone.",
                            "Send that entry to the meter desk for investigation. Don't revise the invoice.",
                            "Go ahead and queue a meter investigation for the event you just found, without changing the bill.",
                        )
                    ),
                    Call("investigate", event_ref="{history.reference}"),
                    Assistant(("{result.event_ref}: {result.status}.",)),
                ),
            ),
            _cases(with_event=True),
        ),
        Task(
            "screen_usage_band",
            (
                (
                    User(
                        (
                            "Our verified usage for {interval} was {confirmed_usage} units. Is that above the comparison band's {band_top}-unit ceiling?",
                            "Compare the confirmed {confirmed_usage} units from {interval} with the band upper bound of {band_top}. This isn't a billing adjustment.",
                            "The meter desk already verified {confirmed_usage} units for {interval}. Check that against the {band_top}-unit top of the band.",
                        )
                    ),
                    Call(
                        "band",
                        confirmed_usage="{confirmed_usage}",
                        band_top="{band_top}",
                    ),
                    Assistant(
                        (
                            "{confirmed_usage} units is {result.finding} (ceiling: {band_top} units).",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "read": (direct_case, _read_interval),
    "interpret": (direct_case, _interpret),
    "history": (direct_case, _history),
    "investigate": (direct_case, _open_investigation),
    "band": (direct_case, _compare_band),
}
