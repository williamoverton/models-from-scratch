"""Attribute listed minutes without treating a schedule as a stopwatch."""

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
    rng = Random(52113)
    refs = iter(rng.sample(range(0x10000, 0x100000), 3 * 900))
    for _ in range(900):
        event, log, key = (f"{next(refs):05X}" for _ in range(3))
        titles = tuple(
            rng.sample(("Tide", "Gleam", "Loom", "Flint", "Lark", "Shoal"), 2)
        )
        first, second, pause = (
            rng.randint(12, 34),
            rng.randint(14, 37),
            rng.choice((5, 10, 15, 20)),
        )
        basis = rng.choice(("music only", "with interval", "not documented"))
        listed = (
            first
            + second
            + (
                pause
                if basis == "with interval"
                or (basis == "not documented" and rng.choice((True, False)))
                else 0
            )
        )
        listed += rng.choice((0, 0, 0, 0, 3, -2))
        measured = (
            first + rng.choice((0, 0, 0, 2, -3)),
            second + rng.choice((0, 0, 0, 3, -2)),
            pause + rng.choice((0, 0, 2, -1)),
        )
        elapsed = sum(measured) + rng.choice((0, 0, 0, 0, 4, -2))
        missing = rng.choice((None, None, None, 0, 1, 2, 3))
        observed = tuple(
            None if i == missing else value
            for i, value in enumerate((*measured, elapsed))
        )
        yield (
            event,
            log,
            key,
            titles,
            (first, second, pause, listed),
            observed,
            basis,
            rng.randrange(65, 116, 5),
        )


_ROWS = tuple(_records())
_EVENTS = {row[0]: row for row in _ROWS}
_LOGS = {row[1]: row for row in _ROWS}
_KEYS = {row[2]: row[-2] for row in _ROWS}


def _minutes(value):
    return "unlogged" if value is None else str(value)


def _card(event):
    _, log, key, (a, b), (first, second, pause, listed), _, _, _ = _EVENTS[event]
    return {
        "minutes": f"{a} {first}, {b} {second}, interval {pause}; total {listed}",
        "log": log,
        "print_key": key,
    }


def _clock(log):
    _, _, _, (a, b), _, (first, second, pause, elapsed), _, _ = _LOGS[log]
    return {
        "minutes": f"{a} {_minutes(first)}, {b} {_minutes(second)}, interval {_minutes(pause)}, elapsed {_minutes(elapsed)}"
    }


def _key(key):
    return {"basis": _KEYS[key]}


def _window(event):
    return {"minutes": _EVENTS[event][-1]}


def _order(event):
    a, b = _EVENTS[event][3]
    return {"sequence": f"{a}, interval, {b}"}


def _summary(titles, listed, observed, basis):
    a, b = titles
    first, second, pause, total = listed
    music, full = first + second, first + second + pause
    publication = f"Print sums: {music} min music, {full} with interval."
    if basis == "not documented":
        matching = (
            "music only"
            if total == music
            else "with interval"
            if total == full
            else "neither sum"
        )
        publication += (
            f" The {total}-min total matches {matching}, but its basis is undocumented."
        )
    else:
        expected = music if basis == "music only" else full
        relation = "agrees with" if expected == total else "disagrees with"
        publication += f" The {total}-min total {relation} the stated {basis} basis."
    parts = observed[:3]
    gaps = [name for name, value in zip((a, b, "interval"), parts) if value is None]
    differences = [
        f"{name} {planned}→{actual}"
        for name, planned, actual in zip((a, b, "interval"), listed, parts)
        if actual is not None and planned != actual
    ]
    timing = (
        f"Clock differs from print (min): {', '.join(differences)}."
        if differences
        else "Logged segments agree with print."
    )
    elapsed = observed[3]
    if None not in parts[:2]:
        timing += f" Logged music totals {sum(parts[:2])} min."
    if gaps:
        timing += f" Missing {', '.join(gaps)}; observed segment subtotal {sum(value for value in parts if value is not None)} min, not a complete sum."
        if elapsed is not None:
            timing += f" Independently logged elapsed time: {elapsed} min."
    else:
        subtotal = sum(parts)
        timing += f" Logged segments plus interval total {subtotal} min."
        if elapsed is None:
            timing += " No independent elapsed reading."
        else:
            timing += f" The independent elapsed reading ({elapsed} min) {'agrees' if elapsed == subtotal else 'disagrees'}."
    return f"{publication} {timing}"


def _cases(rng, count):
    for event, log, key, titles, listed, observed, basis, _ in rng.sample(_ROWS, count):
        yield {
            "event": event,
            "log": log,
            "key": key,
            "comparison": _summary(titles, listed, observed, basis),
        }


EVENT = Parameter(("event", "programme_entry"))
LOG = Parameter(("log", "clock_record"))
KEY = Parameter(("key", "printer_note"))
CARD = Call("card", event="{event}", save_as="printed")

SIMULATIONS = {
    "card": (direct_case, _card),
    "clock": (direct_case, _clock),
    "key": (direct_case, _key),
    "window": (direct_case, _window),
    "order": (direct_case, _order),
}

SCHEMA = Schema(
    id="festival_programme_duration_attribution",
    offer_all_tools=True,
    tools=(
        Tool(
            "card",
            ("read_programme_minutes", "printed_duration_card"),
            (
                "Read printed segment, interval and total minutes with evidence links.",
                "Get the programme's published timings, not actual timings.",
            ),
            (EVENT,),
        ),
        Tool(
            "clock",
            ("read_stopwatch_record", "stage_clock_minutes"),
            (
                "Read timed segments, interval and elapsed minutes by clock record.",
                "Get observed minutes from the timekeeper's log.",
            ),
            (LOG,),
        ),
        Tool(
            "key",
            ("read_printer_timing_note", "published_total_basis"),
            (
                "Read what the printed total was meant to include.",
                "Check documented treatment of interval in a print total.",
            ),
            (KEY,),
        ),
        Tool(
            "window",
            ("read_hall_booking_window", "reserved_venue_minutes"),
            (
                "Read minutes reserved at the hall, not show length.",
                "Get the venue allocation for an event.",
            ),
            (EVENT,),
        ),
        Tool(
            "order",
            ("read_stage_running_order", "show_segment_sequence"),
            (
                "Read ordered segments and where the interval falls.",
                "Get the stage sequence without duration estimates.",
            ),
            (EVENT,),
        ),
    ),
    tasks=(
        Task(
            "printed_minutes",
            (
                (
                    User(
                        (
                            "Transcribe the printed timings for {event}; don't use actual timings.",
                            "What segment, interval and total durations were advertised for {event}?",
                            "For {event}, list the durations as they appear in the programme.",
                        )
                    ),
                    CARD,
                    Assistant(("Printed minutes: {printed.minutes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stopwatch_only",
            (
                (
                    User(
                        (
                            "What did the stopwatch log {log} record in minutes? Include missing readings.",
                            "Read only the observed durations from timekeeper record {log}.",
                            "Give me the logged segment, interval and elapsed times from {log}.",
                        )
                    ),
                    Call("clock", log="{log}"),
                    Assistant(("Clock minutes: {result.minutes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_total_policy",
            (
                (
                    User(
                        (
                            "Check print note {key}: was the advertised total meant to include the interval?",
                            "What basis does the printer record under {key} for the total?",
                            "Pull the definition of the printed total from note {key}; don't infer it from the numbers.",
                        )
                    ),
                    Call("key", key="{key}"),
                    Assistant(("Documented basis: {result.basis}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "booked_room",
            (
                (
                    User(
                        (
                            "How many hall minutes are reserved for {event}? I don't need performance length.",
                            "Get the venue allocation in minutes for {event}, not the printed runtime.",
                            "What is the reserved room window for {event}?",
                        )
                    ),
                    Call("window", event="{event}"),
                    Assistant(
                        ("The booking reserves {result.minutes} minutes for the hall.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "break_placement",
            (
                (
                    User(
                        (
                            "Give me the stage order for {event}, including the break, without timings.",
                            "Where does the interval sit in the running order for {event}?",
                            "List the stage sequence for {event}; leave the minute counts out.",
                        )
                    ),
                    Call("order", event="{event}"),
                    Assistant(("Running order: {result.sequence}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_attribution",
            (
                (
                    User(
                        (
                            "For {event}, reconcile print minutes with the timekeeper and printer's basis. Report supported sums and gaps; don't edit the card.",
                            "Audit the total for {event} against the printed breakdown, print note and actual timings. Distinguish partial sums and elapsed time.",
                            "Check what {event}'s print total counts and compare with the clock. Give sums and conflicts; leave the programme as printed.",
                        )
                    ),
                    CARD,
                    Call("key", key="{printed.print_key}", save_as="basis"),
                    Call("clock", log="{printed.log}", save_as="observed"),
                    Assistant(("{comparison}",)),
                ),
            ),
            _cases,
        ),
    ),
)
