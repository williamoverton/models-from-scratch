"""Audit rain increments separately from cumulative gauge counters."""

from decimal import Decimal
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


def _build_sessions():
    rng = Random(29941)
    blocks, tickets, catches = {}, {}, {}
    for key, reset_id, check_id in zip(
        rng.sample(range(100, 1000), 240),
        rng.sample(range(1000, 10000), 240),
        rng.sample(range(1000, 10000), 240),
    ):
        boundary = rng.randint(27, 38)
        early, late = rng.randint(18, 60), rng.randint(12, 49)
        counter_start, counter_end = rng.randint(75, 120), rng.randint(3, 64)
        reset_ref, catch_ref = f"Z{reset_id}", f"C{check_id}"
        # The manual collector and automatic logger observe the same storm separately.
        catches[catch_ref] = early + late
        rows = (
            (0, boundary, early),
            (boundary, 60, late + rng.choice((0, 0, -2, 1))),
            (boundary - 7, 75, late + rng.randint(5, 15)),
        )
        blocks[f"G{key}"] = (counter_start, counter_end, rows, reset_ref, catch_ref)
        tickets[reset_ref] = rng.choice((None, None, rng.randint(19, 51)))
    return blocks, tickets, catches


BLOCKS, RESET_LOG, MANUAL_CATCH = _build_sessions()


def _mm(tenths):
    return str(Decimal(tenths) / 10)


def _counter(block):
    start, end, _, ref, _ = BLOCKS[block]
    return {"at_0_mm": _mm(start), "at_60_mm": _mm(end), "reset_ref": ref}


def _increments(block):
    _, _, rows, _, ref = BLOCKS[block]
    start = total = 0
    accepted, excluded = [], []
    for left, right, depth in sorted(rows):
        if left == start and right <= 60:
            total += depth
            accepted.append(f"{left}–{right}")
            start = right
        else:
            excluded.append(f"{left}–{right}")
    return {
        "total_mm": _mm(total),
        "used_min": ", ".join(accepted),
        "excluded_min": ", ".join(excluded),
        "catch_ref": ref,
    }


def _reset(ref):
    minute = RESET_LOG[ref]
    if minute is None:
        return {"entry": "no matching reset recorded"}
    return {"entry": "technician witnessed zeroing", "minute": minute}


def _catch(ref):
    return {"total_mm": _mm(MANUAL_CATCH[ref]), "window_min": "0–60"}


def _semantics(block):
    return {
        "counter": "running depth since zero",
        "increment": "depth collected during its stated span",
        "fall": "not proof of a reset",
    }


def _cases(rng, count, reset=None, matches=None):
    keys = tuple(
        block
        for block, (*_, reset_ref, catch_ref) in BLOCKS.items()
        if (reset is None or (RESET_LOG[reset_ref] is not None) == reset)
        and (
            matches is None
            or (_increments(block)["total_mm"] == _catch(catch_ref)["total_mm"])
            == matches
        )
    )
    for _ in range(count):
        yield {"block": rng.choice(keys)}


BLOCK = Parameter(("block", "gauge_window"))
COUNTER = Call("counter", block="{block}", save_as="meter")
INCREMENTS = Call("increments", block="{block}", save_as="audit")
RESET_CHECK = (
    User(
        (
            "Check what the counter did in {block} and whether the reset log supports calling it a reset. Don't change anything.",
            "If {block}'s hour counter dropped, call it a reset only with logged evidence; don't mark the file.",
            "For {block}, inspect the counter and verify any suspected reset against the technician record, read-only.",
        )
    ),
    COUNTER,
    Call("reset", ref="{meter.reset_ref}", save_as="ticket"),
)
CATCH_CHECK = (
    User(
        (
            "Compare {block}'s audited minute 0–60 increment total with the separate manual catch; report whether they agree.",
            "Before trusting the rainfall total for {block}, compare its non-overlapping hourly increments to the manual collector.",
            "Is the first-hour rainfall for {block} corroborated? Use the increment audit and independent catch.",
        )
    ),
    INCREMENTS,
    Call("catch", ref="{audit.catch_ref}", save_as="manual"),
)

SCHEMA = Schema(
    id="rain_gauge_collection_interval_audit",
    tools=(
        Tool(
            "counter",
            ("gauge_counter_endpoints", "read_running_rain_depth"),
            (
                "Read cumulative endpoint depths and reset log ref.",
                "Get counter readings at minutes 0 and 60 and technician ref.",
            ),
            (BLOCK,),
        ),
        Tool(
            "increments",
            ("audit_gauge_increments", "sum_hourly_rain_intervals"),
            (
                "Total exact non-overlapping increments for minutes 0–60; locate manual catch.",
                "Audit the first hour's increment tiling; return the catch ref.",
            ),
            (BLOCK,),
        ),
        Tool(
            "reset",
            ("read_zeroing_ticket", "look_up_reset_entry"),
            (
                "Read independent zeroing evidence by ref.",
                "Find technician reset entry for this ref.",
            ),
            (Parameter(("ref", "reset_key")),),
        ),
        Tool(
            "catch",
            ("manual_rain_catch", "read_collector_depth"),
            (
                "Read first-hour manual catch by ref.",
                "Look up separate collector's measured hourly depth.",
            ),
            (Parameter(("ref", "catch_key")),),
        ),
        Tool(
            "semantics",
            ("rain_field_definitions", "gauge_measurement_basis"),
            (
                "Explain counter and interval depth fields.",
                "Read gauge field meanings and reset inference limits.",
            ),
            (BLOCK,),
        ),
    ),
    tasks=(
        Task(
            "read_counter",
            (
                (
                    User(
                        (
                            "Read the original running depth at each endpoint for {block}, not rainfall for the hour.",
                            "What did {block}'s cumulative counter display at minutes 0 and 60?",
                            "Give the counter readings at both ends of {block}; don't subtract them.",
                        )
                    ),
                    COUNTER,
                    Assistant(
                        (
                            "The counter shows {meter.at_0_mm} mm at minute 0 and {meter.at_60_mm} mm at minute 60.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_increment_total",
            (
                (
                    User(
                        (
                            "Give the minute 0–60 rain increment total for {block}, excluding cross-boundary overlap.",
                            "How much rain fell in {block}'s first hour by exact spans, without prorating?",
                            "Audit {block}'s first-hour rain increments and name the spans used and skipped.",
                        )
                    ),
                    INCREMENTS,
                    Assistant(
                        (
                            "{audit.total_mm} mm from minutes {audit.used_min}. The crossing span {audit.excluded_min} was not added.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_fields",
            (
                (
                    User(
                        (
                            "Explain the counter and increment fields for {block}; don't rewrite either one.",
                            "Before we relabel {block}, what's the difference between accumulation and an increment? Read only.",
                            "Someone called every lower value a reset in {block}. What do the field definitions actually support?",
                        )
                    ),
                    Call("semantics", block="{block}"),
                    Assistant(
                        (
                            "Counter: {result.counter}. Increment: {result.increment}. A fall is {result.fall}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reset_supported",
            (
                RESET_CHECK
                + (
                    Assistant(
                        (
                            "The counter fell, and a technician witnessed zeroing at minute {ticket.minute}. The endpoints alone don't give hourly rainfall.",
                        )
                    ),
                ),
            ),
            partial(_cases, reset=True),
        ),
        Task(
            "reset_unproven",
            (
                RESET_CHECK
                + (
                    Assistant(
                        (
                            "The counter fell from {meter.at_0_mm} to {meter.at_60_mm} mm, but there is no matching reset entry. The cause and hourly depth aren't established by those endpoints.",
                        )
                    ),
                ),
            ),
            partial(_cases, reset=False),
        ),
        Task(
            "catch_agrees",
            (
                CATCH_CHECK
                + (
                    Assistant(
                        (
                            "The automatic and manual measurements both give {audit.total_mm} mm over minutes 0–60.",
                        )
                    ),
                ),
            ),
            partial(_cases, matches=True),
        ),
        Task(
            "catch_differs",
            (
                CATCH_CHECK
                + (
                    Assistant(
                        (
                            "The increment audit gives {audit.total_mm} mm, but the manual catch gives {manual.total_mm} mm. The independent check doesn't corroborate the audit.",
                        )
                    ),
                ),
            ),
            partial(_cases, matches=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "counter": (direct_case, _counter),
    "increments": (direct_case, _increments),
    "reset": (direct_case, _reset),
    "catch": (direct_case, _catch),
    "semantics": (direct_case, _semantics),
}
