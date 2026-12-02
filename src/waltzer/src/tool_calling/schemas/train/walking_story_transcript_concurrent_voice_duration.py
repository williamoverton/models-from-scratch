"""Measure fictional transcript coverage without treating simultaneous voices as elapsed time."""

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


def _measure(lanes, shift):
    spans = sorted(
        (start + shift * local, stop + shift * local) for start, stop, local in lanes
    )
    cursor = spans[0][0]
    elapsed = 0
    for start, stop in spans:
        elapsed += max(0, stop - max(start, cursor))
        cursor = max(cursor, stop)
    return spans[0][0], cursor, elapsed, sum(stop - start for start, stop in spans)


def _fixtures():
    rng = Random(37224)
    takes, ledgers = {}, {}
    pools = {mode: [] for mode in ("exact", "bounded", "unmatched")}
    for take_id, ledger in zip(
        rng.sample(range(1000, 9000), 540), rng.sample(range(1000, 9000), 540)
    ):
        take, key = f"T{take_id}", f"L{ledger}"
        mode = rng.choice(tuple(pools))
        base = rng.randint(8, 55)
        stop = base + rng.randint(5, 10)
        second = rng.choice((base, base + 3, stop, stop + 2))
        third = second + rng.choice((-2, 0, 3, 8))
        reference = (
            (base, stop, 0),
            (second, second + rng.randint(2, 7), 1),
            (third, third + rng.randint(2, 6), 1),
        )
        shift = rng.choice((-5, -3, 0, 2, 4))
        lanes = tuple(
            (start - shift * local, end - shift * local, local)
            for start, end, local in reference
        )
        low, high = (
            (shift - rng.randint(1, 2), shift + rng.randint(1, 3))
            if mode == "bounded"
            else (shift, shift)
        )
        # A separate observer's second marks: either complete or with one marked second missing.
        marks = {second for start, end, _ in reference for second in range(start, end)}
        if rng.choice((False, True)):
            marks.remove(rng.choice(sorted(marks)))
        takes[take] = (mode, key, lanes, low, high, len(marks))
        ledgers[key] = take
        pools[mode].append(take)
    return takes, ledgers, pools


TAKES, LEDGERS, POOLS = _fixtures()


def _lanes(take):
    rows = TAKES[take][2]
    unions = tuple(
        _measure((row for row in rows if row[2] == clock), 0)[2] for clock in (0, 1)
    )
    return {
        "rows": "; ".join(
            f"{voice} {start}–{stop} s ({'B' if local else 'A'})"
            for voice, (start, stop, local) in zip(("Rae", "Kit", "Bo"), rows)
        ),
        "speaker_s": sum(stop - start for start, stop, _ in rows),
        "voice_range_s": f"{max(unions)}–{sum(unions)}",
    }


def _sync(take):
    mode, ledger, _, low, high, _ = TAKES[take]
    if mode == "unmatched":
        return {"basis": "A and B have no shared marker or offset bounds"}
    basis = (
        f"add {low} s to B"
        if low == high
        else f"add {low} to {high} whole seconds to B"
    )
    return {"ledger": ledger, "basis": basis}


def _exact(ledger):
    mode, _, lanes, shift, _, _ = TAKES[LEDGERS[ledger]]
    if mode != "exact":
        return {"error": "No exact common clock"}
    start, stop, elapsed, speech = _measure(lanes, shift)
    return {
        "summary": f"{start}–{stop} s on A; {elapsed} s with any voice, {speech} speaker-seconds"
    }


def _bounds(ledger):
    mode, _, lanes, low, high, _ = TAKES[LEDGERS[ledger]]
    if mode == "unmatched":
        return {"error": "No common clock bounds"}
    results = tuple(_measure(lanes, shift) for shift in range(low, high + 1))
    start, stop, elapsed, speech = zip(*results)
    return {
        "summary": (
            f"on A: start {min(start)}–{max(start)} s, end {min(stop)}–{max(stop)} s, "
            f"any voice {min(elapsed)}–{max(elapsed)} s; {speech[0]} speaker-seconds"
        )
    }


def _audit(take):
    mode, _, lanes, shift, _, observed = TAKES[take]
    if mode != "exact":
        return {"summary": "Exact comparison unavailable without an exact clock match"}
    _, _, elapsed, _ = _measure(lanes, shift)
    verdict = "agree" if elapsed == observed else "disagree"
    return {
        "summary": f"{verdict}: lane union {elapsed} s; independent observer marks {observed} s"
    }


def _cases(rng, count, *, modes):
    pool = [take for mode in modes for take in POOLS[mode]]
    for _ in range(count):
        yield {"take": rng.choice(pool)}


def _task(id, prompt, calls, reply, *modes):
    return Task(
        id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, modes=modes or tuple(POOLS)),
    )


DURATION = User(
    (
        "For take {take}, give the first and last voice times, seconds with any voice, and total speaker-time. Use bounds if needed.",
        "How long is someone speaking in {take}, versus adding every voice's time? Give common-clock endpoints too, with ranges if needed.",
        "In {take}, measure voice coverage without double-counting overlap, plus the summed voice time and outside endpoints. Report any limits.",
    )
)
SYNC = Call("sync", take="{take}", save_as="clock")
TAKE = Parameter(("take", "take_id"))
LEDGER = Parameter(("ledger", "clock_ledger"))
SCHEMA = Schema(
    id="walking_story_transcript_concurrent_voice_duration",
    offer_all_tools=True,
    tools=(
        Tool(
            "lanes",
            ("voice_lanes", "raw_voice_spans"),
            (
                "Read original voice spans and bounds without clock alignment.",
                "List unaligned timings and bound coverage from the separate clock unions.",
            ),
            (TAKE,),
        ),
        Tool(
            "sync",
            ("clock_match", "find_alignment"),
            (
                "Find the B-to-A offset and measurement ledger.",
                "Check if B can be mapped to A exactly or within bounds.",
            ),
            (TAKE,),
        ),
        Tool(
            "exact",
            ("voice_union", "exact_voice_time"),
            (
                "Measure union, summed voice time and endpoints using an exact ledger.",
                "Give exact common-clock voice coverage and speaker-time.",
            ),
            (LEDGER,),
        ),
        Tool(
            "bounds",
            ("voice_envelope", "bounded_voice_time"),
            (
                "Bound endpoints and coverage over ledger offsets.",
                "Measure ranges under whole-second clock uncertainty.",
            ),
            (LEDGER,),
        ),
        Tool(
            "audit",
            ("compare_voice_tallies", "audit_voice_coverage"),
            (
                "Compare exact lane coverage with independent observer marks.",
                "Check lane union against the separate voice-seconds log.",
            ),
            (TAKE,),
        ),
    ),
    tasks=(
        _task(
            "duration_exact",
            DURATION,
            (SYNC, Call("exact", ledger="{clock.ledger}")),
            "{result.summary}.",
            "exact",
        ),
        _task(
            "duration_bounded",
            DURATION,
            (SYNC, Call("bounds", ledger="{clock.ledger}")),
            "Bounds {result.summary}.",
            "bounded",
        ),
        _task(
            "duration_no_alignment",
            DURATION,
            (SYNC, Call("lanes", take="{take}")),
            "{result.voice_range_s} s with any voice, bounded by the larger clock union and their sum; {result.speaker_s} speaker-seconds. No common-clock endpoints: {clock.basis}.",
            "unmatched",
        ),
        _task(
            "raw_voice_lanes",
            User(
                (
                    "Give me the speaker timings for {take} as logged, no alignment.",
                    "List the original voice intervals and their clocks for {take}.",
                    "Show the raw speaker spans from take {take}, not a coverage total.",
                )
            ),
            (Call("lanes", take="{take}"),),
            "{result.rows}.",
        ),
        _task(
            "clock_relation",
            User(
                (
                    "How should B timestamps be mapped to A for {take}, if at all?",
                    "Check the relationship between clocks A and B in {take}.",
                    "Is there an exact or bounded correction for B in take {take}?",
                )
            ),
            (SYNC,),
            "Clock finding: {clock.basis}.",
        ),
        _task(
            "independent_audit",
            User(
                (
                    "Do the observer's seconds agree with the exact voice union for {take}?",
                    "Check the exact coverage of {take} against the independent observer log.",
                    "For {take}, compare lane coverage to the observer's separate tally.",
                )
            ),
            (Call("audit", take="{take}"),),
            "Comparison: {result.summary}.",
            "exact",
        ),
    ),
)
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("lanes", _lanes),
        ("sync", _sync),
        ("exact", _exact),
        ("bounds", _bounds),
        ("audit", _audit),
    )
}
