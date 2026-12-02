"""Read tempo units and translate exact rates without inferring a unit from meter."""

from fractions import Fraction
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


DURATION = {
    "dotted half": Fraction(3, 4),
    "half": Fraction(1, 2),
    "dotted quarter": Fraction(3, 8),
    "quarter": Fraction(1, 4),
    "eighth": Fraction(1, 8),
    "sixteenth": Fraction(1, 16),
}
CLICK_UNITS = ("quarter", "eighth", "sixteenth")


def _catalog():
    rng = Random(50829)
    states = [
        state for state in ("agrees", "conflicts", "missing_unit") for _ in range(250)
    ]
    rng.shuffle(states)
    for ref, state in zip(rng.sample(range(1000, 10000), len(states)), states):
        bpm = rng.randrange(48, 109)
        unit = rng.choice(tuple(DURATION))
        meter = rng.choice(("2/4", "3/4", "4/4", "6/8", "9/8", "12/8"))
        drift = rng.choice((-3, -2, -1, 1, 2, 3)) if state == "conflicts" else 0
        # Monitor measurements are a separate snapshot, including when the score lost its beat symbol.
        measured = {
            click: Fraction(bpm) * DURATION[unit] / DURATION[click] + drift
            for click in CLICK_UNITS
        }
        yield (
            f"M{ref}",
            (bpm, None if state == "missing_unit" else unit, meter, measured),
        )


CHARTS = dict(_catalog())


def _read_marking(chart):
    bpm, unit, _, _ = CHARTS[chart]
    return {"bpm": bpm, "beat_unit": unit or "unspecified"}


def _read_meter(chart):
    return {"meter": CHARTS[chart][2]}


def _convert(bpm, beat_unit, click_unit):
    if beat_unit not in DURATION or click_unit not in DURATION:
        return {"error": "both note units required"}
    return {"rate": str(Fraction(bpm) * DURATION[beat_unit] / DURATION[click_unit])}


def _monitor(chart, click_unit):
    return {"measured": str(CHARTS[chart][3][click_unit])}


def _save(chart, click_unit, rate):
    bpm, unit, _, measured = CHARTS[chart]
    if (
        unit is None
        or str(measured[click_unit]) != rate
        or _convert(bpm, unit, click_unit)["rate"] != rate
    ):
        return {"status": "not saved"}
    return {"status": "saved"}


def _chart_cases(rng, count):
    for chart in rng.sample(tuple(CHARTS), count):
        yield {"chart": chart}


def _cases(rng, count, *, outcome=None):
    pool = []
    for chart, (bpm, unit, _, measured) in CHARTS.items():
        for click in CLICK_UNITS:
            if unit is None:
                branch = "missing_unit"
            else:
                branch = (
                    "agrees"
                    if _convert(bpm, unit, click)["rate"] == str(measured[click])
                    else "conflicts"
                )
            if (
                outcome is None
                or branch == outcome
                or (outcome == "known_unit" and unit is not None)
            ):
                pool.append({"chart": chart, "click": click})
    yield from rng.sample(pool, count)


def _given(rng, count):
    for _ in range(count):
        beat, click = rng.sample(tuple(DURATION), 2)
        yield {"bpm": str(rng.randrange(49, 132)), "beat": beat, "click": click}


CHART = Parameter(("chart", "score"))
CLICK = Parameter(("click_unit", "pulse_unit"))
MARK = Call("marking", save_as="mark", chart="{chart}")
RATE = Call(
    "convert",
    save_as="converted",
    bpm="{mark.bpm}",
    beat_unit="{mark.beat_unit}",
    click_unit="{click}",
)
MONITOR = Call("monitor", save_as="monitor", chart="{chart}", click_unit="{click}")
SCORE_RATE = User(
    (
        "From the marking in {chart}, give me the exact clicks/min at one click per {click} note.",
        "Use the score tempo for {chart}, not the monitor, to work out the exact {click} click rate.",
        "How fast should the {click} clicks be in {chart} at the printed tempo? Don't round.",
    )
)
PRESET = User(
    (
        "Save a {click} click preset for {chart} only if the marked tempo converts to the exact rate in the click monitor log.",
        "For {chart} I want one click per {click} note. File a preset only if the score's beat marking and monitor agree on that rate.",
        "Compare the score-derived {click} click rate for {chart} with the monitor. Save the preset only on an exact match.",
    )
)


SCHEMA = Schema(
    "music_practice_tempo_reference",
    tools=(
        Tool(
            "marking",
            ("read_tempo_mark", "score_beat_tempo"),
            (
                "Read printed BPM and its beat unit.",
                "Get the score's tempo number and note symbol.",
            ),
            (CHART,),
        ),
        Tool(
            "meter",
            ("read_time_signature", "score_meter"),
            (
                "Read the printed time signature.",
                "Look up the meter, not the tempo marking.",
            ),
            (CHART,),
        ),
        Tool(
            "convert",
            ("exact_click_rate", "convert_click_tempo"),
            (
                "Convert BPM at one beat unit to clicks/min at another.",
                "Calculate an exact click rate from two note units.",
            ),
            (
                Parameter(("bpm", "beats_per_minute")),
                Parameter(("beat_unit", "source_note")),
                CLICK,
            ),
        ),
        Tool(
            "monitor",
            ("read_click_monitor", "measured_click_rate"),
            (
                "Read the logged clicks/min for a note unit.",
                "Get the monitor's observed click rate at a requested unit.",
            ),
            (CHART, CLICK),
        ),
        Tool(
            "save",
            ("save_practice_preset", "file_click_preset"),
            (
                "Save a practice click rate confirmed by the monitor.",
                "File a preset with a score- and monitor-backed click rate.",
            ),
            (CHART, CLICK, Parameter(("rate", "clicks_per_minute"))),
        ),
    ),
    tasks=(
        Task(
            "explicit_units",
            (
                (
                    User(
                        (
                            "The tempo is {bpm} beats/min at the {beat} note. What is the exact rate with one click per {click} note?",
                            "Convert {bpm} {beat} notes/min to {click} clicks/min without rounding.",
                            "At {bpm} BPM counted in {beat} notes, give me the exact per-minute rate for a {click} click.",
                        )
                    ),
                    Call(
                        "convert", bpm="{bpm}", beat_unit="{beat}", click_unit="{click}"
                    ),
                    Assistant(
                        ("The {click} pulse is exactly {result.rate} clicks/min.",)
                    ),
                ),
            ),
            _given,
        ),
        Task(
            "mark_only",
            (
                (
                    User(
                        (
                            "What BPM and beat note are actually marked in {chart}? No conversions.",
                            "Read the tempo marking in {chart} as printed; give me the number and its beat unit.",
                            "Can you check what tempo number and note symbol the score {chart} provides?",
                        )
                    ),
                    MARK,
                    Assistant(
                        (
                            "The BPM number is {mark.bpm}; the marked beat unit is {mark.beat_unit}.",
                        )
                    ),
                ),
            ),
            _chart_cases,
        ),
        Task(
            "score_rate_known",
            (
                (
                    SCORE_RATE,
                    MARK,
                    RATE,
                    Assistant(
                        (
                            "At the printed {mark.bpm} BPM per {mark.beat_unit} note, set {click} clicks to {converted.rate} per minute.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="known_unit"),
        ),
        Task(
            "score_rate_unknown",
            (
                (
                    SCORE_RATE,
                    MARK,
                    Assistant(
                        (
                            "The score gives {mark.bpm} BPM without a note value. What beat unit does that number count?",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="missing_unit"),
        ),
        Task(
            "meter_only",
            (
                (
                    User(
                        (
                            "What time signature is printed in {chart}? I don't need the tempo marking.",
                            "For {chart}, just tell me the notated meter.",
                            "Which meter does {chart} use in the score?",
                        )
                    ),
                    Call("meter", chart="{chart}"),
                    Assistant(("The printed meter is {result.meter}.",)),
                ),
            ),
            _chart_cases,
        ),
        Task(
            "monitor_only",
            (
                (
                    User(
                        (
                            "What rate did the monitor log for {click} clicks on {chart}?",
                            "Read the device's captured {click} click rate for {chart}; don't calculate the score tempo.",
                            "How many {click} clicks per minute did the monitor measure for {chart}?",
                        )
                    ),
                    MONITOR,
                    Assistant(("The monitor logged {monitor.measured} clicks/min.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preset_agrees",
            (
                (
                    PRESET,
                    MARK,
                    RATE,
                    MONITOR,
                    Call(
                        "save",
                        chart="{chart}",
                        click_unit="{click}",
                        rate="{converted.rate}",
                    ),
                    Assistant(
                        (
                            "Both give {converted.rate} clicks/min; the {click} preset was {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="agrees"),
        ),
        Task(
            "preset_conflicts",
            (
                (
                    PRESET,
                    MARK,
                    RATE,
                    MONITOR,
                    Assistant(
                        (
                            "No preset saved. The score gives {converted.rate} clicks/min and the monitor logged {monitor.measured}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflicts"),
        ),
        Task(
            "preset_missing_unit",
            (
                (
                    PRESET,
                    MARK,
                    Assistant(
                        (
                            "I didn't save a preset: the marking gives {mark.bpm} BPM, but no beat unit. Which note value does that BPM count?",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="missing_unit"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "marking": (direct_case, _read_marking),
    "meter": (direct_case, _read_meter),
    "convert": (direct_case, _convert),
    "monitor": (direct_case, _monitor),
    "save": (direct_case, _save),
}
