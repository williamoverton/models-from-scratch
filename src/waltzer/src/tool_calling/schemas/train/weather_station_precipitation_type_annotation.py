"""Keep the optical precipitation flag separate from exact-interval type notes."""

from datetime import date, timedelta
from functools import partial
from itertools import product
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


STATES = (
    "rain",
    "mixed",
    "absent",
    "wrong_start",
    "wrong_end",
    "wrong_date",
    "audit_agrees",
    "audit_differs",
)


def _clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _archive():
    rng = Random(52167)
    flags, journals, bursts, gauges, observations, cohorts = {}, {}, {}, {}, {}, {}
    grid = tuple(product(range(6), range(6), range(6)))
    refs = iter(rng.sample(range(10000, 99999), 3 * len(grid) * len(STATES)))
    for state in STATES:
        keys = cohorts[state] = []
        for a, b, c in grid:
            window, journal, observer = (str(next(refs)) for _ in range(3))
            keys.append(window)
            day = date(2025, 10, 12) + timedelta(days=a * 36 + b * 6 + c)
            start = (6 + a) * 60 + b * 5
            end = start + 12 + c * 3
            wet = (a + b + c) % 2 == 0
            flag = "detected" if wet else "not detected"
            bounds = {"date": str(day), "start": _clock(start), "end": _clock(end)}
            flags[window] = {
                **bounds,
                "flag": flag,
                "journal": journal,
                "observer": observer,
            }
            kind = (
                "mixed"
                if state == "mixed" or (state not in ("rain", "absent") and b % 2)
                else "rain"
            )
            if state == "absent":
                journals[journal] = {"type": None}
            else:
                note_day = day - timedelta(days=1) if state == "wrong_date" else day
                note_start = start - (1 + c) if state == "wrong_start" else start
                note_end = end + (1 + a) if state == "wrong_end" else end
                journals[journal] = {
                    "type": kind,
                    "date": str(note_day),
                    "start": _clock(note_start),
                    "end": _clock(note_end),
                }
            seen = not wet if state == "audit_differs" else wet
            observations[observer] = {"flag": "detected" if seen else "not detected"}
            bursts[window] = {
                **bounds,
                "counts": [3 + a, 2 + b, 1 + c] if wet else [0, 0, 0],
            }
            tips, bucket = a * 36 + b * 6 + c, (1 + b) / 10
            gauges[window] = {
                **bounds,
                "tips": tips,
                "mm_per_tip": bucket,
                "mm": round(tips * bucket, 1),
            }
    return flags, journals, bursts, gauges, observations, cohorts


FLAGS, JOURNALS, BURSTS, GAUGES, OBSERVATIONS, COHORTS = _archive()


def _cases(rng, count, state="rain"):
    for window in rng.sample(COHORTS[state], count):
        yield {"window": window}


def _flag(window):
    return FLAGS[window]


def _journal(ref):
    return JOURNALS[ref]


def _burst(window):
    return BURSTS[window]


def _gauge(window):
    return GAUGES[window]


def _field(ref):
    return OBSERVATIONS[ref]


WINDOW = Parameter(("window", "interval_key"))
FLAG = Call("flag", window="{window}", save_as="optical")
CHECK = (
    User(
        (
            "For interval {window}, report the optical precipitation flag and any observer type for that exact interval separately.",
            "What did the sensor flag in {window}, and did an observer label the same interval rain or mixed? Keep the sources separate.",
            "Read interval {window}'s sensor flag and give the observer's type only if the note covers the identical window.",
        )
    ),
    FLAG,
    Call("journal", ref="{optical.journal}"),
)
OPTICAL = "Optical flag: {optical.flag}. "
BOUNDS = "{optical.date} {optical.start}–{optical.end}"
MATCHED = "Observer annotated {result.type} for that exact interval. The flag itself does not identify type."
WRONG = (
    "The observer's note is for {result.date} {result.start}–{result.end}, not "
    + BOUNDS
    + ". No type confirmed for this interval."
)
NOTES = {
    "rain": MATCHED,
    "mixed": MATCHED,
    "absent": "No observer type note was found; type is unknown.",
    "wrong_start": WRONG,
    "wrong_end": WRONG,
    "wrong_date": WRONG,
}
AUDIT = (
    User(
        (
            "Check interval {window}'s optical detection against the independent spotter flag, not the type note.",
            "For window {window}, did the optical detector and field spotter agree on whether anything was falling?",
            "Compare recorded precipitation presence for {window} across the optical head and spotter. No type inference.",
        )
    ),
    FLAG,
    Call("field", ref="{optical.observer}"),
)

SCHEMA = Schema(
    id="weather_station_precipitation_type_annotation",
    tools=(
        Tool(
            "flag",
            ("optical_precip_flag", "read_precip_detection"),
            (
                "Read optical presence flag, exact bounds and observer refs.",
                "Get the detector flag and references for interval observers.",
            ),
            (WINDOW,),
        ),
        Tool(
            "journal",
            ("precip_type_notebook", "observer_type_note"),
            (
                "Read observer type with its own date and bounds, if available.",
                "Look up the independent type note and the interval it labels.",
            ),
            (Parameter(("ref", "note_ref")),),
        ),
        Tool(
            "burst",
            ("raw_optical_pulses", "read_precip_counts"),
            (
                "Read the unaggregated optical pulse counts.",
                "List the recorded detector counts for an interval.",
            ),
            (WINDOW,),
        ),
        Tool(
            "gauge",
            ("tip_bucket_total", "read_precip_accumulation"),
            (
                "Read tipping-bucket count, calibration and accumulation.",
                "Get interval liquid-equivalent depth and associated bucket tips.",
            ),
            (WINDOW,),
        ),
        Tool(
            "field",
            ("spotter_presence", "read_field_detection"),
            (
                "Read independent visual presence for the referenced interval.",
                "Find the spotter's yes/no precipitation flag, not the type.",
            ),
            (Parameter(("ref", "spotter_ref")),),
        ),
    ),
    tasks=(
        *(
            Task(
                state,
                (CHECK + (Assistant((OPTICAL + note,)),),),
                partial(_cases, state=state),
            )
            for state, note in NOTES.items()
        ),
        Task(
            "audit_agrees",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "{optical.date} {optical.start}–{optical.end}: optical and spotter flags both say {result.flag}. This corroborates the presence flag, not the type.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="audit_agrees"),
        ),
        Task(
            "audit_differs",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "{optical.date} {optical.start}–{optical.end}: optical flag {optical.flag}; spotter flag {result.flag}. The sources disagree; don't call this independently corroborated.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="audit_differs"),
        ),
        Task(
            "raw_detector",
            (
                (
                    User(
                        (
                            "Pull the original optical pulse counts for window {window}; don't classify type.",
                            "Show detector counts and their time window for {window}, not the flag.",
                            "For {window}, give the raw pulse counts rather than a rain or mixed label.",
                        )
                    ),
                    Call("burst", window="{window}"),
                    Assistant(
                        (
                            "{result.date} {result.start}–{result.end}: optical pulse counts {result.counts}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bucket_depth",
            (
                (
                    User(
                        (
                            "For {window}, give the tipping-bucket total and calibration, not a rain/mixed label.",
                            "How many tips and how much liquid-equivalent depth were measured in {window}?",
                            "Look up the bucket accumulation for interval {window}; include tips and depth per tip.",
                        )
                    ),
                    Call("gauge", window="{window}"),
                    Assistant(
                        (
                            "{result.tips} tips at {result.mm_per_tip} mm/tip gave {result.mm} mm for {result.date} {result.start}–{result.end}. This is an accumulation, not type.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, reader)
    for name, reader in (
        ("flag", _flag),
        ("journal", _journal),
        ("burst", _burst),
        ("gauge", _gauge),
        ("field", _field),
    )
}
