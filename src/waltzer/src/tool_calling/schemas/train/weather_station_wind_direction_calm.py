"""Read wind-direction provenance after applying the station's calm rule."""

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
    "zero",
    "below",
    "observed",
    "speed_missing",
    "bearing_missing",
    "retained",
    "audit_agrees",
    "audit_differs",
)


def _archive():
    rng = Random(31791)
    packets, rules, vane, samples, encoders, cohorts = {}, {}, {}, {}, {}, {}
    grid = tuple(product(range(6), range(6), range(6)))
    refs = iter(rng.sample(range(10000, 99999), 3 * len(grid) * len(STATES)))
    for state in STATES:
        keys = cohorts[state] = []
        for a, b, c in grid:
            reading, profile, event = (str(next(refs)) for _ in range(3))
            keys.append(reading)
            index = a * 36 + b * 6 + c
            mark = 37 + index
            threshold = (c + 2) * 2
            speed, source = threshold + a * 6 + b + 1, "sampled"
            inclusive = b % 2 == 0
            if state == "zero":
                speed, source = 0, "retained" if a % 2 else "sampled"
            elif state == "below":
                speed = threshold if a % 2 == 0 else threshold - 1 - b % 3
                inclusive = a % 2 == 0 or inclusive
                source = "retained" if b % 2 else "sampled"
            elif state == "observed" and a % 2 == 0:
                speed, inclusive = threshold, False
            elif state == "speed_missing":
                speed = None
            elif state == "bearing_missing":
                speed, mark, source = threshold + index + 1, None, None
            elif state == "retained":
                source = "retained"
            packets[reading] = {
                "mps": None if speed is None else speed / 10,
                "bearing": mark,
                "source": source,
                "rule": profile,
            }
            rules[profile] = {
                "cutoff_mps": threshold / 10,
                "comparison": "at or below" if inclusive else "below",
            }
            field_mark = 37 + (index + (1 if state == "audit_differs" else 0)) % len(
                grid
            )
            vane[event] = {"degrees": field_mark, "packet": reading}
            # Burst values and the encoder service record answer separate queries.
            center = (speed if speed is not None else threshold) / 10
            samples[reading] = {
                "local": f"{7 + a:02d}:{index % 60:02d}",
                "mps": [
                    round(max(0, center - 0.1), 1),
                    center,
                    round(center + b / 10, 1),
                ],
            }
            encoders[reading] = {
                "ref_deg": (b + 1) * 45,
                "indicated_deg": (b + 1) * 45 + a - 3,
                "tolerance_deg": (c + 1) / 2,
            }
            # Event references are available to the field auditor independently of packet lookup.
            if state.startswith("audit_"):
                keys[-1] = event
    return packets, rules, vane, samples, encoders, cohorts


PACKETS, RULES, VANE, SAMPLES, ENCODERS, COHORTS = _archive()


def _cases(rng, count, state="observed"):
    for key in rng.sample(COHORTS[state], count):
        yield {"key": key}


def _packet(reading):
    return PACKETS[reading]


def _rule(ref):
    return RULES[ref]


def _vane(event):
    return VANE[event]


def _samples(reading):
    return SAMPLES[reading]


def _encoder(reading):
    return ENCODERS[reading]


READING = Parameter(("reading", "wind_row"))
CHECK = (
    User(
        (
            "Is there a usable wind direction for reading {key}? Use the station's calm rule, not just the bearing field.",
            "Read wind row {key} and tell me whether its direction can be reported for that observation.",
            "For reading {key}, report the current bearing only if speed, station convention, and provenance support it.",
        )
    ),
    Call("packet", reading="{key}", save_as="packet"),
)
WITH_RULE = CHECK + (Call("rule", ref="{packet.rule}"),)
NOTES = {
    "zero": "Speed is 0 m/s. The station cutoff is {result.comparison} {result.cutoff_mps} m/s, so this is calm. Do not use the packet's {packet.bearing}° as current direction.",
    "below": "Despite nonzero speed ({packet.mps} m/s), the rule is calm at speeds {result.comparison} {result.cutoff_mps} m/s. Do not report {packet.bearing}° as current direction.",
    "observed": "At {packet.mps} m/s this does not meet the calm rule ({result.comparison} {result.cutoff_mps} m/s). The sampled direction is {packet.bearing}°.",
    "bearing_missing": "Speed is {packet.mps} m/s, outside the calm range ({result.comparison} {result.cutoff_mps} m/s), but no direction was recorded.",
    "retained": "Speed is {packet.mps} m/s, outside the calm range ({result.comparison} {result.cutoff_mps} m/s), but {packet.bearing}° is a retained earlier bearing, not a current measurement.",
}
AUDIT = (
    User(
        (
            "For independent vane event {key}, compare its bearing number with the linked packet; don't infer wind conditions.",
            "Does vane audit {key} agree numerically with the logger bearing? Check both, without changing either.",
            "Cross-check the logged bearing against vane event {key}. I'm checking the numbers, not reporting current wind.",
        )
    ),
    Call("vane", event="{key}", save_as="field"),
    Call("packet", reading="{field.packet}"),
)

SCHEMA = Schema(
    id="weather_station_wind_direction_calm",
    tools=(
        Tool(
            "packet",
            ("wind_packet", "read_wind_row"),
            (
                "Read wind speed, bearing, source, and calm rule ref.",
                "Get the recorded wind row and its rule reference.",
            ),
            (READING,),
        ),
        Tool(
            "rule",
            ("wind_calm_rule", "read_calm_threshold"),
            (
                "Read the speed cutoff and whether equality counts as calm.",
                "Look up the calm comparator and cutoff in m/s.",
            ),
            (Parameter(("ref", "rule_ref")),),
        ),
        Tool(
            "vane",
            ("field_vane_audit", "read_manual_vane"),
            (
                "Read an independent vane bearing and linked packet ID.",
                "Get the manual bearing and packet reference for an event.",
            ),
            (Parameter(("event", "audit_key")),),
        ),
        Tool(
            "samples",
            ("wind_speed_burst", "raw_wind_speeds"),
            (
                "List original speed samples for a wind row.",
                "Read the unaggregated speed burst and its local time.",
            ),
            (READING,),
        ),
        Tool(
            "encoder",
            ("vane_encoder_check", "read_vane_bench_test"),
            (
                "Read the associated encoder bench reading and tolerance.",
                "Look up the vane service reference angle, indication and tolerance.",
            ),
            (READING,),
        ),
    ),
    tasks=(
        *(
            Task(
                state,
                (WITH_RULE + (Assistant((note,)),),),
                partial(_cases, state=state),
            )
            for state, note in NOTES.items()
        ),
        Task(
            "speed_missing",
            (
                CHECK
                + (
                    Assistant(
                        (
                            "The packet contains {packet.bearing}°, but speed is missing. I can't apply a calm cutoff or verify a usable current direction.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="speed_missing"),
        ),
        Task(
            "audit_agrees",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "The independent vane and packet both record {field.degrees}°. The logged numbers agree; that alone doesn't establish usable wind direction.",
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
                            "The vane recorded {field.degrees}°, but the packet says {result.bearing}°. The numbers disagree; I left both records unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="audit_differs"),
        ),
        Task(
            "raw_speeds",
            (
                (
                    User(
                        (
                            "Show the original speed burst for wind row {key}, not the prevailing direction.",
                            "List the individual speed samples and local time behind wind reading {key}.",
                            "Give me raw speed readings from wind row {key} without a calm classification.",
                        )
                    ),
                    Call("samples", reading="{key}"),
                    Assistant(
                        (
                            "At {result.local} local, the original speeds were {result.mps} m/s.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "encoder_check",
            (
                (
                    User(
                        (
                            "Pull the vane bench check associated with wind reading {key}.",
                            "For row {key}, I need the encoder's reference angle, indicated angle, and tolerance.",
                            "Look up the service check for {key}, not what the wind vane reported outside.",
                        )
                    ),
                    Call("encoder", reading="{key}"),
                    Assistant(
                        (
                            "Bench check: reference {result.ref_deg}°, indicated {result.indicated_deg}°, tolerance ±{result.tolerance_deg}°.",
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
        ("packet", _packet),
        ("rule", _rule),
        ("vane", _vane),
        ("samples", _samples),
        ("encoder", _encoder),
    )
}
