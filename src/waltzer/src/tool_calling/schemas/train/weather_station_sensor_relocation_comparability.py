"""Keep weather summaries on either side of a deployment break separate."""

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
    "stable",
    "moved",
    "raised",
    "old_height_missing",
    "new_height_missing",
    "site_missing",
    "survey_agrees",
    "survey_differs",
)


def _archive():
    rng = Random(47861)
    deployments, periods, samples, surveys, sensors, cohorts = {}, {}, {}, {}, {}, {}
    grid = tuple(product(range(6), range(6), range(6)))
    refs = iter(rng.sample(range(10000, 99999), len(grid) * len(STATES) * 3))
    pads = ("north lawn", "yard", "upper field", "east lawn", "garden", "west field")
    for state in STATES:
        keys = cohorts[state] = []
        for a, b, c in grid:
            station, pair, survey = (str(next(refs)) for _ in range(3))
            keys.append(station)
            height = (12 + a * 2 + c / 10) / 10
            before, after = pads[b], pads[b]
            old_m, new_m = height, height
            if state == "moved":
                after = pads[(b + 1 + c % 5) % 6]
            elif state == "raised":
                new_m = round(height + (c + 1) / 10, 2)
            elif state == "old_height_missing":
                old_m = None
            elif state == "new_height_missing":
                new_m = None
            elif state == "site_missing":
                before, after = (None, after) if a % 2 else (before, None)
            elif state in ("survey_agrees", "survey_differs"):
                new_m = height + (b % 2) * 0.2
            old_m = None if old_m is None else round(old_m, 2)
            new_m = None if new_m is None else round(new_m, 2)
            deployments[station] = {
                "old_site": before,
                "new_site": after,
                "old_m": old_m,
                "new_m": new_m,
                "pair": pair,
                "survey": survey,
            }
            # Independent tape survey, not a copy of the deployment register.
            surveyed = height + ((b + int(state == "survey_differs")) % 2) * 0.2
            surveys[survey] = {"new_m": round(surveyed, 2)}
            day = 1 + a + b * 3
            old, new = round(5.4 + a + c / 10, 1), round(6.2 + b + c / 5, 1)
            periods[pair] = {
                "before": f"Apr {day:02d}",
                "after": f"May {day:02d}",
                "old_c": old,
                "new_c": new,
            }
            samples[station] = {
                "before": f"Apr {day:02d}",
                "after": f"May {day:02d}",
                "old_c": [round(old + d, 1) for d in (-0.6, 0.2, 0.4)],
                "new_c": [round(new + d, 1) for d in (-0.3, -0.2, 0.5)],
            }
            sensors[station] = {
                "channel": "air temperature",
                "unit": "°C",
                "resolution": (0.005, 0.01, 0.02, 0.025, 0.05, 0.1)[c],
                "range_c": [-40 + 2 * a, 45 + 3 * b],
            }
    return deployments, periods, samples, surveys, sensors, cohorts


DEPLOYMENTS, PERIODS, SAMPLES, SURVEYS, SENSORS, COHORTS = _archive()


def _cases(rng, count, state="stable"):
    for station in rng.sample(COHORTS[state], count):
        yield {"station": station}


def _layout(station):
    return DEPLOYMENTS[station]


def _periods(pair):
    return PERIODS[pair]


def _samples(station):
    return SAMPLES[station]


def _survey(ref):
    return SURVEYS[ref]


def _sensor(station):
    return SENSORS[station]


STATION = Parameter(("station", "station_key"))
PAIR = Parameter(("pair", "period_pair"))
LAYOUT = Call("layout", station="{station}", save_as="layout")
MEANS = "{result.before}: {result.old_c} °C; {result.after}: {result.new_c} °C. These are separate air-temperature means."
COMPARE = (
    User(
        (
            "Compare station {station}'s two air-temperature means. Do the deployment records support treating the periods alike?",
            "For station {station}, give the old and new air-temperature means and flag any siting or height break.",
            "Can the two air-temperature periods at station {station} be compared as like-for-like? Show both means and qualify the comparison.",
        )
    ),
    LAYOUT,
    Call("periods", pair="{layout.pair}"),
)
QUALIFICATIONS = {
    "stable": "Both deployments show {layout.old_site} at {layout.old_m} m. The recorded siting is unchanged; two means alone do not establish a trend.",
    "moved": "The site changed from {layout.old_site} to {layout.new_site}, even though the height is still {layout.old_m} m. Do not join the periods into a trend.",
    "raised": "At {layout.old_site}, the mount went from {layout.old_m} to {layout.new_m} m. Do not treat the difference as a continuous trend.",
    "old_height_missing": "The new height is {layout.new_m} m but the old height is undocumented. Like-for-like siting is not established.",
    "new_height_missing": "The old height is {layout.old_m} m but the new height is undocumented. Like-for-like siting is not established.",
    "site_missing": "One site is undocumented. Matching heights alone do not establish comparable exposure.",
}
VERIFY = (
    User(
        (
            "Check station {station}'s new mount height against the independent survey; don't edit the register.",
            "Does the tape survey corroborate the new mounting height for station {station}? Read both sources only.",
            "For station {station}, compare the survey and register heights before calling the new height verified.",
        )
    ),
    LAYOUT,
    Call("survey", ref="{layout.survey}"),
)

SCHEMA = Schema(
    id="weather_station_sensor_relocation_comparability",
    tools=(
        Tool(
            "layout",
            ("deployment_register", "station_mounts"),
            (
                "Read both sites and mount heights, period pair, and survey ref.",
                "Find siting and survey references for both deployments.",
            ),
            (STATION,),
        ),
        Tool(
            "periods",
            ("period_air_means", "temperature_pair"),
            (
                "Read separate air temperature means by period pair.",
                "Get the archived mean for each of two periods.",
            ),
            (PAIR,),
        ),
        Tool(
            "samples",
            ("raw_air_samples", "temperature_spots"),
            (
                "Read original air-temperature samples by station.",
                "List unadjusted spot readings in each period.",
            ),
            (STATION,),
        ),
        Tool(
            "survey",
            ("field_mount_survey", "read_tape_height"),
            (
                "Read the independently measured new mount height.",
                "Look up the field tape measurement by survey reference.",
            ),
            (Parameter(("ref", "survey_ref")),),
        ),
        Tool(
            "sensor",
            ("sensor_card", "channel_specs"),
            (
                "Read air-temperature channel specs.",
                "Show sensor units, range, and resolution.",
            ),
            (STATION,),
        ),
    ),
    tasks=(
        *(
            Task(
                state,
                (COMPARE + (Assistant((MEANS + " " + note,)),),),
                partial(_cases, state=state),
            )
            for state, note in QUALIFICATIONS.items()
        ),
        Task(
            "survey_agrees",
            (
                VERIFY
                + (
                    Assistant(
                        (
                            "The register and tape survey both show {result.new_m} m for the new mount. That corroborates the height only.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="survey_agrees"),
        ),
        Task(
            "survey_differs",
            (
                VERIFY
                + (
                    Assistant(
                        (
                            "The register says {layout.new_m} m; the tape survey says {result.new_m} m. The new height isn't verified. I left the records unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="survey_differs"),
        ),
        Task(
            "source_samples",
            (
                (
                    User(
                        (
                            "Show station {station}'s original air-temperature samples on both dates, not an adjusted series.",
                            "List the individual readings from both station {station} periods. Include their dates.",
                            "Pull the before and after spot readings for station {station} instead of its period means.",
                        )
                    ),
                    Call("samples", station="{station}"),
                    Assistant(
                        (
                            "{result.before}: {result.old_c} °C; {result.after}: {result.new_c} °C. These are the original readings.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "channel_resolution",
            (
                (
                    User(
                        (
                            "What measurement, operating range and resolution does station {station}'s channel have?",
                            "Read station {station}'s sensor spec: quantity, range, and smallest displayed step.",
                            "Identify the channel, units, range, and resolution for station {station}.",
                        )
                    ),
                    Call("sensor", station="{station}"),
                    Assistant(
                        (
                            "It records {result.channel} in {result.unit}; range {result.range_c} {result.unit}, resolution {result.resolution} {result.unit}.",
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
        ("layout", _layout),
        ("periods", _periods),
        ("samples", _samples),
        ("survey", _survey),
        ("sensor", _sensor),
    )
}
