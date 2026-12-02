from datetime import datetime, time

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


_LIMITS = {"residential": (60, 48), "market": (68, 54), "industrial": (75, 63)}


def _screen(timestamp, method, minutes):
    try:
        measured = datetime.fromisoformat(timestamp)
        if measured.utcoffset() is None:
            raise ValueError
    except ValueError:
        return {
            "status": "not comparable",
            "reason": "A valid local timestamp with UTC offset is required.",
        }
    if method != "LAeq" or minutes != "15":
        return {
            "status": "not comparable",
            "reason": "The sample rules require a 15-minute LAeq reading.",
        }
    period = "day" if time(7) <= measured.time() < time(22) else "night"
    return {
        "status": "comparable",
        "reason": "The timestamp and measurement standard pass.",
        "period": period,
    }


def _rule(zone, period):
    return {"limit_dba": _LIMITS[zone][period == "night"], "basis": "15-minute LAeq"}


def _compare(zone, period, level):
    limit = _rule(zone, period)["limit_dba"]
    return {
        "limit_dba": limit,
        "finding": "above limit" if int(level) > limit else "at or below limit",
    }


def _certificate(instrument):
    month = 1 + int(instrument.split("-")[1]) % 12
    return {"instrument": instrument, "renew_by": f"2027-{month:02d}-15"}


def _log(report, finding):
    if finding != "above limit":
        raise ValueError(
            "Only an above-limit comparison can be entered as an exceedance"
        )
    return {"report": report, "entry": "administrative exceedance logged"}


def _cases(profile):
    def build(rng, count):
        for index in range(count):
            zone = rng.choice(tuple(_LIMITS))
            hour = rng.randrange(24)
            period = "day" if 7 <= hour < 22 else "night"
            timestamp = f"2026-10-{rng.randrange(1, 29):02d}T{hour:02d}:{rng.randrange(60):02d}:00"
            method, minutes = "LAeq", "15"
            if profile == "unusable" or (profile == "mixed" and index % 3 != 0):
                defect = rng.randrange(4)
                if defect == 0:
                    timestamp += "+00:00"
                    method = rng.choice(("Lmax", "LCpeak"))
                elif defect == 1:
                    timestamp += "+00:00"
                    minutes = rng.choice(("5", "10", "30"))
                elif defect == 2:
                    timestamp = timestamp[:8] + "32" + timestamp[10:] + "+00:00"
                # Otherwise retain the timestamp without a UTC offset.
            else:
                timestamp += rng.choice(("+00:00", "-04:00", "+02:00"))
            limit = _rule(zone, period)["limit_dba"]
            delta = rng.choice((0, rng.randrange(-8, 0), rng.randrange(1, 12)))
            yield {
                "zone": zone,
                "period": period,
                "timestamp": timestamp,
                "method": method,
                "minutes": minutes,
                "level": str(limit + delta),
                "report": f"NM-{rng.randrange(100000, 1000000)}",
                "instrument": f"SLM-{rng.randrange(1000, 10000)}",
            }

    return build


_REVIEW = User(
    (
        "Report {report}: {zone}, {level} dBA, {method} over {minutes} min at {timestamp} (local). Is it administratively above the limit? Review only.",
        "For {report}, assess whether the noise cap was exceeded: local {timestamp}; {zone}; {level} dBA, {minutes} min {method}. Leave the ledger alone.",
        "Would the {zone} reading for {report} count as an exceedance? It's {level} dBA ({method}, {minutes} min, local time {timestamp}). Tell me, but don't file it.",
    )
)
_SCREEN = Call(
    "screen",
    save_as="screening",
    timestamp="{timestamp}",
    method="{method}",
    minutes="{minutes}",
)
_COMPARE = Call(
    "compare",
    save_as="comparison",
    zone="{zone}",
    period="{screening.period}",
    level="{level}",
)

SCHEMA = Schema(
    id="public_noise_measurement_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "screen",
            ("screen_noise_reading", "check_noise_measurement_standard"),
            (
                "Validate local timestamp and method duration; return the day or night period if usable.",
                "Check a reading's time and standard for administrative comparison and derive its applicable period.",
            ),
            (
                Parameter(("timestamp", "local_time")),
                Parameter(("method", "metric")),
                Parameter(("minutes", "interval_min")),
            ),
        ),
        Tool(
            "rule",
            ("read_zone_noise_limit", "lookup_period_sound_cap"),
            (
                "Read the fictional zone limit for a named day or night period.",
                "Return the noise cap and its measurement basis by zone and period.",
            ),
            (Parameter(("zone", "district_type")), Parameter(("period", "time_band"))),
        ),
        Tool(
            "compare",
            ("compare_screened_sound_level", "assess_noise_exceedance"),
            (
                "Compare a method-valid dBA level to the zone and period limit; equality is not an exceedance.",
                "Assess whether an already screened level is strictly above its administrative cap.",
            ),
            (
                Parameter(("zone", "district_type")),
                Parameter(("period", "time_band")),
                Parameter(("level", "reading_dba")),
            ),
        ),
        Tool(
            "certificate",
            ("read_sound_meter_certificate", "lookup_meter_renewal"),
            (
                "Read the calibration renewal deadline for a sound meter serial.",
                "Look up a sound instrument's certificate renewal date without reviewing any reading.",
            ),
            (Parameter(("instrument", "serial")),),
        ),
        Tool(
            "log",
            ("enter_noise_exceedance", "record_administrative_noise_finding"),
            (
                "Log an administrative exceedance on a report after an authorized above-limit finding.",
                "Enter the confirmed above-limit comparison in the noise report ledger.",
            ),
            (
                Parameter(("report", "measurement_report")),
                Parameter(("finding", "comparison_status")),
            ),
        ),
    ),
    tasks=(
        Task(
            "review_1",
            (
                (
                    _REVIEW,
                    _SCREEN,
                    Assistant(
                        (
                            "I can't determine an exceedance from this reading. {screening.reason}",
                        )
                    ),
                ),
            ),
            _cases("unusable"),
        ),
        Task(
            "review_2",
            (
                (
                    _REVIEW,
                    _SCREEN,
                    _COMPARE,
                    Assistant(
                        (
                            "The {screening.period} cap is {comparison.limit_dba} dBA; {level} dBA is {comparison.finding}. The ledger was not changed.",
                        )
                    ),
                ),
            ),
            _cases("usable"),
        ),
        Task(
            "partial_filing_request",
            (
                (
                    User(
                        (
                            "I have local time {timestamp} and the standard: {minutes} min of {method}. Log an exceedance for {report} only if that's enough; I have no level or zone.",
                            "Screen {report} ({method} over {minutes} min, local {timestamp}). I don't have the dBA value or zone. Only file if you can substantiate an exceedance.",
                            "For {report}, all I can find is this local time {timestamp} and {minutes}-min {method} setup. Can you check it and file an exceedance only if established?",
                        )
                    ),
                    _SCREEN,
                    Assistant(
                        (
                            "I did not log an exceedance. {screening.reason} A comparison also needs the measured dBA level and zone.",
                        )
                    ),
                ),
            ),
            _cases("mixed"),
        ),
        Task(
            "file_signed_finding",
            (
                (
                    User(
                        (
                            "The reviewer already signed the finding 'above limit' on {report}. Enter that administrative finding in the ledger.",
                            "Please file the approved finding above limit for {report}. The measurement and comparison have already been reviewed.",
                            "Log {report} as an administrative exceedance now. The signed comparison status is 'above limit'.",
                        )
                    ),
                    Call("log", report="{report}", finding="above limit"),
                    Assistant(("{result.report}: {result.entry}.",)),
                ),
            ),
            _cases("usable"),
        ),
        Task(
            "standard_only",
            (
                (
                    User(
                        (
                            "Just screen the {method}, {minutes}-min measurement at local {timestamp} for admissibility, not exceedance.",
                            "Is this usable as a measurement under the fictional rules: local {timestamp}, {minutes} min of {method}? Stop before comparing it to a cap.",
                            "For {timestamp} local and {method} over {minutes} min, check the time and method standard only.",
                        )
                    ),
                    _SCREEN,
                    Assistant(("{screening.status}: {screening.reason}",)),
                ),
            ),
            _cases("mixed"),
        ),
        Task(
            "reference_limit",
            (
                (
                    User(
                        (
                            "What is the {period} noise cap in a {zone} zone? I don't have a reading yet.",
                            "Look up the fictional {zone} limit in the {period} band; no measurement comparison needed.",
                            "What's the number in the rules for {zone}, period {period}, and what kind of measurement does it apply to?",
                        )
                    ),
                    Call("rule", zone="{zone}", period="{period}"),
                    Assistant(
                        ("The cap is {result.limit_dba} dBA for {result.basis}.",)
                    ),
                ),
            ),
            _cases("mixed"),
        ),
        Task(
            "instrument_registry",
            (
                (
                    User(
                        (
                            "When is the sound meter certificate for {instrument} due for renewal?",
                            "Before scheduling tomorrow's route, find the calibration renewal deadline of {instrument}.",
                            "Read the certificate record for sound meter {instrument} and give me the renew-by date.",
                        )
                    ),
                    Call("certificate", instrument="{instrument}"),
                    Assistant(
                        (
                            "{result.instrument} is due for renewal by {result.renew_by}.",
                        )
                    ),
                ),
            ),
            _cases("mixed"),
        ),
    ),
)

SIMULATIONS = {
    "screen": (direct_case, _screen),
    "rule": (direct_case, _rule),
    "compare": (direct_case, _compare),
    "certificate": (direct_case, _certificate),
    "log": (direct_case, _log),
}
