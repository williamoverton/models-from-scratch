from decimal import Decimal

from datetime import date, timedelta

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    base = date(2021, 1, 1)
    for _ in range(count):
        start = base + timedelta(days=rng.randrange(2000))
        days = [(start + timedelta(days=i)).isoformat() for i in range(3)]
        usage = rng.sample(range(1, 101), 3)
        yield {
            "readings": "; ".join(
                f"{day}: {value} kWh" for day, value in zip(days, usage)
            ),
            "choices": list(zip(days, usage)),
        }


def prepare(*, task_id, case):
    day, _ = max(case["choices"], key=lambda choice: choice[1])
    return Decision(fields=case, arguments={"day": day})


def resolve(day):
    return f"Flagged day: {day}."


TARIFF_WINDOWS = {
    "Riverside": {"weekday": "16:00–20:00", "weekend": "no peak window"},
    "Hilltop": {"weekday": "17:00–21:00", "weekend": "10:00–14:00"},
}

MISSING_INTERVALS = {
    ("M-07", "2026-03-01"): ("07:30–08:00", "19:00–19:30"),
    ("M-07", "2026-03-02"): (),
    ("M-09", "2026-03-01"): ("01:00–01:30",),
    ("M-09", "2026-03-03"): ("08:00–08:30", "08:30–09:00"),
}


def daily_mean_cases(rng, count):
    for case in cases(rng, count):
        yield {"readings": case["readings"]}


def reading_date_cases(rng, count):
    for _ in range(count):
        start = date(2026, 3, 1) + timedelta(days=rng.randrange(300))
        dates = [
            (start + timedelta(days=offset)).isoformat()
            for offset in range(rng.randint(1, 7))
        ]
        entries = [
            (day, rng.randint(1, 100))
            for day in dates + rng.choices(dates, k=rng.randrange(3))
        ]
        rng.shuffle(entries)
        yield {"readings": "; ".join(f"{day}: {value} kWh" for day, value in entries)}


def tariff_window_cases(rng, count):
    for _ in range(count):
        tariff = rng.choice(tuple(TARIFF_WINDOWS))
        yield {"tariff": tariff, "day": rng.choice(tuple(TARIFF_WINDOWS[tariff]))}


def meter_coverage_cases(rng, count):
    for _ in range(count):
        meter_id, day = rng.choice(tuple(MISSING_INTERVALS))
        yield {"meter_id": meter_id, "date": day}


def resolve_average_daily_kwh(readings):
    values = [int(row.split(":", 1)[1].split()[0]) for row in readings.split(";")]
    return f"{Decimal(sum(values)) / len(values):.1f}"


def resolve_get_peak_tariff_window(tariff, day):
    return TARIFF_WINDOWS[tariff][day]


def resolve_count_daily_reading_dates(readings):
    return str(len({row.split(":", 1)[0].strip() for row in readings.split(";")}))


def resolve_read_day_meter_coverage(meter_id, date):
    return ", ".join(MISSING_INTERVALS[(meter_id, date)]) or "no missing intervals"


SCHEMA = Schema(
    id="energy_flag_maximum_usage_day",
    tools=(
        Tool(
            id="energy_flag_maximum_usage_day",
            names=(
                "report_peak_usage_day",
                "report_highest_daily_usage_selection",
                "report_flagged_day",
                "acknowledge_selected_day",
                "return_flagged_date",
                "report_peak_day_selection",
                "confirm_day_flag",
                "echo_selected_day",
                "show_flagged_date",
                "report_day_for_flagging",
            ),
            descriptions=(
                "Acknowledge the selected day identifier.",
                "Report the date selected for flagging.",
                "Return the supplied date as a flagged day.",
                "Confirm the provided day as the flagging selection.",
                "Show the selected date with a flagged label.",
                "Report a flag for the given day.",
                "Echo the provided date as flagged.",
                "Return the selected day in a flagged-day message.",
                "Present the supplied date as the flagged selection.",
                "Output a flagged-day label for the given date.",
            ),
            parameters=(Parameter(names=("day", "date")),),
        ),
        Tool(
            id="average_daily_kwh",
            names=("average_daily_kwh",),
            descriptions=(
                "Calculate the arithmetic mean of the daily usage readings.",
            ),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="get_peak_tariff_window",
            names=("get_peak_tariff_window",),
            descriptions=("Look up on-peak pricing hours for a tariff.",),
            parameters=(
                Parameter(("tariff",)),
                Parameter(("day",)),
            ),
        ),
        Tool(
            id="count_daily_reading_dates",
            names=("count_daily_reading_dates",),
            descriptions=("Count dates represented in a usage log.",),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="read_day_meter_coverage",
            names=("read_day_meter_coverage",),
            descriptions=("Report missing recording intervals for a given date.",),
            parameters=(
                Parameter(("meter_id",)),
                Parameter(("date",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="peak",
            traces=(
                (
                    User(
                        (
                            "Which day had the maximum energy usage? {readings}.",
                            "Flag the day with the highest kWh reading: {readings}.",
                            "Flag the date with the greatest kWh usage in these readings: {readings}.",
                            "From {readings}, identify and flag the highest-usage day.",
                            "Which date should be flagged for the largest energy reading? {readings}.",
                            "Select the peak consumption day and flag it: {readings}.",
                            "The daily readings are {readings}; flag the day with the most kWh.",
                            "Among {readings}, flag the date recording the maximum energy use.",
                            "Find the highest daily usage in {readings} and flag its day.",
                            "Flag the day corresponding to the largest kWh value: {readings}.",
                            "Given the energy readings {readings}, which day is the peak? Flag it.",
                            "Compare {readings} and flag the date with greatest consumption.",
                        )
                    ),
                    Call("energy_flag_maximum_usage_day"),
                    Assistant(("{result}", "The selection is confirmed. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="daily_mean",
            traces=(
                (
                    User(
                        (
                            "The daily readings were {readings}. What was the average in kWh per day, to one decimal place?",
                            "Find the arithmetic mean of these daily usage readings, to one decimal place: {readings}.",
                        )
                    ),
                    Call("average_daily_kwh"),
                    Assistant(("Average use was {result} kWh per day.",)),
                ),
            ),
            cases=daily_mean_cases,
        ),
        Task(
            id="peak_window",
            traces=(
                (
                    User(
                        (
                            "What hours qualify for peak pricing on a {day} under the sample {tariff} tariff?",
                            "Read the on-peak time window for the {day} schedule of the sample {tariff} tariff.",
                        )
                    ),
                    Call("get_peak_tariff_window"),
                    Assistant(("Peak-pricing schedule: {result}.",)),
                ),
            ),
            cases=tariff_window_cases,
        ),
        Task(
            id="reading_dates",
            traces=(
                (
                    User(
                        (
                            "How many distinct dates are represented by these readings: {readings}?",
                            "Count the separate calendar dates in this log, counting repeated dates once: {readings}.",
                        )
                    ),
                    Call("count_daily_reading_dates"),
                    Assistant(("Dates represented: {result}.",)),
                ),
            ),
            cases=reading_date_cases,
        ),
        Task(
            id="meter_coverage",
            traces=(
                (
                    User(
                        (
                            "Which recording intervals are missing for meter {meter_id} on {date} in the sample audit log?",
                            "Check recording completeness on {date} for sample meter {meter_id} and list any gaps.",
                        )
                    ),
                    Call("read_day_meter_coverage"),
                    Assistant(("Coverage audit: {result}.",)),
                ),
            ),
            cases=meter_coverage_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_flag_maximum_usage_day": (prepare, resolve),
    "average_daily_kwh": (direct_case, resolve_average_daily_kwh),
    "get_peak_tariff_window": (direct_case, resolve_get_peak_tariff_window),
    "count_daily_reading_dates": (direct_case, resolve_count_daily_reading_dates),
    "read_day_meter_coverage": (direct_case, resolve_read_day_meter_coverage),
}
