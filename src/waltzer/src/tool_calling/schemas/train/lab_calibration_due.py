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
    for _ in range(count):
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(100, 1000), 3)
        due_count = rng.choice((1, 2))
        due_offsets = rng.sample(range(-30, 0), due_count)
        if rng.choice((True, False)):
            due_offsets[0] = 0
        future_offsets = rng.sample(range(1, 51), 3 - due_count)
        dates = [
            today + timedelta(days=offset) for offset in due_offsets + future_offsets
        ]
        entries = list(zip(ids, dates))
        rng.shuffle(entries)
        yield {
            "today": today.isoformat(),
            "instruments": "; ".join(
                f"I-{ident}={due.isoformat()}" for ident, due in entries
            ),
        }


def prepare(*, task_id, case):
    entries = (entry.split("=") for entry in case["instruments"].split("; "))
    instrument, _ = max(
        ((ident, due) for ident, due in entries if due <= case["today"]),
        key=lambda entry: entry[1],
    )
    return Decision(fields=case, arguments={"instrument": instrument})


def resolve(instrument):
    return f"Calibration requested for {instrument}"


CALIBRATION_CERTIFICATES = {
    "I-113": "CAL-8419",
    "I-129": "CAL-8735",
    "I-156": "CAL-9018",
    "I-172": "CAL-9322",
    "I-189": "CAL-9577",
}
CALIBRATION_CYCLE_DAYS = {
    "display balance": 180,
    "bench scale": 90,
    "reference timer": 365,
    "light meter": 120,
    "dial gauge": 270,
}


def cases_upcoming_calibrations(rng, count):
    for _ in range(count):
        reference = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        offsets = rng.sample(range(-15, 16), rng.randint(3, 7))
        if rng.choice((True, False)) and 0 not in offsets:
            offsets[0] = 0
        dates = ", ".join(
            (reference + timedelta(days=offset)).isoformat() for offset in offsets
        )
        yield {"reference_date": reference.isoformat(), "due_dates": dates}


def resolve_upcoming_calibrations(due_dates, reference_date):
    return str(sum(due > reference_date for due in due_dates.split(", ")))


def cases_certificate_id(rng, count):
    for _ in range(count):
        yield {"asset_id": rng.choice(tuple(CALIBRATION_CERTIFICATES))}


def resolve_certificate_id(asset_id):
    return CALIBRATION_CERTIFICATES[asset_id]


def cases_cycle_days(rng, count):
    for _ in range(count):
        yield {"asset_class": rng.choice(tuple(CALIBRATION_CYCLE_DAYS))}


def resolve_cycle_days(asset_class):
    return f"{CALIBRATION_CYCLE_DAYS[asset_class]} days"


def cases_calendar_label(rng, count):
    for _ in range(count):
        yield {
            "asset_id": rng.choice(tuple(CALIBRATION_CERTIFICATES)),
            "due_date": (
                date(2026, 1, 1) + timedelta(days=rng.randrange(365))
            ).isoformat(),
        }


def resolve_calendar_label(asset_id, due_date):
    return f"Calibration due: {asset_id} ({due_date})"


SCHEMA = Schema(
    id="lab_calibration_due",
    tools=(
        Tool(
            id="lab_calibration_due",
            names=(
                "request_calibration",
                "schedule_instrument_calibration",
                "request_instrument_calibration",
                "record_calibration_request",
                "submit_calibration_request",
                "request_lab_instrument_calibration",
                "create_instrument_calibration_request",
                "record_instrument_calibration_request",
                "request_calibration_by_instrument_id",
                "submit_instrument_calibration_request",
            ),
            descriptions=(
                "Request calibration for the specified instrument ID.",
                "Record a calibration request for an instrument.",
                "Submit a calibration request for the selected instrument.",
                "Request calibration of the instrument identified by the supplied ID.",
                "Record a request to calibrate the specified lab instrument.",
                "Create a calibration request for the given instrument identifier.",
                "Request instrument calibration using the selected instrument ID.",
                "Submit a request to calibrate a particular laboratory instrument.",
                "Record the selected instrument's calibration request.",
                "Request calibration for the instrument passed as an argument.",
            ),
            parameters=(Parameter(names=("instrument", "instrument_id")),),
        ),
        Tool(
            id="read_calibration_certificate_id",
            names=("read_calibration_certificate_id",),
            descriptions=(
                "Look up the certificate ID associated with the previous calibration.",
            ),
            parameters=(Parameter(("asset_id",)),),
        ),
        Tool(
            id="count_upcoming_calibrations",
            names=("count_upcoming_calibrations",),
            descriptions=(
                "Count scheduled calibration due dates after a reference date.",
            ),
            parameters=(
                Parameter(("due_dates",)),
                Parameter(("reference_date",)),
            ),
        ),
        Tool(
            id="look_up_calibration_cycle_days",
            names=("look_up_calibration_cycle_days",),
            descriptions=(
                "Find the standard number of days between calibration appointments for an asset class.",
            ),
            parameters=(Parameter(("asset_class",)),),
        ),
        Tool(
            id="draft_calibration_calendar_label",
            names=("draft_calibration_calendar_label",),
            descriptions=(
                "Format a title for a calibration calendar entry without creating a request.",
            ),
            parameters=(
                Parameter(("asset_id",)),
                Parameter(("due_date",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="calibrate",
            traces=(
                (
                    User(
                        (
                            "Today is {today}. Instrument calibration due dates: {instruments}. Request calibration for the instrument with the most recent due date on or before today.",
                            "From {instruments}, request calibration for the instrument with the latest due date no later than {today}.",
                            "On {today}, select the instrument most recently due for calibration, including today, from {instruments}, and request calibration.",
                            "Instrument due dates are {instruments}; today is {today}. Request calibration for the latest date that is today or earlier.",
                            "Find the instrument in {instruments} whose calibration due date is closest to {today} without being later, and request calibration.",
                            "Request calibration for the most recently due instrument as of {today}, counting dates on today: {instruments}.",
                            "Using {today} as today, inspect {instruments} and request calibration for the latest due date at or before today.",
                            "The due dates are {instruments}. As of {today}, request calibration for the instrument with the most recent date that has arrived.",
                            "Which instrument in {instruments} has the latest calibration due date at or before {today}? Request its calibration.",
                            "From {instruments}, request calibration for the instrument most recently due by {today}, including a date of {today}.",
                            "Treat {today} as the current date. Among {instruments}, submit a calibration request for the latest due date not after today.",
                            "Among these instrument calibration dates {instruments}, request calibration for the most recent date less than or equal to {today}.",
                        )
                    ),
                    Call("lab_calibration_due"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="upcoming_calibrations",
            traces=(
                (
                    User(
                        (
                            "As of {reference_date}, how many calibration due dates fall strictly after today? {due_dates}. Do not request calibration.",
                            "Count entries in {due_dates} later than {reference_date}. Exclude dates on or before the reference date.",
                        )
                    ),
                    Call("count_upcoming_calibrations"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_upcoming_calibrations,
        ),
        Task(
            id="certificate_id",
            traces=(
                (
                    User(
                        (
                            "What certificate ID was logged for the previous calibration of sample instrument {asset_id}?",
                            "Read the last calibration certificate identifier for {asset_id}; do not schedule anything.",
                        )
                    ),
                    Call("read_calibration_certificate_id"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_certificate_id,
        ),
        Task(
            id="cycle_days",
            traces=(
                (
                    User(
                        (
                            "How many days are listed between routine calibrations for the sample asset class {asset_class}?",
                            "Read the standard calibration cycle in days for a {asset_class} in the sample schedule.",
                        )
                    ),
                    Call("look_up_calibration_cycle_days"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_cycle_days,
        ),
        Task(
            id="calendar_label",
            traces=(
                (
                    User(
                        (
                            'Draft a calendar title in the form "Calibration due: ID (date)" for asset {asset_id}, due {due_date}. Do not create an event.',
                            'The due date for {asset_id} is {due_date}. Show a draft title starting with "Calibration due:", followed by the asset ID and date in parentheses.',
                        )
                    ),
                    Call("draft_calibration_calendar_label"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_calendar_label,
        ),
    ),
)


SIMULATIONS = {
    "lab_calibration_due": (prepare, resolve),
    "count_upcoming_calibrations": (direct_case, resolve_upcoming_calibrations),
    "read_calibration_certificate_id": (direct_case, resolve_certificate_id),
    "look_up_calibration_cycle_days": (direct_case, resolve_cycle_days),
    "draft_calibration_calendar_label": (direct_case, resolve_calendar_label),
}
