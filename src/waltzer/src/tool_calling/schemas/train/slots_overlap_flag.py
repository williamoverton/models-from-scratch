from datetime import datetime, timedelta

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
        base = datetime(2026, 1, 1, 9) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(100, 1000), 3)
        intervals = [
            (base + timedelta(minutes=start), base + timedelta(minutes=end))
            for start, end in ((0, 30), (20, 50), (60, 90))
        ]
        target_start = base + timedelta(minutes=5)
        target_end = base + timedelta(minutes=20)
        # Only the first interval overlaps: the second begins exactly at the target's end.
        entries = list(zip(ids, intervals))
        rng.shuffle(entries)
        yield {
            "target": f"{target_start.isoformat(timespec='minutes')} to {target_end.isoformat(timespec='minutes')}",
            "appointments": "; ".join(
                f"A-{ident}={start.isoformat(timespec='minutes')} to {end.isoformat(timespec='minutes')}"
                for ident, (start, end) in entries
            ),
        }


def prepare(*, task_id, case):
    target_start, target_end = (
        datetime.fromisoformat(value) for value in case["target"].split(" to ")
    )
    for entry in case["appointments"].split("; "):
        ident, interval = entry.split("=")
        start, end = (datetime.fromisoformat(value) for value in interval.split(" to "))
        if start < target_end and target_start < end:
            return Decision(fields=case, arguments={"appointment": ident})
    raise ValueError("No overlapping appointment")


def resolve(appointment):
    return f"Flagged appointment: {appointment}"


def interval_pair_cases(rng, count):
    for _ in range(count):
        day_start = datetime(2026, 1, 1, 8) + timedelta(days=rng.randrange(365))
        first_start = day_start + timedelta(minutes=rng.randrange(0, 360, 5))
        first_end = first_start + timedelta(minutes=rng.randrange(15, 91, 5))
        second_start = first_end + timedelta(minutes=rng.choice((-15, -5, 0, 5, 15)))
        second_end = second_start + timedelta(minutes=rng.randrange(15, 91, 5))
        intervals = [
            f"{start.isoformat(timespec='minutes')} to {end.isoformat(timespec='minutes')}"
            for start, end in ((first_start, first_end), (second_start, second_end))
        ]
        rng.shuffle(intervals)
        yield dict(zip(("first_interval", "second_interval"), intervals))


def _interval_bounds(interval):
    start, end = interval.split(" to ")
    return datetime.fromisoformat(start), datetime.fromisoformat(end)


def resolve_shared_endpoint(first_interval, second_interval):
    first_start, first_end = _interval_bounds(first_interval)
    second_start, second_end = _interval_bounds(second_interval)
    return "yes" if first_end == second_start or second_end == first_start else "no"


def resolve_overlap_minutes(first_interval, second_interval):
    first_start, first_end = _interval_bounds(first_interval)
    second_start, second_end = _interval_bounds(second_interval)
    overlap = min(first_end, second_end) - max(first_start, second_start)
    return str(max(0, int(overlap.total_seconds() // 60)))


_ROOM_CONFLICTS = {
    ("Ash", "2026-07-14"): ("A-104 and A-118 overlap at 09:20–09:40",),
    ("Birch", "2026-07-14"): (),
    ("Cedar", "2026-07-14"): (
        "A-136 and A-140 overlap at 11:00–11:15",
        "A-187 and A-193 overlap at 16:10–16:30",
    ),
    ("Ash", "2026-07-15"): (),
    ("Birch", "2026-07-15"): ("A-209 and A-211 overlap at 15:00–15:30",),
    ("Cedar", "2026-07-15"): (),
}


def room_conflicts_cases(rng, count):
    for _ in range(count):
        room, day = rng.choice(tuple(_ROOM_CONFLICTS))
        yield {"room_id": room, "date": day}


def resolve_room_conflicts(room_id, date):
    return "; ".join(_ROOM_CONFLICTS[room_id, date]) or "none"


def conflict_note_cases(rng, count):
    for case in cases(rng, count):
        entry = rng.choice(case["appointments"].split("; "))
        appointment, interval = entry.split("=")
        start, end = _interval_bounds(interval)
        overlap_start = start + timedelta(minutes=5)
        overlap_end = min(
            end, overlap_start + timedelta(minutes=rng.randrange(5, 26, 5))
        )
        summary = f"another reservation overlaps from {overlap_start:%H:%M} to {overlap_end:%H:%M}"
        yield {"appointment_id": appointment, "conflict_summary": summary}


def resolve_conflict_note(appointment_id, conflict_summary):
    return f"Please review appointment {appointment_id}: {conflict_summary}. The calendar has not been changed."


SCHEMA = Schema(
    id="schedule_appointment_overlap_flag",
    tools=(
        Tool(
            id="schedule_appointment_overlap_flag",
            names=(
                "flag_appointment",
                "mark_appointment",
                "flag_appointment_by_id",
                "record_flagged_appointment",
                "mark_selected_appointment",
                "acknowledge_appointment_flag",
                "report_flagged_appointment",
                "submit_appointment_flag",
                "identify_flagged_appointment",
                "flag_selected_appointment",
            ),
            descriptions=(
                "Flag the supplied appointment ID.",
                "Mark an appointment by ID.",
                "Acknowledge the appointment identifier supplied for flagging.",
                "Return the supplied appointment ID as flagged.",
                "Record a flag against the specified appointment identifier.",
                "Report the appointment selected for flagging by ID.",
                "Mark the provided appointment identifier.",
                "Identify the supplied appointment as the flagged one.",
                "Acknowledge a flag for the chosen appointment ID.",
                "Return an acknowledgement of the specified appointment flag.",
            ),
            parameters=(Parameter(names=("appointment", "appointment_id")),),
        ),
        Tool(
            id="estimate_overlap_minutes",
            names=("estimate_overlap_minutes",),
            descriptions=("Measure shared minutes for two supplied intervals.",),
            parameters=(
                Parameter(("first_interval",)),
                Parameter(("second_interval",)),
            ),
        ),
        Tool(
            id="list_conflicts_in_room",
            names=("list_conflicts_in_room",),
            descriptions=("List double bookings for one room on a specified date.",),
            parameters=(Parameter(("room_id",)), Parameter(("date",))),
        ),
        Tool(
            id="check_shared_endpoint",
            names=("check_shared_endpoint",),
            descriptions=(
                "Check if either interval starts exactly when the other ends.",
            ),
            parameters=(
                Parameter(("first_interval",)),
                Parameter(("second_interval",)),
            ),
        ),
        Tool(
            id="preview_calendar_conflict_note",
            names=("preview_calendar_conflict_note",),
            descriptions=("Render a draft note for a previously detected conflict.",),
            parameters=(
                Parameter(("appointment_id",)),
                Parameter(("conflict_summary",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="overlap",
            traces=(
                (
                    User(
                        (
                            "Flag the appointment overlapping {target} from {appointments}. Intervals are start-inclusive and end-exclusive; touching endpoints do not overlap. All times share a timezone.",
                            "For the interval {target}, flag the overlapping appointment: {appointments}. All times are in the same timezone and an endpoint touching another is not an overlap.",
                            "From {appointments}, flag the interval overlapping {target}; times share a timezone and touching endpoints do not overlap.",
                            "Identify and flag the appointment in {appointments} that overlaps {target}. Use one timezone and half-open intervals.",
                            "Compare {target} against {appointments} and flag the overlap; all times share a timezone, and touching endpoints are excluded.",
                            "Which appointment in {appointments} overlaps {target}? Flag it using same-timezone, start-inclusive end-exclusive intervals.",
                            "Flag the overlapping entry in {appointments} for {target}; same timezone, no overlap at merely touching endpoints.",
                            "Using half-open intervals in the same timezone, flag the appointment overlapping {target} among {appointments}.",
                            "For {target}, find and flag the overlap in {appointments}; endpoint contact alone is not overlap and times share a timezone.",
                            "Consider {appointments} against {target}. Flag the overlapping appointment, with shared timezone and exclusive ends.",
                            "Flag the appointment sharing actual time with {target}: {appointments}. All times use one timezone; touching endpoints do not overlap.",
                            "Select and flag the overlapping appointment from {appointments} for {target}, treating all intervals as half-open and same-timezone.",
                        )
                    ),
                    Call("schedule_appointment_overlap_flag"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="shared_endpoint",
            traces=(
                (
                    User(
                        (
                            "The two appointments are {first_interval} and {second_interval}. Are they back-to-back, with one starting exactly as the other ends?",
                            "Does the end of either local interval coincide with the start of the other? Intervals: {first_interval}; {second_interval}.",
                        )
                    ),
                    Call("check_shared_endpoint"),
                    Assistant(
                        (
                            "Back-to-back: {result}.",
                            "Do they share an end-to-start boundary? {result}.",
                        )
                    ),
                ),
            ),
            cases=interval_pair_cases,
        ),
        Task(
            id="overlap_minutes",
            traces=(
                (
                    User(
                        (
                            "How many minutes are shared by {first_interval} and {second_interval}? Count touching endpoints as zero minutes.",
                            "Measure the duration when both appointments are running at once. They run {first_interval} and {second_interval}.",
                        )
                    ),
                    Call("estimate_overlap_minutes"),
                    Assistant(
                        (
                            "Overlap: {result} minutes.",
                            "The appointments run concurrently for {result} minutes.",
                        )
                    ),
                ),
            ),
            cases=interval_pair_cases,
        ),
        Task(
            id="room_conflicts",
            traces=(
                (
                    User(
                        (
                            "What double bookings does the sample calendar list for room {room_id} on {date}?",
                            "Check {room_id} on {date} and show any overlapping reservations in the sample room schedule.",
                        )
                    ),
                    Call("list_conflicts_in_room"),
                    Assistant(
                        (
                            "Recorded double bookings: {result}.",
                            "Conflicts in the room calendar: {result}.",
                        )
                    ),
                ),
            ),
            cases=room_conflicts_cases,
        ),
        Task(
            id="conflict_note",
            traces=(
                (
                    User(
                        (
                            "Draft an unsent note about this known conflict for {appointment_id}: {conflict_summary}. Leave the calendar unchanged.",
                            "Show a draft asking the calendar owner to review {appointment_id} because {conflict_summary}. Do not send it or change the booking.",
                        )
                    ),
                    Call("preview_calendar_conflict_note"),
                    Assistant(("Draft note: {result}", "Unsent wording: {result}")),
                ),
            ),
            cases=conflict_note_cases,
        ),
    ),
)


SIMULATIONS = {
    "schedule_appointment_overlap_flag": (prepare, resolve),
    "check_shared_endpoint": (direct_case, resolve_shared_endpoint),
    "estimate_overlap_minutes": (direct_case, resolve_overlap_minutes),
    "list_conflicts_in_room": (direct_case, resolve_room_conflicts),
    "preview_calendar_conflict_note": (direct_case, resolve_conflict_note),
}
