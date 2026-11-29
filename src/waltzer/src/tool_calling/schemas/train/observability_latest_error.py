from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        ids = rng.sample(("E101", "E102", "E103", "E104", "E105", "E106"), 3)
        minutes = rng.sample(range(60), 3)
        rows = list(zip(ids, minutes))
        yield {
            "rows": rows,
            "events": "; ".join(
                f"{event} at 14:{minute:02d} UTC" for event, minute in rows
            ),
        }


def prepare(*, task_id, case):
    event = max(case["rows"], key=lambda row: row[1])[0]
    return Decision(fields=case, arguments={"event": event})


def resolve(event):
    return f"Inspected event: {event}."


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


EVENT_TITLES = {
    "E101": "Gateway request timed out",
    "E102": "Invalid search query",
    "E103": "Worker queue full",
    "E104": "Billing callback rejected",
    "E105": "Expired session token",
    "E106": "Search index unavailable",
}
GROUP_FIRST_SEEN = {
    "G-10": "2026-02-08 09:12 UTC",
    "G-12": "2026-02-09 18:00 UTC",
    "G-18": "2026-03-04 14:38 UTC",
    "G-27": "2026-04-19 08:25 UTC",
}


def time_cases(rng, count):
    for case in cases(rng, count):
        yield {"event_times": case["events"]}


def cutoff_cases(rng, count):
    for case in cases(rng, count):
        cutoff = rng.choice(
            [rng.randrange(60), *(minute for _, minute in case["rows"])]
        )
        yield {"event_times": case["events"], "cutoff_time": f"14:{cutoff:02d}"}


def parse_event_times(event_times):
    return [row.split()[2] for row in event_times.split("; ")]


def resolve_cutoff(event_times, cutoff_time):
    return str(sum(time > cutoff_time for time in parse_event_times(event_times)))


def resolve_time_order(event_times):
    return ", ".join(sorted(parse_event_times(event_times)))


def title_cases(rng, count):
    for _ in range(count):
        yield {"event_id": rng.choice(tuple(EVENT_TITLES))}


def resolve_title(event_id):
    return EVENT_TITLES[event_id]


def group_cases(rng, count):
    for _ in range(count):
        yield {"group_id": rng.choice(tuple(GROUP_FIRST_SEEN))}


def resolve_group(group_id):
    return GROUP_FIRST_SEEN[group_id]


SCHEMA = Schema(
    id="observability_latest_error",
    tools=(
        Tool(
            id="observability_latest_error",
            names=(
                "inspect_error_event",
                "open_error_event",
                "inspect_event_by_id",
                "open_error_by_id",
                "inspect_selected_error",
                "open_selected_error_event",
                "record_error_event_inspection",
                "view_error_event",
                "inspect_specified_error_event",
                "open_event_by_id",
            ),
            descriptions=(
                "Inspect an error event by ID.",
                "Open the specified error event.",
                "Inspect the selected error event using its ID.",
                "Open the error event identified by the given ID.",
                "Record inspection of the specified error event.",
                "View the selected error event by ID.",
                "Open the selected error for inspection.",
                "Inspect the error associated with the provided event ID.",
                "Record the specified event as inspected.",
                "Open the given error event using its ID.",
            ),
            parameters=(Parameter(names=("event", "event_id")),),
        ),
        Tool(
            id="order_error_times_ascending",
            names=("order_error_times_ascending",),
            descriptions=(
                "Return error times in ascending order without opening any event.",
            ),
            parameters=(Parameter(("event_times",)),),
        ),
        Tool(
            id="read_error_event_title",
            names=("read_error_event_title",),
            descriptions=("Return only the short display title for an event ID.",),
            parameters=(Parameter(("event_id",)),),
        ),
        Tool(
            id="count_errors_after_time",
            names=("count_errors_after_time",),
            descriptions=("Count errors logged after a supplied clock time.",),
            parameters=(Parameter(("event_times",)), Parameter(("cutoff_time",))),
        ),
        Tool(
            id="get_error_group_first_seen",
            names=("get_error_group_first_seen",),
            descriptions=("Read the first observed timestamp for an error group.",),
            parameters=(Parameter(("group_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="latest",
            traces=(
                (
                    User(
                        (
                            "Inspect the latest error event. All times are on the same day: {events}.",
                            "Open the most recent error by time, all on the same day: {events}.",
                            "These errors all occurred on the same day: {events}. Inspect the one with the latest timestamp.",
                            "Which error happened most recently? Open its event; all timestamps are from the same day: {events}.",
                            "Please inspect the last error chronologically, assuming the same date for each: {events}.",
                            "From {events}, open the newest error event. Every time is on the same day.",
                            "Find and inspect the error with the latest time among these same-day events: {events}.",
                            "Could you open the most recent event? The times all refer to one day: {events}.",
                            "On the same day we recorded {events}. Inspect the error that occurred last.",
                            "Review the latest of these errors, whose times are all from the same day: {events}.",
                            "Select the error with the greatest timestamp and open it; each timestamp is on the same day: {events}.",
                            "Inspect whichever error occurred most recently in this same-day list: {events}.",
                        )
                    ),
                    Call("observability_latest_error"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="cutoff",
            traces=(
                (
                    User(
                        (
                            "Same-day UTC events: {event_times}. How many occurred strictly after {cutoff_time}? Do not open the events.",
                            "From {event_times}, count the errors later than {cutoff_time} UTC. Do not count any at that exact time.",
                        )
                    ),
                    Call("count_errors_after_time"),
                    Assistant(
                        ("{result} events.", "The count after the cutoff is {result}.")
                    ),
                ),
            ),
            cases=cutoff_cases,
        ),
        Task(
            id="time_order",
            traces=(
                (
                    User(
                        (
                            "Put these same-day UTC error times in chronological order, earliest first: {event_times}. Give only the times.",
                            "What are the timestamps in ascending order for {event_times}? Leave the records unopened.",
                        )
                    ),
                    Call("order_error_times_ascending"),
                    Assistant(("Times in UTC: {result}.",)),
                ),
            ),
            cases=time_cases,
        ),
        Task(
            id="title",
            traces=(
                (
                    User(
                        (
                            "What display title is assigned to the example error event {event_id}?",
                            "Read only the short heading for event {event_id}; I do not need the event details.",
                        )
                    ),
                    Call("read_error_event_title"),
                    Assistant(("Event title: {result}.",)),
                ),
            ),
            cases=title_cases,
        ),
        Task(
            id="group",
            traces=(
                (
                    User(
                        (
                            "When was sample error group {group_id} first observed?",
                            "Give the earliest recorded timestamp for error group {group_id}, not its latest event.",
                        )
                    ),
                    Call("get_error_group_first_seen"),
                    Assistant(("First observed: {result}.",)),
                ),
            ),
            cases=group_cases,
        ),
    ),
)


SIMULATIONS = {
    "observability_latest_error": (prepare, resolve),
    "count_errors_after_time": (prepare_case, resolve_cutoff),
    "order_error_times_ascending": (prepare_case, resolve_time_order),
    "read_error_event_title": (prepare_case, resolve_title),
    "get_error_group_first_seen": (prepare_case, resolve_group),
}
