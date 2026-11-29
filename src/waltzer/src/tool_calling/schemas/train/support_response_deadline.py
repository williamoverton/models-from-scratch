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
        received = datetime(2026, 1, 1) + timedelta(
            minutes=rng.randrange(365 * 24 * 60)
        )
        yield {
            "received": received.isoformat(timespec="minutes"),
            "allowance": str(rng.randrange(1, 2881)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(received, allowance):
    deadline = datetime.fromisoformat(received) + timedelta(minutes=int(allowance))
    return f"Response deadline: {deadline.isoformat(timespec='minutes')}."


_RESPONSE_POLICIES = {"Starter": 480, "Plus": 240, "Priority": 90, "Dedicated": 30}


def business_reply_cases(rng, count):
    for index in range(count):
        friday = datetime(2026, 1, 2) + timedelta(weeks=rng.randrange(48))
        opening, closing = rng.choice(((8, 16), (9, 17), (10, 18)))
        if index % 4 == 0:
            received = friday + timedelta(hours=closing, minutes=-30)
            allowance = rng.randrange(31, 241)
        else:
            received = friday + timedelta(
                days=rng.randrange(7), minutes=rng.randrange(1440)
            )
            allowance = rng.randrange(1, 961)
        yield {
            "received": received.isoformat(timespec="minutes"),
            "allowance": str(allowance),
            "calendar": f"Mon–Fri {opening:02d}:00–{closing:02d}:00 (no holidays)",
        }


def allowance_hours_cases(rng, count):
    for _ in range(count):
        yield {"allowance": str(rng.randrange(1, 2881))}


def reply_elapsed_cases(rng, count):
    for case in cases(rng, count):
        received = datetime.fromisoformat(case["received"])
        replied = received + timedelta(minutes=int(case["allowance"]))
        yield {
            "received": case["received"],
            "replied": replied.isoformat(timespec="minutes"),
        }


def response_policy_cases(rng, count):
    for _ in range(count):
        yield {"service_tier": rng.choice(tuple(_RESPONSE_POLICIES))}


def resolve_business_deadline(received, allowance, calendar):
    start, end = calendar.split()[1].split("–")
    start_hour, start_minute = map(int, start.split(":"))
    end_hour, end_minute = map(int, end.split(":"))
    cursor = datetime.fromisoformat(received)
    remaining = int(allowance)
    while True:
        opening = cursor.replace(hour=start_hour, minute=start_minute)
        closing = cursor.replace(hour=end_hour, minute=end_minute)
        if cursor.weekday() < 5 and cursor < closing:
            cursor = max(cursor, opening)
            available = int((closing - cursor).total_seconds() // 60)
            if remaining <= available:
                return (cursor + timedelta(minutes=remaining)).isoformat(
                    timespec="minutes"
                )
            remaining -= available
        cursor = opening + timedelta(days=1)


def resolve_allowance_hours(allowance):
    hours, minutes = divmod(int(allowance), 60)
    return f"{hours} h {minutes} min"


def resolve_reply_elapsed(received, replied):
    elapsed = datetime.fromisoformat(replied) - datetime.fromisoformat(received)
    return f"{int(elapsed.total_seconds() // 60)} minutes"


def resolve_response_policy(service_tier):
    return f"{_RESPONSE_POLICIES[service_tier]} minutes"


SCHEMA = Schema(
    id="support_response_deadline_from_allowance",
    tools=(
        Tool(
            id="support_response_deadline_from_allowance",
            names=(
                "calculate_response_deadline",
                "add_response_allowance",
                "compute_response_deadline",
                "find_response_deadline",
                "derive_response_deadline",
                "determine_response_deadline",
                "get_response_deadline",
                "calculate_ticket_response_deadline",
                "compute_allowance_deadline",
                "add_minutes_for_response",
            ),
            descriptions=(
                "Add the allowance in elapsed minutes to the received timestamp.",
                "Calculate a response deadline from a timestamp and minute allowance.",
                "Compute the response deadline by adding elapsed minutes.",
                "Find the deadline from the received time and minute allowance.",
                "Derive the response deadline from the supplied timestamp and allowance.",
                "Determine when a response is due by adding the allowance.",
                "Get the response deadline after the specified elapsed minutes.",
                "Calculate the ticket response deadline in the timestamp timezone.",
                "Add the minute allowance to the receipt time.",
                "Compute the response due time from receipt and allowance.",
            ),
            parameters=(
                Parameter(names=("received", "received_at")),
                Parameter(names=("allowance", "allowance_minutes")),
            ),
        ),
        Tool(
            id="calculate_business_reply_due",
            names=("calculate_business_reply_due",),
            descriptions=(
                "Find the response deadline by counting only working minutes on a business calendar.",
            ),
            parameters=(
                Parameter(("received",)),
                Parameter(("allowance",)),
                Parameter(("calendar",)),
            ),
        ),
        Tool(
            id="format_allowance_in_hours",
            names=("format_allowance_in_hours",),
            descriptions=(
                "Express the response allowance as hours and minutes without applying it to a timestamp.",
            ),
            parameters=(Parameter(("allowance",)),),
        ),
        Tool(
            id="measure_reply_elapsed_time",
            names=("measure_reply_elapsed_time",),
            descriptions=(
                "Calculate the elapsed minutes between ticket receipt and a recorded reply.",
            ),
            parameters=(Parameter(("received",)), Parameter(("replied",))),
        ),
        Tool(
            id="lookup_response_policy",
            names=("lookup_response_policy",),
            descriptions=(
                "Read the standing first-response allowance for a service tier.",
            ),
            parameters=(Parameter(("service_tier",)),),
        ),
    ),
    tasks=(
        Task(
            id="deadline",
            traces=(
                (
                    User(
                        (
                            "A ticket arrived at {received}. The response allowance is {allowance} elapsed minutes. What is the deadline in the same timezone?",
                            "Add {allowance} elapsed minutes to the received timestamp {received} to find the response deadline in that timezone.",
                            "Calculate the response deadline in the same timezone for a ticket received at {received} with {allowance} elapsed minutes allowed.",
                            "A ticket arrives at {received}; it has {allowance} elapsed minutes for a response. Give the deadline in the received timestamp’s timezone.",
                            "What timestamp is {allowance} elapsed minutes after {received}? This is the ticket response deadline; retain the timezone.",
                            "Find the response deadline in the same timezone: received {received}, allowance {allowance} elapsed minutes.",
                            "For a ticket received at {received}, when is the deadline after {allowance} elapsed minutes? Use the same timezone.",
                            "The response window is {allowance} elapsed minutes starting at {received}. Calculate its deadline in that timezone.",
                            "Determine the deadline for responding to a ticket received {received} with an allowance of {allowance} elapsed minutes, in the same timezone.",
                            "Add the {allowance}-elapsed-minute response allowance to {received} and report the deadline in the same timezone.",
                            "At {received} a ticket arrives. When does its {allowance} elapsed-minute response allowance end, in that timezone?",
                            "Using the received time {received} and allowance {allowance} elapsed minutes, return the response deadline in the same timezone.",
                        )
                    ),
                    Call("support_response_deadline_from_allowance"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_business_reply_due",
            traces=(
                (
                    User(
                        (
                            "A ticket arrived at {received}. Count {allowance} working minutes on this calendar: {calendar}. Give the deadline in the same timezone.",
                            "What local timestamp marks the end of a {allowance}-working-minute response window starting at {received}? Use {calendar}.",
                        )
                    ),
                    Call("calculate_business_reply_due"),
                    Assistant(
                        (
                            "Business-time deadline: {result}.",
                            "The reply is due at {result}.",
                        )
                    ),
                ),
            ),
            cases=business_reply_cases,
        ),
        Task(
            id="format_allowance_in_hours",
            traces=(
                (
                    User(
                        (
                            "Rewrite a {allowance}-minute reply allowance as whole hours and remaining minutes, without calculating a deadline.",
                            "How many full hours and leftover minutes make up a response window of {allowance} minutes?",
                        )
                    ),
                    Call("format_allowance_in_hours"),
                    Assistant(("Reply allowance: {result}.", "That is {result}.")),
                ),
            ),
            cases=allowance_hours_cases,
        ),
        Task(
            id="measure_reply_elapsed_time",
            traces=(
                (
                    User(
                        (
                            "A ticket arrived at {received} and received a reply at {replied} in the same timezone. How many minutes elapsed?",
                            "Measure the time in elapsed minutes between receipt at {received} and the response at {replied}.",
                        )
                    ),
                    Call("measure_reply_elapsed_time"),
                    Assistant(
                        ("Elapsed reply time: {result}.", "The reply took {result}.")
                    ),
                ),
            ),
            cases=reply_elapsed_cases,
        ),
        Task(
            id="lookup_response_policy",
            traces=(
                (
                    User(
                        (
                            "What first-response allowance does the sample policy give the {service_tier} tier? Give minutes.",
                            "For a {service_tier} customer, look up the standing number of minutes allowed to make a first reply.",
                        )
                    ),
                    Call("lookup_response_policy"),
                    Assistant(
                        (
                            "First-response allowance: {result}.",
                            "The policy allows {result}.",
                        )
                    ),
                ),
            ),
            cases=response_policy_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_response_deadline_from_allowance": (prepare, resolve),
    "calculate_business_reply_due": (direct_case, resolve_business_deadline),
    "format_allowance_in_hours": (direct_case, resolve_allowance_hours),
    "measure_reply_elapsed_time": (direct_case, resolve_reply_elapsed),
    "lookup_response_policy": (direct_case, resolve_response_policy),
}
