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
        now = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 24 * 60))
        ids = rng.sample(range(100, 1000), 3)
        offsets = [rng.choice((-1440, -60, -1)), 0, rng.choice((1, 60, 1440))]
        rng.shuffle(offsets)
        tickets = "; ".join(
            f"T-{ticket}={(now + timedelta(minutes=offset)).isoformat(timespec='minutes')}"
            for ticket, offset in zip(ids, offsets)
        )
        yield {"tickets": tickets, "current": now.isoformat(timespec="minutes")}


def prepare(*, task_id, case):
    current = datetime.fromisoformat(case["current"])
    entries = [entry.strip().split("=") for entry in case["tickets"].split(";")]
    ticket = next(
        ticket for ticket, due in entries if datetime.fromisoformat(due) < current
    )
    return Decision(fields=case, arguments={"ticket": ticket})


def resolve(ticket):
    return f"Selected overdue ticket: {ticket}"


def deadline_export_cases(rng, count):
    for index in range(count):
        now = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 1440))
        ids = rng.sample(range(100, 1000), 4)
        future_count = index % 4
        offsets = [0, *rng.sample(range(1, 2881), future_count)]
        offsets.extend(rng.choice((0, -1, -60, -1440)) for _ in range(4 - len(offsets)))
        rng.shuffle(offsets)
        tickets = "; ".join(
            f"T-{ticket}={(now + timedelta(minutes=offset)).isoformat(timespec='minutes')}"
            for ticket, offset in zip(ids, offsets)
        )
        yield {"tickets": tickets, "current": now.isoformat(timespec="minutes")}


def time_remaining_cases(rng, count):
    for index in range(count):
        now = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 1440))
        offset = (-1, 0, 1)[index % 3] * rng.randrange(1, 2881)
        yield {
            "current": now.isoformat(timespec="minutes"),
            "due": (now + timedelta(minutes=offset)).isoformat(timespec="minutes"),
        }


def deadline_review_cases(rng, count):
    for _ in range(count):
        due = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 1440))
        yield {
            "ticket": f"T-{rng.randrange(100, 1000)}",
            "due": due.isoformat(timespec="minutes"),
        }


def deadline_entries(tickets):
    for entry in tickets.split(";"):
        ticket, due = entry.strip().split("=")
        yield ticket, datetime.fromisoformat(due)


def resolve_upcoming_deadlines(current, tickets):
    now = datetime.fromisoformat(current)
    return (
        "; ".join(
            f"{ticket}={due.isoformat(timespec='minutes')}"
            for ticket, due in deadline_entries(tickets)
            if due > now
        )
        or "none"
    )


def resolve_due_now(current, tickets):
    now = datetime.fromisoformat(current)
    return str(sum(due == now for _, due in deadline_entries(tickets)))


def resolve_time_remaining(current, due):
    delta = datetime.fromisoformat(due) - datetime.fromisoformat(current)
    return f"{int(delta.total_seconds() // 60)} minutes"


def resolve_deadline_review(ticket, due):
    stamp = datetime.fromisoformat(due).isoformat(timespec="minutes")
    return f"{ticket}: deadline {stamp} marked reviewed"


SCHEMA = Schema(
    id="support_ticket_overdue_at_time",
    tools=(
        Tool(
            id="support_ticket_overdue_at_time",
            names=(
                "select_overdue_ticket",
                "report_overdue_ticket",
                "return_overdue_ticket",
                "record_overdue_ticket",
                "submit_overdue_ticket",
                "provide_overdue_ticket",
                "identify_overdue_ticket",
                "confirm_overdue_ticket",
                "acknowledge_overdue_ticket",
                "report_overdue_ticket_id",
            ),
            descriptions=(
                "Report the selected overdue ticket ID.",
                "Return the ID selected as overdue.",
                "Record the ticket selected as overdue.",
                "Submit the selected overdue ticket ID.",
                "Provide the overdue ticket identifier.",
                "Confirm the ticket selected as overdue.",
                "Acknowledge the overdue ticket selection.",
                "Report which ticket was selected as overdue.",
                "Return the supplied overdue ticket ID.",
                "Identify the selected overdue ticket.",
            ),
            parameters=(Parameter(names=("ticket", "ticket_id", "selected_ticket")),),
        ),
        Tool(
            id="count_tickets_due_now",
            names=("count_tickets_due_now",),
            descriptions=(
                "Count tickets with a deadline exactly equal to the supplied time.",
            ),
            parameters=(Parameter(("current",)), Parameter(("tickets",))),
        ),
        Tool(
            id="calculate_ticket_time_remaining",
            names=("calculate_ticket_time_remaining",),
            descriptions=("Calculate remaining minutes for one specified due time.",),
            parameters=(Parameter(("current",)), Parameter(("due",))),
        ),
        Tool(
            id="list_upcoming_ticket_deadlines",
            names=("list_upcoming_ticket_deadlines",),
            descriptions=("Return ticket deadlines later than a supplied time.",),
            parameters=(Parameter(("current",)), Parameter(("tickets",))),
        ),
        Tool(
            id="mark_ticket_deadline_reviewed",
            names=("mark_ticket_deadline_reviewed",),
            descriptions=(
                "Mark a ticket deadline as reviewed without selecting overdue work.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("due",))),
        ),
    ),
    tasks=(
        Task(
            id="overdue",
            traces=(
                (
                    User(
                        (
                            "At {current}, select the overdue ticket from these ID=due time entries: {tickets}. All times use the same timezone; overdue means strictly before the current time.",
                            "Select the one overdue ticket at {current}: {tickets}. Each entry is ID=due time, all times share a timezone, and a ticket due exactly now is not overdue.",
                            "Which ticket in {tickets} is overdue at {current}? Entries are ID=due time in the same timezone; only times strictly before now count.",
                            "At {current}, find the overdue ticket in {tickets}. Each entry is ID=due time, all times share a timezone, and a due time equal to now is not overdue.",
                            "From {tickets}, select the ticket due strictly before {current}. Entries are ID=due time and all times use the same timezone.",
                            "Identify the overdue ticket at {current} using {tickets}, formatted ID=due time. All times are in one timezone, and overdue excludes due exactly now.",
                            "Which ID is overdue at {current} in {tickets}? The entries are ID=due time, times share a timezone, and due must be strictly earlier than now.",
                            "Select the ticket whose due time is strictly before {current} from {tickets}; entries are ID=due time and all times use the same timezone.",
                            "Given the ID=due time entries {tickets}, select the overdue ticket at {current}. Same timezone throughout; a ticket due exactly now is not overdue.",
                            "Find the overdue ticket from {tickets} at {current}; all times share a timezone, entries are ID=due time, and only strictly earlier due times qualify.",
                            "At time {current}, choose the ticket overdue in {tickets}. Each entry is ID=due time in the same timezone, and overdue means due strictly before now.",
                            "Use {current} and the ID=due time entries {tickets} to select the overdue ticket. Times share a timezone; equality with the current time is not overdue.",
                        )
                    ),
                    Call("support_ticket_overdue_at_time"),
                    Assistant(("{result}.", "The selection is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="list_upcoming_ticket_deadlines",
            traces=(
                (
                    User(
                        (
                            "At {current}, which ticket deadlines are still ahead in {tickets} (ID=deadline)? Give each matching ID and timestamp, excluding deadlines exactly now. All times share a timezone.",
                            "From {tickets}, list the ID and deadline for every ticket due strictly after {current}, in input order. The times are in the same timezone.",
                        )
                    ),
                    Call("list_upcoming_ticket_deadlines"),
                    Assistant(
                        ("Upcoming deadlines: {result}.", "Still ahead: {result}.")
                    ),
                ),
            ),
            cases=deadline_export_cases,
        ),
        Task(
            id="count_tickets_due_now",
            traces=(
                (
                    User(
                        (
                            "At {current}, how many tickets in {tickets} have a due time equal to the current time? All timestamps use the same timezone.",
                            "Count the tickets due exactly at {current} in these ID=deadline pairs: {tickets}. Exclude earlier and later times.",
                        )
                    ),
                    Call("count_tickets_due_now"),
                    Assistant(
                        (
                            "Tickets due at that instant: {result}.",
                            "The exact-match count is {result}.",
                        )
                    ),
                ),
            ),
            cases=deadline_export_cases,
        ),
        Task(
            id="calculate_ticket_time_remaining",
            traces=(
                (
                    User(
                        (
                            "It is {current} and a ticket is due at {due}, both in the same timezone. How many minutes remain? Return a negative number if overdue.",
                            "Give the signed difference in minutes from {current} to the deadline at {due}.",
                        )
                    ),
                    Call("calculate_ticket_time_remaining"),
                    Assistant(
                        (
                            "Time remaining: {result}.",
                            "The signed time to the deadline is {result}.",
                        )
                    ),
                ),
            ),
            cases=time_remaining_cases,
        ),
        Task(
            id="mark_ticket_deadline_reviewed",
            traces=(
                (
                    User(
                        (
                            "Mark the deadline of {due} on ticket {ticket} as reviewed; do not change the deadline.",
                            "I checked the {due} due time for {ticket}. Record the review without picking any work to prioritize.",
                        )
                    ),
                    Call("mark_ticket_deadline_reviewed"),
                    Assistant(("{result}.", "Review record: {result}.")),
                ),
            ),
            cases=deadline_review_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_ticket_overdue_at_time": (prepare, resolve),
    "list_upcoming_ticket_deadlines": (direct_case, resolve_upcoming_deadlines),
    "count_tickets_due_now": (direct_case, resolve_due_now),
    "calculate_ticket_time_remaining": (direct_case, resolve_time_remaining),
    "mark_ticket_deadline_reviewed": (direct_case, resolve_deadline_review),
}
