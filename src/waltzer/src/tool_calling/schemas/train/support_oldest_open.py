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
        base = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(300 * 24 * 60))
        ids = rng.sample(range(100, 1000), 3)
        ages = sorted(rng.sample(range(1, 1000), 3))
        entries = [
            (ids[0], "closed", base - timedelta(minutes=ages[2])),
            (ids[1], "open", base - timedelta(minutes=ages[1])),
            (ids[2], "open", base - timedelta(minutes=ages[0])),
        ]
        rng.shuffle(entries)
        yield {
            "tickets": "; ".join(
                f"T-{ident} {status} {created.isoformat(timespec='minutes')}"
                for ident, status, created in entries
            )
        }


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["tickets"].split("; ")]
    ticket, _, _ = min(
        (entry for entry in entries if entry[1] == "open"),
        key=lambda entry: datetime.fromisoformat(entry[2]),
    )
    return Decision(fields=case, arguments={"ticket": ticket})


def resolve(ticket):
    return f"Flagged ticket: {ticket}"


_TICKET_UPDATES = {
    "T-128": "2026-04-06T11:45",
    "T-186": "2026-04-01T09:35",
    "T-237": "2026-04-04T16:15",
    "T-405": "2026-04-06T14:10",
    "T-580": "2026-04-02T12:00",
}


def open_age_cases(rng, count):
    for index in range(count):
        as_of = datetime(2026, 2, 1) + timedelta(minutes=rng.randrange(150 * 1440))
        ids = rng.sample(range(100, 1000), 4)
        open_count = 1 + index % 4
        records = []
        for number, ticket in enumerate(ids):
            stamp = (as_of - timedelta(minutes=rng.randrange(4000))).isoformat(
                timespec="minutes"
            )
            status = "open" if number < open_count else "closed"
            records.append(f"T-{ticket} {status} {stamp}")
        rng.shuffle(records)
        yield {
            "tickets": "; ".join(records),
            "as_of": as_of.isoformat(timespec="minutes"),
        }


def followup_cases(rng, count):
    for _ in range(count):
        day = (
            (datetime(2026, 4, 7) + timedelta(days=rng.randrange(45)))
            .date()
            .isoformat()
        )
        yield {"ticket": rng.choice(tuple(_TICKET_UPDATES)), "followup_date": day}


def latest_update_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(
            tuple(_TICKET_UPDATES), rng.randrange(1, len(_TICKET_UPDATES) + 1)
        )
        yield {"ticket_ids": ", ".join(ids)}


def resolve_earliest_creation(tickets):
    return min(
        datetime.fromisoformat(entry.split()[2]) for entry in tickets.split("; ")
    ).isoformat(timespec="minutes")


def resolve_open_ticket_median(tickets, as_of):
    reference = datetime.fromisoformat(as_of)
    ages = sorted(
        int((reference - datetime.fromisoformat(created)).total_seconds() // 60)
        for _, status, created in (entry.split() for entry in tickets.split("; "))
        if status == "open"
    )
    center = len(ages) // 2
    median = (ages[(len(ages) - 1) // 2] + ages[center]) / 2
    return f"{median:g} minutes"


def resolve_followup(ticket, followup_date):
    return f"{ticket} scheduled for follow-up on {datetime.fromisoformat(followup_date).date().isoformat()}"


def resolve_latest_updates(ticket_ids):
    return "; ".join(
        f"{ticket}: {_TICKET_UPDATES[ticket]}" for ticket in ticket_ids.split(", ")
    )


SCHEMA = Schema(
    id="support_flag_oldest_open_ticket",
    tools=(
        Tool(
            id="support_flag_oldest_open_ticket",
            names=(
                "flag_support_ticket",
                "mark_support_ticket",
                "flag_ticket_by_id",
                "mark_ticket_by_id",
                "flag_selected_ticket",
                "mark_selected_ticket",
                "report_flagged_ticket",
                "submit_ticket_flag",
                "record_flagged_ticket",
                "acknowledge_ticket_flag",
            ),
            descriptions=(
                "Flag the supplied ticket ID.",
                "Mark a support ticket by ID.",
                "Flag the selected support ticket.",
                "Mark the supplied ticket identifier.",
                "Record the ticket selected for flagging.",
                "Report the flagged support ticket.",
                "Submit a ticket ID to be flagged.",
                "Acknowledge the selected ticket flag.",
                "Flag a support ticket by its ID.",
                "Mark the selected ticket for attention.",
            ),
            parameters=(Parameter(names=("ticket", "ticket_id")),),
        ),
        Tool(
            id="get_earliest_ticket_creation",
            names=("get_earliest_ticket_creation",),
            descriptions=(
                "Return the earliest creation timestamp among all supplied tickets, regardless of status.",
            ),
            parameters=(Parameter(("tickets",)),),
        ),
        Tool(
            id="summarize_open_ticket_ages",
            names=("summarize_open_ticket_ages",),
            descriptions=(
                "Return the median age of open tickets rather than selecting a ticket.",
            ),
            parameters=(Parameter(("tickets",)), Parameter(("as_of",))),
        ),
        Tool(
            id="flag_ticket_for_followup",
            names=("flag_ticket_for_followup",),
            descriptions=(
                "Add a follow-up reminder for a ticket on a specified date.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("followup_date",))),
        ),
        Tool(
            id="list_recent_ticket_updates",
            names=("list_recent_ticket_updates",),
            descriptions=(
                "List the latest update timestamps for the specified tickets.",
            ),
            parameters=(Parameter(("ticket_ids",)),),
        ),
    ),
    tasks=(
        Task(
            id="oldest",
            traces=(
                (
                    User(
                        (
                            "Flag the oldest open ticket by creation time. Entries are ID, status, creation timestamp: {tickets}. All timestamps use the same timezone.",
                            "From {tickets}, flag the open ticket with the earliest creation timestamp; each entry is ID, status, creation time in the same timezone.",
                            "Which open ticket was created first? Flag it from {tickets}; entries give ID, status and creation timestamp, all in the same timezone.",
                            "Flag the earliest-created open ticket in {tickets}. Each entry lists ID, status, creation timestamp; all timestamps share a timezone.",
                            "Among {tickets}, select and flag the oldest open ticket by creation timestamp. Entries are ID, status, timestamp in the same timezone.",
                            "Review {tickets} and flag the open ticket with the earliest creation time. Entries contain ID, status and creation timestamp in one timezone.",
                            "Using the same-timezone entries {tickets} (ID, status, creation timestamp), flag the open ticket created earliest.",
                            "Find and flag the oldest open ticket in {tickets}, where each entry gives ID, status and creation time and all timestamps share a timezone.",
                            "Flag the open ticket with the minimum creation timestamp from {tickets}; entries are ID, status, creation timestamp and use the same timezone.",
                            "The entries {tickets} list ID, status and creation timestamp, all in one timezone. Flag the earliest-created open ticket.",
                            "Which ticket should be flagged as oldest open? Use creation timestamps in {tickets}, whose entries are ID, status, timestamp in the same timezone.",
                            "From the ID, status and creation timestamp entries {tickets}, flag the oldest open ticket. All timestamps are in the same timezone.",
                        )
                    ),
                    Call("support_flag_oldest_open_ticket"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_earliest_ticket_creation",
            traces=(
                (
                    User(
                        (
                            "What is the earliest creation timestamp in this export (ID, status, created): {tickets}? Include closed tickets.",
                            "From {tickets}, find when the first ticket was created. Compare all timestamps in the export regardless of status.",
                        )
                    ),
                    Call("get_earliest_ticket_creation"),
                    Assistant(
                        (
                            "Earliest creation: {result}.",
                            "The first creation timestamp is {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="summarize_open_ticket_ages",
            traces=(
                (
                    User(
                        (
                            "As of {as_of}, what is the median age in elapsed minutes of open tickets in {tickets}? Each entry is ID, status, and creation time in the same timezone.",
                            "For {tickets} (ID, status, created), report the median minutes since creation at {as_of}, excluding closed tickets. Average the middle two if needed.",
                        )
                    ),
                    Call("summarize_open_ticket_ages"),
                    Assistant(
                        (
                            "Median open-ticket age: {result}.",
                            "Half of the open-ticket ages are at or below {result}.",
                        )
                    ),
                ),
            ),
            cases=open_age_cases,
        ),
        Task(
            id="flag_ticket_for_followup",
            traces=(
                (
                    User(
                        (
                            "Set a follow-up reminder for {ticket} on {followup_date}. Do not change the ticket status.",
                            "Mark ticket {ticket} for a check-in on {followup_date}.",
                        )
                    ),
                    Call("flag_ticket_for_followup"),
                    Assistant(("{result}.", "Reminder created: {result}.")),
                ),
            ),
            cases=followup_cases,
        ),
        Task(
            id="list_recent_ticket_updates",
            traces=(
                (
                    User(
                        (
                            "List the latest recorded update for each of these sample tickets: {ticket_ids}. Give the timestamps in that order.",
                            "When were {ticket_ids} last updated? Return a timestamp for each ticket, not its creation date.",
                        )
                    ),
                    Call("list_recent_ticket_updates"),
                    Assistant(
                        (
                            "Latest updates: {result}.",
                            "The recorded update times are {result}.",
                        )
                    ),
                ),
            ),
            cases=latest_update_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_flag_oldest_open_ticket": (prepare, resolve),
    "get_earliest_ticket_creation": (direct_case, resolve_earliest_creation),
    "summarize_open_ticket_ages": (direct_case, resolve_open_ticket_median),
    "flag_ticket_for_followup": (direct_case, resolve_followup),
    "list_recent_ticket_updates": (direct_case, resolve_latest_updates),
}
