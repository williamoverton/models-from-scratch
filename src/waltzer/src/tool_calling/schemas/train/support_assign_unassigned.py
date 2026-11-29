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
        ids = rng.sample(range(100, 1000), 3)
        statuses = [
            "unassigned",
            "assigned to Accounts",
            "assigned to Technical Support",
        ]
        entries = list(zip(ids, statuses))
        rng.shuffle(entries)
        yield {
            "tickets": "; ".join(f"T-{ident}: {status}" for ident, status in entries)
        }


def prepare(*, task_id, case):
    entries = [entry.split(": ") for entry in case["tickets"].split("; ")]
    ticket = next(ident for ident, status in entries if status == "unassigned")
    return Decision(fields=case, arguments={"ticket": ticket})


def resolve(ticket):
    return f"Assigned {ticket} to Billing"


_ASSIGNMENTS = {
    "T-140": "Billing",
    "T-287": "Accounts",
    "T-354": "Technical Support",
    "T-491": "unassigned",
}
_BILLING_CAPACITY = {
    "2026-08-03": 8,
    "2026-08-04": 0,
    "2026-08-05": 12,
    "2026-08-06": 3,
}


def ticket_assignment_list_cases(rng, count):
    for index in range(count):
        ids = rng.sample(range(100, 1000), 4)
        statuses = ["unassigned"] * (index % 4)
        statuses += [
            f"assigned to {rng.choice(('Accounts', 'Billing', 'Technical Support'))}"
            for _ in range(4 - len(statuses))
        ]
        rng.shuffle(statuses)
        yield {
            "tickets": "; ".join(
                f"T-{ident}: {status}" for ident, status in zip(ids, statuses)
            )
        }


def billing_watch_cases(rng, count):
    for _ in range(count):
        yield {"ticket": rng.choice(tuple(_ASSIGNMENTS))}


def billing_capacity_cases(rng, count):
    for _ in range(count):
        yield {"queue_date": rng.choice(tuple(_BILLING_CAPACITY))}


def verify_assignment_cases(rng, count):
    for index in range(count):
        ticket = rng.choice(
            tuple(_ASSIGNMENTS)[:3] if index % 3 == 0 else tuple(_ASSIGNMENTS)
        )
        team = (
            _ASSIGNMENTS[ticket]
            if index % 3 == 0
            else rng.choice(("Billing", "Accounts", "Technical Support"))
        )
        yield {"ticket": ticket, "team": team}


def resolve_unassigned_ids(tickets):
    entries = (entry.split(": ", 1) for entry in tickets.split("; "))
    return (
        ", ".join(ticket for ticket, status in entries if status == "unassigned")
        or "none"
    )


def resolve_billing_watch(ticket):
    return f"Billing watch added to {ticket}; assignment unchanged"


def resolve_billing_capacity(queue_date):
    return f"{_BILLING_CAPACITY[queue_date]} tickets"


def resolve_assignment_check(ticket, team):
    if _ASSIGNMENTS[ticket] == team:
        return f"yes, {ticket} is assigned to {team}"
    return f"no, {ticket} is not assigned to {team}"


SCHEMA = Schema(
    id="support_assign_unassigned_to_billing",
    tools=(
        Tool(
            id="support_assign_unassigned_to_billing",
            names=(
                "assign_ticket_to_billing",
                "route_ticket_to_billing",
                "send_ticket_to_billing",
                "assign_billing_ticket",
                "direct_ticket_to_billing",
                "allocate_ticket_to_billing",
                "transfer_ticket_to_billing",
                "place_ticket_with_billing",
                "submit_ticket_to_billing",
                "set_ticket_billing_assignment",
            ),
            descriptions=(
                "Assign the supplied ticket ID to Billing.",
                "Route a ticket to the Billing team.",
                "Send the selected ticket to Billing.",
                "Allocate the supplied ticket to Billing.",
                "Direct the ticket to the Billing team.",
                "Assign the specified ticket to Billing.",
                "Place the ticket with Billing.",
                "Set the ticket assignment to Billing.",
                "Route the supplied ticket ID to Billing.",
                "Assign a support ticket to the Billing team.",
            ),
            parameters=(Parameter(names=("ticket", "ticket_id")),),
        ),
        Tool(
            id="list_unassigned_ticket_ids",
            names=("list_unassigned_ticket_ids",),
            descriptions=(
                "List unassigned ticket identifiers without assigning them.",
            ),
            parameters=(Parameter(("tickets",)),),
        ),
        Tool(
            id="record_billing_interest",
            names=("record_billing_interest",),
            descriptions=(
                "Add a Billing watch label to a ticket without transferring ownership.",
            ),
            parameters=(Parameter(("ticket",)),),
        ),
        Tool(
            id="preview_billing_queue_capacity",
            names=("preview_billing_queue_capacity",),
            descriptions=(
                "Return how many tickets the Billing team can currently accept.",
            ),
            parameters=(Parameter(("queue_date",)),),
        ),
        Tool(
            id="verify_ticket_assignment",
            names=("verify_ticket_assignment",),
            descriptions=(
                "Confirm whether a ticket is already assigned to the specified team.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("team",))),
        ),
    ),
    tasks=(
        Task(
            id="assign",
            traces=(
                (
                    User(
                        (
                            "Assign the unassigned ticket to Billing: {tickets}.",
                            "From {tickets}, route the ticket without an assigned team to Billing.",
                            "Which ticket in {tickets} has no assigned team? Assign it to Billing.",
                            "Send the unassigned ticket from {tickets} to the Billing team.",
                            "Review {tickets} and assign the ticket with no team to Billing.",
                            "Among {tickets}, find the ticket lacking an assignment and route it to Billing.",
                            "Please assign the ticket without an assigned team in {tickets} to Billing.",
                            "Use {tickets} to identify the unassigned ticket, then send it to Billing.",
                            "Billing should receive the unassigned ticket in this list: {tickets}. Assign it.",
                            "For {tickets}, route the ticket that has no assigned team to Billing.",
                            "Find the unassigned entry in {tickets} and assign its ticket to Billing.",
                            "Assign Billing to the ticket with no team in {tickets}.",
                        )
                    ),
                    Call("support_assign_unassigned_to_billing"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="list_unassigned_ticket_ids",
            traces=(
                (
                    User(
                        (
                            "Which tickets in {tickets} lack an assigned team? List their IDs in input order without assigning them.",
                            "From this assignment export, {tickets}, give every ID with no owner, or say none. Leave assignments unchanged.",
                        )
                    ),
                    Call("list_unassigned_ticket_ids"),
                    Assistant(
                        (
                            "Unassigned tickets: {result}.",
                            "IDs with no assigned team: {result}.",
                        )
                    ),
                ),
            ),
            cases=ticket_assignment_list_cases,
        ),
        Task(
            id="record_billing_interest",
            traces=(
                (
                    User(
                        (
                            "Add a Billing watch label to {ticket} but leave its assignment unchanged.",
                            "Mark {ticket} for Billing to follow without giving Billing ownership.",
                        )
                    ),
                    Call("record_billing_interest"),
                    Assistant(("{result}.", "Watch record: {result}.")),
                ),
            ),
            cases=billing_watch_cases,
        ),
        Task(
            id="preview_billing_queue_capacity",
            traces=(
                (
                    User(
                        (
                            "How many more tickets can the sample Billing queue accept on {queue_date}?",
                            "Check the remaining intake capacity for Billing on {queue_date}; do not route any tickets.",
                        )
                    ),
                    Call("preview_billing_queue_capacity"),
                    Assistant(
                        (
                            "Available capacity: {result}.",
                            "Billing can take {result} on that date.",
                        )
                    ),
                ),
            ),
            cases=billing_capacity_cases,
        ),
        Task(
            id="verify_ticket_assignment",
            traces=(
                (
                    User(
                        (
                            "Is sample ticket {ticket} already owned by {team}? Leave the assignment as it is.",
                            "Confirm whether {team} is the existing assignee on {ticket} in the sample queue.",
                        )
                    ),
                    Call("verify_ticket_assignment"),
                    Assistant(("{result}.", "Assignment check: {result}.")),
                ),
            ),
            cases=verify_assignment_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_assign_unassigned_to_billing": (prepare, resolve),
    "list_unassigned_ticket_ids": (direct_case, resolve_unassigned_ids),
    "record_billing_interest": (direct_case, resolve_billing_watch),
    "preview_billing_queue_capacity": (direct_case, resolve_billing_capacity),
    "verify_ticket_assignment": (direct_case, resolve_assignment_check),
}
