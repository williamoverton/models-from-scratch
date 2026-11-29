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


TEAMS = {
    "T-201": "Billing",
    "T-202": "Accounts",
    "T-203": "Technical Support",
    "T-204": "Fulfillment",
    "T-205": "Billing",
    "T-206": "Accounts",
    "T-207": "Technical Support",
    "T-208": "Fulfillment",
}


def cases(rng, count):
    for _ in range(count):
        yield {"ticket": rng.choice(tuple(TEAMS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(ticket):
    return f"{ticket}: {TEAMS[ticket]}"


_ASSIGNMENT_HISTORY = {
    "T-201": ("Casey Birch", "Accounts", ("Fulfillment",)),
    "T-202": ("Morgan Reed", "Service Desk", ("Billing", "Technical Support")),
    "T-203": ("Riley Lane", "Accounts", ("Billing", "Service Desk")),
    "T-204": ("Avery Cole", "Billing", ("Accounts",)),
    "T-205": ("Drew Finch", "Fulfillment", ()),
    "T-206": ("Jules Mercer", "Technical Support", ("Service Desk",)),
    "T-207": ("Quinn Avery", "Fulfillment", ("Accounts", "Service Desk")),
    "T-208": ("Sky Rowan", "Service Desk", ()),
}
_INTAKE_HOURS = {
    "Billing": "Mon–Fri 09:00–16:00",
    "Accounts": "Mon–Fri 08:00–17:00",
    "Technical Support": "Mon–Sat 07:00–19:00",
    "Fulfillment": "Tue–Sat 10:00–18:00",
    "Service Desk": "daily 08:00–20:00",
}


def intake_hours_cases(rng, count):
    for _ in range(count):
        yield {"team": rng.choice(tuple(_INTAKE_HOURS))}


def resolve_ticket_watchers(ticket):
    return ", ".join(_ASSIGNMENT_HISTORY[ticket][2]) or "none"


def resolve_ticket_reporter(ticket):
    return _ASSIGNMENT_HISTORY[ticket][0]


def resolve_team_intake(team):
    return _INTAKE_HOURS[team]


def resolve_previous_ticket_owner(ticket):
    return _ASSIGNMENT_HISTORY[ticket][1]


SCHEMA = Schema(
    id="support_assigned_team_lookup",
    tools=(
        Tool(
            id="support_assigned_team_lookup",
            names=(
                "get_ticket_team",
                "lookup_assignment",
                "find_ticket_team",
                "get_assigned_team",
                "lookup_ticket_team",
                "retrieve_ticket_assignment",
                "find_support_assignment",
                "get_support_ticket_team",
                "lookup_assigned_support_team",
                "read_ticket_team",
            ),
            descriptions=(
                "Look up the assigned team for a ticket in the sample support registry.",
                "Find the team assigned to a sample support ticket ID.",
                "Retrieve a sample ticket's assigned team.",
                "Get the team assignment for a sample ticket.",
                "Find a ticket's assigned support team in the sample registry.",
                "Read the sample support registry assignment by ticket ID.",
                "Return the team associated with a sample ticket.",
                "Look up a sample support ticket's team.",
                "Identify the assigned team for a sample ticket ID.",
                "Get a ticket's team from the sample support registry.",
            ),
            parameters=(Parameter(names=("ticket", "ticket_id", "case_number")),),
        ),
        Tool(
            id="find_ticket_reporter",
            names=("find_ticket_reporter",),
            descriptions=("Return the person who originally submitted a ticket.",),
            parameters=(Parameter(("ticket",)),),
        ),
        Tool(
            id="get_team_intake_hours",
            names=("get_team_intake_hours",),
            descriptions=("Return the working hours of a named support team.",),
            parameters=(Parameter(("team",)),),
        ),
        Tool(
            id="list_ticket_watching_teams",
            names=("list_ticket_watching_teams",),
            descriptions=(
                "List teams subscribed to updates without reporting the assigned team.",
            ),
            parameters=(Parameter(("ticket",)),),
        ),
        Tool(
            id="read_ticket_previous_owner",
            names=("read_ticket_previous_owner",),
            descriptions=(
                "Look up the team that previously owned a ticket, not its current assignee.",
            ),
            parameters=(Parameter(("ticket",)),),
        ),
    ),
    tasks=(
        Task(
            id="team",
            traces=(
                (
                    User(
                        (
                            "Which team is assigned to ticket {ticket}?",
                            "Look up the assigned support team for {ticket}.",
                            "Find the support team assigned to ticket {ticket}.",
                            "Who is the assigned team for ticket {ticket}?",
                            "Check which support team owns ticket {ticket}.",
                            "Please retrieve the team assignment for {ticket}.",
                            "What team is assigned to support ticket {ticket}?",
                            "Look up the team handling ticket {ticket}.",
                            "Identify the assigned support team for ticket {ticket}.",
                            "Can you check the team assignment on {ticket}?",
                            "Which support team is currently assigned to {ticket}?",
                            "Find the recorded team assignment for ticket {ticket}.",
                        )
                    ),
                    Call("support_assigned_team_lookup"),
                    Assistant(
                        (
                            "The assignment is {result}.",
                            "The support registry reports {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="list_ticket_watching_teams",
            traces=(
                (
                    User(
                        (
                            "Which teams are subscribed to updates on {ticket} in the sample registry? I am not asking for its assigned team.",
                            "List the teams following {ticket} for updates, not the owner. Say none if there are no subscribers.",
                        )
                    ),
                    Call("list_ticket_watching_teams"),
                    Assistant(
                        (
                            "Watching teams: {result}.",
                            "The update subscribers are: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_ticket_reporter",
            traces=(
                (
                    User(
                        (
                            "Who originally filed sample support ticket {ticket}?",
                            "Read the original submitter name on {ticket}, not the team that owns it.",
                        )
                    ),
                    Call("find_ticket_reporter"),
                    Assistant(
                        (
                            "Original reporter: {result}.",
                            "The ticket was submitted by {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_team_intake_hours",
            traces=(
                (
                    User(
                        (
                            "When does the {team} team accept new requests according to the sample schedule?",
                            "Give the days and local working hours for intake at {team}.",
                        )
                    ),
                    Call("get_team_intake_hours"),
                    Assistant(
                        (
                            "Intake hours: {result}.",
                            "The team accepts tickets during {result}.",
                        )
                    ),
                ),
            ),
            cases=intake_hours_cases,
        ),
        Task(
            id="read_ticket_previous_owner",
            traces=(
                (
                    User(
                        (
                            "Which team owned {ticket} right before its current assignment?",
                            "From sample ticket {ticket}’s assignment history, give its prior owning team only.",
                        )
                    ),
                    Call("read_ticket_previous_owner"),
                    Assistant(
                        (
                            "Previous owner: {result}.",
                            "Before the current assignment, {result} owned the ticket.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
    ),
)


SIMULATIONS = {
    "support_assigned_team_lookup": (prepare, resolve),
    "list_ticket_watching_teams": (direct_case, resolve_ticket_watchers),
    "find_ticket_reporter": (direct_case, resolve_ticket_reporter),
    "get_team_intake_hours": (direct_case, resolve_team_intake),
    "read_ticket_previous_owner": (direct_case, resolve_previous_ticket_owner),
}
