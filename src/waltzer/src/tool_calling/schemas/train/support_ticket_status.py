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


STATUSES = {
    "T-101": "open",
    "T-102": "pending",
    "T-103": "resolved",
    "T-104": "closed",
    "T-105": "open",
    "T-106": "pending",
    "T-107": "resolved",
    "T-108": "closed",
}


def cases(rng, count):
    for _ in range(count):
        yield {"ticket": rng.choice(tuple(STATUSES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(ticket):
    return f"{ticket}: {STATUSES[ticket]}"


_LAST_TRANSITIONS = {
    "T-101": "2026-03-02T09:40",
    "T-102": "2026-04-17T14:25",
    "T-103": "2026-04-18T11:05",
    "T-104": "2026-05-07T16:30",
    "T-105": "2026-05-12T08:15",
    "T-106": "2026-05-22T10:10",
    "T-107": "2026-06-04T13:35",
    "T-108": "2026-06-19T15:55",
}
_NEXT_STATES = {
    "open": ("pending", "resolved"),
    "pending": ("open", "resolved"),
    "resolved": ("open", "closed"),
    "closed": (),
}
_RESOLUTION_CODES = {
    "T-103": "FIX_APPLIED",
    "T-104": "DUPLICATE_REQUEST",
    "T-107": "GUIDANCE_PROVIDED",
    "T-108": "REQUEST_WITHDRAWN",
}
_MESSAGE_DELIVERY = {
    ("T-101", "M-56"): "delivered",
    ("T-101", "M-59"): "bounced",
    ("T-103", "M-82"): "queued",
    ("T-105", "M-91"): "delivered",
    ("T-108", "M-99"): "bounced",
}


def next_state_cases(rng, count):
    for _ in range(count):
        yield {"state": rng.choice(tuple(_NEXT_STATES))}


def resolution_code_cases(rng, count):
    for _ in range(count):
        yield {"ticket": rng.choice(tuple(_RESOLUTION_CODES))}


def message_delivery_cases(rng, count):
    for _ in range(count):
        ticket, message_id = rng.choice(tuple(_MESSAGE_DELIVERY))
        yield {"ticket": ticket, "message_id": message_id}


def resolve_last_transition(ticket):
    return _LAST_TRANSITIONS[ticket]


def resolve_next_states(state):
    return ", ".join(_NEXT_STATES[state]) or "none"


def resolve_resolution_code(ticket):
    return _RESOLUTION_CODES[ticket]


def resolve_message_delivery(ticket, message_id):
    return _MESSAGE_DELIVERY[ticket, message_id]


SCHEMA = Schema(
    id="support_ticket_status_lookup",
    tools=(
        Tool(
            id="support_ticket_status_lookup",
            names=(
                "get_ticket_status",
                "lookup_support_status",
                "find_ticket_status",
                "get_support_ticket_status",
                "lookup_ticket_status",
                "retrieve_ticket_status",
                "read_support_ticket_status",
                "find_support_status",
                "get_sample_ticket_status",
                "lookup_sample_ticket_status",
            ),
            descriptions=(
                "Look up the status of a ticket in the sample support registry.",
                "Find a sample support ticket's current status by its ID.",
                "Retrieve the status of a sample support ticket.",
                "Get a ticket's status from the sample registry.",
                "Find the status associated with a sample ticket ID.",
                "Read a sample support ticket's status.",
                "Return the status recorded for a sample ticket.",
                "Look up a ticket's current status in the sample registry.",
                "Identify the status of a sample ticket by ID.",
                "Get the sample registry status for the supplied ticket.",
            ),
            parameters=(Parameter(names=("ticket", "ticket_id", "case_number")),),
        ),
        Tool(
            id="read_ticket_delivery_status",
            names=("read_ticket_delivery_status",),
            descriptions=(
                "Look up delivery status for a message associated with a ticket.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("message_id",))),
        ),
        Tool(
            id="get_last_ticket_transition_time",
            names=("get_last_ticket_transition_time",),
            descriptions=(
                "Return when a ticket last changed state, without returning the state.",
            ),
            parameters=(Parameter(("ticket",)),),
        ),
        Tool(
            id="list_valid_ticket_transitions",
            names=("list_valid_ticket_transitions",),
            descriptions=(
                "List permitted next states from a supplied state in the support workflow.",
            ),
            parameters=(Parameter(("state",)),),
        ),
        Tool(
            id="get_ticket_resolution_code",
            names=("get_ticket_resolution_code",),
            descriptions=(
                "Look up the closure reason code rather than the workflow state.",
            ),
            parameters=(Parameter(("ticket",)),),
        ),
    ),
    tasks=(
        Task(
            id="status",
            traces=(
                (
                    User(
                        (
                            "What is the status of support ticket {ticket}?",
                            "Look up the current status for ticket {ticket}.",
                            "Check the current status of support ticket {ticket}.",
                            "How is ticket {ticket} currently listed?",
                            "Find the status of ticket {ticket} in the support registry.",
                            "Please retrieve the current status for support ticket {ticket}.",
                            "What's the present status of {ticket}?",
                            "Can you check ticket {ticket}'s support status?",
                            "Look up the status recorded for support ticket {ticket}.",
                            "Tell me the current status of ticket {ticket}.",
                            "Find out what status ticket {ticket} has now.",
                            "Which status is currently recorded for support ticket {ticket}?",
                        )
                    ),
                    Call("support_ticket_status_lookup"),
                    Assistant(
                        (
                            "The ticket status is {result}.",
                            "The support registry reports {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_last_ticket_transition_time",
            traces=(
                (
                    User(
                        (
                            "When did sample ticket {ticket} last change workflow state? I need the time, not the state.",
                            "Give the timestamp of the most recent status transition for {ticket}, ignoring comments and other edits.",
                        )
                    ),
                    Call("get_last_ticket_transition_time"),
                    Assistant(
                        (
                            "Last transition: {result}.",
                            "The workflow state last changed at {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="list_valid_ticket_transitions",
            traces=(
                (
                    User(
                        (
                            "What next workflow states are allowed directly from {state} in the sample support system?",
                            "List the permitted one-step destinations from the {state} state. Do not change any tickets.",
                        )
                    ),
                    Call("list_valid_ticket_transitions"),
                    Assistant(
                        (
                            "Allowed next states: {result}.",
                            "The workflow permits: {result}.",
                        )
                    ),
                ),
            ),
            cases=next_state_cases,
        ),
        Task(
            id="get_ticket_resolution_code",
            traces=(
                (
                    User(
                        (
                            "What reason code was recorded when sample ticket {ticket} was resolved?",
                            "Read the resolution reason code for {ticket}, rather than its workflow state.",
                        )
                    ),
                    Call("get_ticket_resolution_code"),
                    Assistant(
                        (
                            "Resolution code: {result}.",
                            "The registry recorded {result}.",
                        )
                    ),
                ),
            ),
            cases=resolution_code_cases,
        ),
        Task(
            id="read_ticket_delivery_status",
            traces=(
                (
                    User(
                        (
                            "Was message {message_id} on sample ticket {ticket} delivered? Give its recorded delivery state.",
                            "Find the delivery outcome for {message_id} on {ticket}; I am asking about the message, not ticket status.",
                        )
                    ),
                    Call("read_ticket_delivery_status"),
                    Assistant(
                        (
                            "Message delivery: {result}.",
                            "The message is recorded as {result}.",
                        )
                    ),
                ),
            ),
            cases=message_delivery_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_ticket_status_lookup": (prepare, resolve),
    "get_last_ticket_transition_time": (direct_case, resolve_last_transition),
    "list_valid_ticket_transitions": (direct_case, resolve_next_states),
    "get_ticket_resolution_code": (direct_case, resolve_resolution_code),
    "read_ticket_delivery_status": (direct_case, resolve_message_delivery),
}
