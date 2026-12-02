"""Keep municipal custody with the sender until the exact receiving desk accepts."""

from datetime import datetime, timedelta
from functools import partial
from itertools import product

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


DESKS = (
    "Street Cleaning East",
    "Street Cleaning West",
    "Drainage Dispatch",
    "Solid Waste Intake",
    "Road Maintenance",
    "Parks Operations",
    "County Liaison",
)
AREAS = (
    "Alder Heights",
    "Brookside",
    "Cedar Park",
    "East Junction",
    "Fairview",
    "Garden Hill",
    "Harbor Point",
    "Lakeside",
    "Mill Quarter",
    "Northgate",
    "Oak Terrace",
    "West End",
)


def _cases(rng, count, *, outcome="accepted"):
    handoffs = [
        (sender, receiver, day)
        for sender, receiver, day in product(DESKS, DESKS, range(3, 26))
        if sender != receiver
    ]
    refs = iter(rng.sample(range(0x100000, 0x1000000), 3 * count))
    for index, (sender, receiver, day) in enumerate(rng.sample(handoffs, count)):
        ticket, handoff, former = (
            f"{kind}-{next(refs):06X}" for kind in ("SR", "HX", "HX")
        )
        other_desk = rng.choice(
            [desk for desk in DESKS if desk not in (sender, receiver)]
        )
        filed = datetime(2026, 11, day, rng.randint(8, 16), rng.choice((0, 15, 30, 45)))
        delay = timedelta(minutes=rng.choice((15, 30, 60, 120, 240, 1440, 2880)))
        response_ref, desk = handoff, receiver
        answered = filed + delay
        state = "accepted"
        if outcome == "accepted" and index % 4 == 0:
            filed = filed.replace(month=10, day=31)
            answered = filed + timedelta(days=1)
        elif outcome == "declined":
            state = rng.choice(
                (
                    "declined: outside service boundary",
                    "declined: work belongs to sender",
                    "declined: not this desk's work type",
                )
            )
        elif outcome == "stale":
            if index % 4 == 0:
                filed = filed.replace(day=1)
                answered = filed - timedelta(days=1)
            elif rng.choice((False, True)):
                response_ref = former
            else:
                answered = filed - delay
        elif outcome == "wrong_desk":
            desk = other_desk
        asked = filed.isoformat(sep=" ", timespec="minutes")
        answered_stamp = answered.isoformat(sep=" ", timespec="minutes")
        acknowledgment = (
            f"{response_ref} | {desk} | {answered_stamp} | {state}"
            if outcome != "requested"
            else f"{handoff} | {receiver} | {answered_stamp} | {rng.choice(('awaiting reply', 'opened, no decision'))}"
        )
        roster_handoff, roster_desk = handoff, receiver
        if outcome == "audit_conflict":
            if rng.choice((False, True)):
                roster_handoff = former
            else:
                roster_desk = rng.choice((sender, other_desk))
        yield {
            "request": f"{ticket} | {handoff} | {sender} → {receiver} | {asked}",
            "acknowledgment": acknowledgment,
            "receipt": f"{ticket} | {handoff} | {receiver}",
            "roster": f"{ticket} | {roster_handoff} | {roster_desk}",
        }


def _directory_cases(rng, count):
    pairs = list(product(DESKS, AREAS, ("phone", "inbox", "counter")))
    for desk, area, channel in rng.sample(pairs, count):
        yield {"desk": desk, "area": area, "channel": channel}


def _review(request, acknowledgment):
    ticket, handoff, route, asked = request.split(" | ")
    sender, receiver = route.split(" → ")
    checked, desk, answered, state = acknowledgment.split(" | ")
    if checked != handoff:
        finding = "The response is for a different handoff."
    elif datetime.fromisoformat(answered) < datetime.fromisoformat(asked):
        finding = "The response predates the current request."
    elif desk != receiver:
        finding = f"{desk} replied, but {receiver} is the requested receiving desk."
    elif state.startswith("declined:"):
        finding = f"{receiver} declined ({state.partition(': ')[2]})."
    elif state == "accepted":
        return {
            "finding": f"{receiver} accepted this handoff from {sender}.",
            "ticket": ticket,
            "handoff": handoff,
            "receiver": receiver,
        }
    else:
        finding = f"The request reached {receiver}, but no acceptance is recorded."
    return {"finding": f"{finding} {sender} retains custody."}


def _assign(ticket, handoff, receiver):
    return f"Custody of {ticket} transferred to {receiver} under {handoff}."


def _sent(request):
    ticket, handoff, route, asked = request.split(" | ")
    return f"{ticket}: {handoff} was requested on {asked} ({route}). The sent log does not prove acceptance."


def _verify(receipt, roster):
    if receipt != roster:
        return f"Not confirmed: custody receipt is {receipt}; independent roster is {roster}. Reconcile the records."
    return f"Custody roster confirms {roster}."


def _directory(desk, area, channel):
    routing = {
        "phone": f"Ask the {area} municipal switchboard for {desk}.",
        "inbox": f"Use the {area} staff directory's {desk} queue, not its general intake inbox.",
        "counter": f"Ask the {area} public works counter to route the inquiry to {desk}.",
    }
    return routing[channel]


APPLY = User(
    (
        "Change custody only if the requested receiving desk accepted this handoff.\nSent: {request}\nReceiver log: {acknowledgment}",
        "Please complete the transfer if this is a valid acceptance.\nSent: {request}\nReceiver log: {acknowledgment}",
        "If the response is a current acceptance from the named desk, record the transfer.\nSent: {request}\nReceiver log: {acknowledgment}",
    )
)
PREVIEW = User(
    (
        "Did this handoff get accepted? Don’t update custody.\nSent: {request}\nReceiver log: {acknowledgment}",
        "Tell me what the receiving desk decided, but make no edits.\nSent: {request}\nReceiver log: {acknowledgment}",
        "Check whether the transfer can be completed. This is review only.\nSent: {request}\nReceiver log: {acknowledgment}",
    )
)
AUDIT = User(
    (
        "Verify custody using the transfer receipt ({receipt}) and the separate duty roster ({roster}).",
        "Does the independently exported custody line [{roster}] confirm the receipt [{receipt}]?",
        "Check this roster entry [{roster}] against the handoff receipt [{receipt}]. Do they agree?",
    )
)
REVIEW = Call(
    "review", save_as="decision", request="{request}", acknowledgment="{acknowledgment}"
)
SHOW = Assistant(("{result}",))


def _task(task_id, outcome, prompt=APPLY):
    steps = (
        (
            Call(
                "assign",
                ticket="{decision.ticket}",
                handoff="{decision.handoff}",
                receiver="{decision.receiver}",
            ),
            SHOW,
        )
        if prompt is APPLY and outcome == "accepted"
        else (Assistant(("{decision.finding} No custody change made.",)),)
    )
    return Task(task_id, ((prompt, REVIEW, *steps),), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    "municipal_service_transfer_acceptance_boundary",
    (
        Tool(
            "review",
            ("review_handoff_response", "check_receiving_acceptance"),
            (
                "Check an incoming acknowledgment against the requested handoff and exact desk.",
                "Determine whether the current request has a valid receiving acceptance.",
            ),
            (
                Parameter(("request", "sent_entry")),
                Parameter(("acknowledgment", "receiver_entry")),
            ),
        ),
        Tool(
            "assign",
            ("record_custody_transfer", "assign_accepted_handoff"),
            (
                "Record an approved transfer for the ticket and accepted handoff.",
                "Set custody to the desk that accepted the specified handoff.",
            ),
            (
                Parameter(("ticket", "service_request")),
                Parameter(("handoff", "transfer_id")),
                Parameter(("receiver", "receiving_desk")),
            ),
        ),
        Tool(
            "sent",
            ("inspect_sent_handoff", "read_transfer_request"),
            (
                "Summarize what was sent and when, without inferring acceptance.",
                "Read the outgoing transfer request.",
            ),
            (Parameter(("request", "outgoing_entry")),),
        ),
        Tool(
            "audit",
            ("verify_custody_register", "reconcile_transfer_receipt"),
            (
                "Compare a transfer receipt against an independent current custody row.",
                "Check ticket, handoff and desk against the duty roster.",
            ),
            (
                Parameter(("receipt", "transfer_receipt")),
                Parameter(("roster", "custody_entry")),
            ),
        ),
        Tool(
            "directory",
            ("find_desk_contact", "lookup_municipal_routing"),
            (
                "Find the contact route for a municipal desk by area and channel.",
                "Look up how to reach a receiving desk without requesting a transfer.",
            ),
            (
                Parameter(("desk", "department")),
                Parameter(("area", "district")),
                Parameter(("channel", "contact_method")),
            ),
        ),
    ),
    (
        _task("authorized_current_acceptance", "accepted"),
        _task("authorized_requested_only", "requested"),
        _task("authorized_receiver_declined", "declined"),
        _task("authorized_stale_response", "stale"),
        _task("authorized_other_desk_response", "wrong_desk"),
        _task("preview_current_acceptance", "accepted", PREVIEW),
        Task(
            "review_outgoing_entry",
            (
                (
                    User(
                        (
                            "What went out in this transfer request? {request}",
                            "Read the sent record for me, without assuming anything about a reply: {request}.",
                            "Summarize when and where this handoff was requested: {request}.",
                        )
                    ),
                    Call("sent", request="{request}"),
                    SHOW,
                ),
            ),
            _cases,
        ),
        Task(
            "confirm_custody_roster",
            ((AUDIT, Call("audit", receipt="{receipt}", roster="{roster}"), SHOW),),
            _cases,
        ),
        Task(
            "flag_conflicting_custody",
            ((AUDIT, Call("audit", receipt="{receipt}", roster="{roster}"), SHOW),),
            partial(_cases, outcome="audit_conflict"),
        ),
        Task(
            "find_routing_contact",
            (
                (
                    User(
                        (
                            "How do I reach {desk} in {area} via {channel}? Don’t send a transfer.",
                            "I need the {channel} contact route for {area}’s {desk} desk.",
                            "Which {channel} route should I use to contact {desk} for {area}?",
                        )
                    ),
                    Call(
                        "directory", desk="{desk}", area="{area}", channel="{channel}"
                    ),
                    SHOW,
                ),
            ),
            _directory_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "review": (direct_case, _review),
    "assign": (direct_case, _assign),
    "sent": (direct_case, _sent),
    "audit": (direct_case, _verify),
    "directory": (direct_case, _directory),
}
