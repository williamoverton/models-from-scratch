"""Separate verified recurrence of completed work from new work and weak evidence."""

from datetime import date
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


STREETS = (
    "Ash",
    "Birch",
    "Cedar",
    "Elm",
    "Hazel",
    "Juniper",
    "Laurel",
    "Maple",
    "Pine",
)
WORK = (
    "clear gutter leaves",
    "sweep road grit",
    "collect verge litter",
    "clear curb inlet",
)
OTHER_BASIS = ("referred to county", "closed as out of scope", "withdrawn by requester")
SOURCES = ("crew field check", "dated site photo", "supervisor site visit")
WEAK = (
    "forwarded an undated photo",
    "reported by phone without a site check",
    "inspection note not yet filed",
)


def _cases(rng, count, *, outcome="recur"):
    sites = list(product(STREETS, range(100, 1300, 100), range(2, 23)))
    refs = iter(rng.sample(range(0x100000, 0x1000000), 2 * count))
    for index, (street, block, day) in enumerate(rng.sample(sites, count)):
        ticket, alternative = (f"CW-{next(refs):06X}" for _ in range(2))
        place = f"{block} block {street} St"
        job = rng.choice(WORK)
        basis = rng.choice(OTHER_BASIS) if outcome == "basis" else "completed on site"
        observed_place, observed_job = place, job
        if outcome == "new":
            if rng.choice((False, True)):
                observed_job = rng.choice([item for item in WORK if item != job])
            else:
                observed_place = f"{rng.choice([n for n in range(100, 1300, 100) if n != block])} block {street} St"
        source = rng.choice(SOURCES)
        evidence = f"confirmed by {source}"
        day_seen = rng.randint(1, day) if outcome == "old" else day + rng.randint(1, 5)
        closed, seen = date(2026, 11, day), date(2026, 11, day_seen)
        if index % 4 == 0:
            if outcome == "recur":
                closed, seen = date(2026, 10, 31), date(2026, 11, 1)
            elif outcome == "old":
                closed, seen = date(2026, 11, 1), date(2026, 10, 31)
        if outcome == "unknown":
            evidence = rng.choice(WEAK)
        receipt_state = rng.choice(("reopened", "open for rework"))
        queue_ticket, queue_state = ticket, receipt_state
        if outcome == "audit_conflict":
            if rng.choice((False, True)):
                queue_ticket = alternative
            else:
                queue_state = rng.choice(("closed", "awaiting review", "new intake"))
        yield {
            "ticket": ticket,
            "place": place,
            "job": job,
            "closure": f"{ticket} | {place} | {job} | {closed} | {basis}",
            "observation": f"{observed_place} | {observed_job} | {seen} | {evidence}",
            "receipt": f"{ticket} | {receipt_state}",
            "queue": f"{queue_ticket} | {queue_state}",
        }


def _policy_cases(rng, count):
    scopes = list(product(STREETS, range(100, 1300, 100), WORK))
    for street, block, job in rng.sample(scopes, count):
        yield {"place": f"{block} block {street} St", "job": job}


def _assess(closure, observation):
    ticket, place, job, closed, basis = closure.split(" | ")
    seen_place, seen_job, seen, evidence = observation.split(" | ")
    if not evidence.startswith("confirmed by "):
        return {
            "finding": "The report lacks a verified site observation; get that evidence before deciding."
        }
    if (place, job) != (seen_place, seen_job):
        return {
            "finding": "The confirmed observation concerns a different place or job. Treat it as new work, not a reopening."
        }
    if basis != "completed on site":
        return {
            "finding": f"The ticket was {basis}, not closed as completed. Review the original disposition instead."
        }
    if date.fromisoformat(seen) <= date.fromisoformat(closed):
        return {
            "finding": "The record does not establish an observation after closure. A later site check is needed."
        }
    return {
        "finding": "Confirmed recurrence after completion at the same place and for the same work.",
        "ticket": ticket,
        "reason": "verified recurrence",
    }


def _reopen(ticket, reason):
    return f"Reopened {ticket} for {reason}; preserved its closure history."


def _closure(closure):
    ticket, place, job, day, basis = closure.split(" | ")
    return f"{ticket} ({job}, {place}) was {basis} on {day}. The closure record does not establish recurrence."


def _policy(place, job):
    return (
        f"For {job} at {place}, reopen only after a completed closure and a later, verified observation "
        "of the same work at the same place, with explicit authorization."
    )


def _verify(receipt, queue):
    receipt_ticket, receipt_status = receipt.split(" | ")
    queue_ticket, queue_status = queue.split(" | ")
    reopen_states = {"reopened", "open for rework"}
    if (
        receipt_ticket != queue_ticket
        or not {receipt_status, queue_status} <= reopen_states
    ):
        return f"Reopening not verified: receipt shows {receipt}; dispatch shows {queue}. Check the queue history."
    return f"Dispatch independently confirms reopening for {queue_ticket}."


APPLY = User(
    (
        "Reopen only if the recurrence rule is met.\nClosure: {closure}\nObservation: {observation}",
        "Please reopen the old ticket if the closure and field report qualify under the recurrence policy.\nClosure: {closure}\nObservation: {observation}",
        "Use these records to decide whether to reopen, and do it only if the rule permits.\nClosure: {closure}\nObservation: {observation}",
    )
)
PREVIEW = User(
    (
        "Does this qualify as a recurrence? Assessment only; don’t reopen.\nClosure: {closure}\nObservation: {observation}",
        "Would these records satisfy the reopen policy? Leave the ticket unchanged.\nClosure: {closure}\nObservation: {observation}",
        "Please review the evidence for reopening, but make no edits.\nClosure: {closure}\nObservation: {observation}",
    )
)
AUDIT = User(
    (
        "Can you verify the reopen receipt ({receipt}) against the independent dispatch export ({queue})?",
        "Does the dispatch snapshot [{queue}] confirm the reopening receipt [{receipt}]?",
        "Compare the reopening receipt [{receipt}] with this dispatch queue line [{queue}]. Is it confirmed?",
    )
)
ASSESS = Call(
    "assess", save_as="eligibility", closure="{closure}", observation="{observation}"
)
UNCHANGED = Assistant(("{eligibility.finding} No reopening performed.",))
SHOW = Assistant(("{result}",))


def _review(task_id, outcome, prompt=APPLY):
    steps = (
        (
            Call(
                "reopen", ticket="{eligibility.ticket}", reason="{eligibility.reason}"
            ),
            SHOW,
        )
        if (prompt is APPLY and outcome == "recur")
        else (UNCHANGED,)
    )
    return Task(task_id, ((prompt, ASSESS, *steps),), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    "municipal_service_reopen_reason_boundary",
    (
        Tool(
            "assess",
            ("assess_reopen_evidence", "review_recurrence"),
            (
                "Apply recurrence policy to a closure and site observation.",
                "Check reopening eligibility from the two supplied records.",
            ),
            (
                Parameter(("closure", "closed_ticket")),
                Parameter(("observation", "field_report")),
            ),
        ),
        Tool(
            "reopen",
            ("reopen_closed_request", "return_ticket_to_work"),
            (
                "Reopen an authorized ticket with its qualifying reason.",
                "Return a closed request to the queue without losing closure history.",
            ),
            (
                Parameter(("ticket", "request_ref")),
                Parameter(("reason", "reopen_basis")),
            ),
        ),
        Tool(
            "closure",
            ("read_closure_entry", "inspect_closed_request"),
            (
                "Describe the original closure from its record.",
                "Read how and when the supplied ticket was closed.",
            ),
            (Parameter(("closure", "closure_extract")),),
        ),
        Tool(
            "policy",
            ("read_recurrence_policy", "get_reopen_standard"),
            (
                "Look up the reopening requirements for a municipal cleaning scope.",
                "Read the recurrence standard without assessing a particular report.",
            ),
            (Parameter(("place", "location")), Parameter(("job", "work_type"))),
        ),
        Tool(
            "audit",
            ("verify_reopen_dispatch", "reconcile_reopen_receipt"),
            (
                "Verify a reopening receipt against an independently exported dispatch entry.",
                "Check whether the dispatch queue confirms the ticket and its reopening state.",
            ),
            (
                Parameter(("receipt", "reopen_receipt")),
                Parameter(("queue", "dispatch_entry")),
            ),
        ),
    ),
    (
        _review("authorized_recurrence", "recur"),
        _review("authorized_new_work", "new"),
        _review("authorized_unverified_report", "unknown"),
        _review("authorized_other_closure_basis", "basis"),
        _review("authorized_old_observation", "old"),
        _review("preview_qualified_recurrence", "recur", PREVIEW),
        Task(
            "read_original_closure",
            (
                (
                    User(
                        (
                            "What was the original closure basis? Here’s the entry: {closure}.",
                            "Summarize how this ticket was closed: {closure}.",
                            "Read this closure record back to me, not whether it should reopen: {closure}.",
                        )
                    ),
                    Call("closure", closure="{closure}"),
                    SHOW,
                ),
            ),
            partial(_cases, outcome="basis"),
        ),
        Task(
            "read_scope_policy",
            (
                (
                    User(
                        (
                            "What’s the reopening standard for {job} at {place}?",
                            "Look up the recurrence rule for this scope: {place}, {job}.",
                            "Before I collect evidence, tell me the reopen requirements for {job} at {place}.",
                        )
                    ),
                    Call("policy", place="{place}", job="{job}"),
                    SHOW,
                ),
            ),
            _policy_cases,
        ),
        Task(
            "audit_confirmed_queue",
            ((AUDIT, Call("audit", receipt="{receipt}", queue="{queue}"), SHOW),),
            _cases,
        ),
        Task(
            "audit_conflicting_queue",
            ((AUDIT, Call("audit", receipt="{receipt}", queue="{queue}"), SHOW),),
            partial(_cases, outcome="audit_conflict"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "assess": (direct_case, _assess),
    "reopen": (direct_case, _reopen),
    "closure": (direct_case, _closure),
    "policy": (direct_case, _policy),
    "audit": (direct_case, _verify),
}
