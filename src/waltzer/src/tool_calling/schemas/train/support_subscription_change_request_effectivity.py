"""Resolve a dated plan change and annotate support only when two records agree."""

from datetime import datetime, timedelta
from functools import partial
from random import Random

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


def _stamp(value):
    return value.isoformat(timespec="minutes") + "Z"


def _projection(record, at):
    if at < record["requested"]:
        return "not yet requested", record["from"]
    if record["cancelled"] and record["cancelled"] <= at:
        return "cancelled", record["from"]
    if at < record["accepted"]:
        return "awaiting acceptance", record["from"]
    if at < record["effective"]:
        return "scheduled", record["from"]
    return "effective", record["to"]


def _build():
    rng = Random(82154)
    register, snapshots, events_by_ref, snapshots_by_ref = {}, {}, {}, {}
    pools = {True: [], False: []}
    for offset, number in enumerate(rng.sample(range(10000, 99999), 1120)):
        account = f"SB-{number}"
        ref = f"EV-{rng.getrandbits(40):010x}"
        view = f"VW-{rng.getrandbits(40):010x}"
        start = datetime(2032, 6, rng.randint(3, 23), rng.choice((0, 6, 12, 18)))
        at = _stamp(start)
        phase = offset % 6
        effective = start + timedelta(minutes=(1, 0, -45, 1440, -45, 2880)[phase])
        prior, target = rng.sample(("Harbor", "Brook", "Pine", "Cove"), 2)
        cancelled = phase == 4
        requested = effective - timedelta(days=2)
        accepted = effective - timedelta(hours=24)
        if phase == 3:
            requested = start - timedelta(hours=rng.randint(1, 8))
            accepted = start + timedelta(hours=rng.randint(1, 11))
        if phase == 5:
            requested = start + timedelta(minutes=rng.randint(1, 30))
        register[account] = {
            "ref": ref,
            "from": prior,
            "to": target,
            "requested": _stamp(requested),
            "accepted": _stamp(accepted),
            "effective": _stamp(effective),
            "cancelled": _stamp(start - timedelta(hours=rng.randint(1, 18)))
            if cancelled
            else "",
        }
        # Captured service state is a separate fixture, including stuck and premature changes.
        applied = phase in (1, 2)
        if (offset // 6) % 4 == 0:
            applied = not applied
        snapshots[account, at] = {"ref": view, "plan": target if applied else prior}
        events_by_ref[ref] = account, register[account]
        snapshots_by_ref[view] = account, at, snapshots[account, at]["plan"]
        _, expected = _projection(register[account], at)
        pools[expected == snapshots[account, at]["plan"]].append(
            {
                "account": account,
                "at": at,
                "ticket": f"TK-{rng.randint(10000, 99999)}",
            }
        )
    return register, snapshots, events_by_ref, snapshots_by_ref, pools


REGISTER, SNAPSHOTS, EVENTS_BY_REF, SNAPSHOTS_BY_REF, POOLS = _build()


def _request(account):
    return REGISTER[account]


def _snapshot(account, at):
    return SNAPSHOTS[account, at]


def _evaluate(event_ref, at):
    event = EVENTS_BY_REF.get(event_ref)
    if event is None:
        return {"error": "invalid change event reference"}
    _, record = event
    status, plan = _projection(record, at)
    return {"status": status, "plan": plan}


def _clock(account):
    return {"zone": "UTC", "boundary": "inclusive at the effective minute"}


def _annotate(ticket, event_ref, view_ref):
    event = EVENTS_BY_REF.get(event_ref)
    snapshot = SNAPSHOTS_BY_REF.get(view_ref)
    if event is None or snapshot is None:
        return {"note": "not added: invalid evidence references"}
    account, record = event
    seen_account, at, seen_plan = snapshot
    _, expected = _projection(record, at)
    if account != seen_account or expected != seen_plan:
        return {"note": "not added: evidence disagrees"}
    return {"note": "added to " + ticket}


def _cases(rng, count, *, agrees=None):
    pool = POOLS[True] + POOLS[False] if agrees is None else POOLS[agrees]
    yield from rng.sample(pool, count)


def _task(task_id, prompt, steps, text, agrees=None):
    return Task(
        task_id, ((prompt, *steps, Assistant((text,))),), partial(_cases, agrees=agrees)
    )


ACCOUNT = Parameter(("account", "subscriber"))
AT = Parameter(("at", "utc_minute"))
EVENT = Parameter(("event_ref", "change_record"))
VIEW = Parameter(("view_ref", "snapshot_ref"))
TICKET = Parameter(("ticket", "support_case"))
REQUEST = Call("request", account="{account}", save_as="change")
SNAPSHOT = Call("snapshot", account="{account}", at="{at}", save_as="seen")
EVALUATE = Call("evaluate", event_ref="{change.ref}", at="{at}", save_as="expected")
CLOCK = Call("clock", account="{account}", save_as="time_rule")
ANNOTATE = Call(
    "annotate",
    ticket="{ticket}",
    event_ref="{change.ref}",
    view_ref="{seen.ref}",
    save_as="receipt",
)

VERIFIED_NOTE = User(
    (
        "At {at}, what plan was in force for {account}? Add a note to {ticket} only if the change record and service snapshot agree. Don't change the plan.",
        "For {ticket}, verify {account}'s plan at {at} against the change log and service state. Record it only if both match; leave the subscription alone.",
        "Check the scheduled history against the live-state archive for {account} at {at}. Put the verified plan on {ticket} if they agree; no plan changes.",
    )
)

SCHEMA = Schema(
    id="support_subscription_change_request_effectivity",
    tools=(
        Tool(
            "request",
            ("read_change_request", "get_change_events"),
            (
                "Read requested, accepted, effective and cancellation times.",
                "Fetch the plan change register entry.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "snapshot",
            ("read_plan_snapshot", "get_served_plan"),
            (
                "Read independently captured service state at a UTC minute.",
                "Fetch the plan observed by provisioning.",
            ),
            (ACCOUNT, AT),
        ),
        Tool(
            "evaluate",
            ("resolve_change_timing", "project_plan_at"),
            (
                "Compute expected plan from a register entry at a UTC minute.",
                "Apply acceptance, effectivity and cancellation times.",
            ),
            (EVENT, AT),
        ),
        Tool(
            "clock",
            ("read_boundary_rule", "get_effective_clock"),
            (
                "Read the time zone and effective minute convention.",
                "Look up the change clock policy.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "annotate",
            ("add_verified_plan_note", "annotate_plan_case"),
            (
                "Add a support-only plan note using matching change and snapshot refs.",
                "Record the independently verified plan on a support ticket.",
            ),
            (TICKET, EVENT, VIEW),
        ),
    ),
    tasks=(
        _task(
            "agreed_note",
            VERIFIED_NOTE,
            (REQUEST, EVALUATE, SNAPSHOT, ANNOTATE),
            "The change was {expected.status}; both records show {seen.plan}. Note {receipt.note}. No plan was changed.",
            True,
        ),
        _task(
            "conflicting_note",
            VERIFIED_NOTE,
            (REQUEST, EVALUATE, SNAPSHOT),
            "The change was {expected.status}. The register implies {expected.plan}, but service shows {seen.plan}. I did not add a note.",
            False,
        ),
        _task(
            "acceptance_record",
            User(
                (
                    "When was {account}'s change requested and when did support accept it?",
                    "Read the request and acceptance times for {account}, not the activation time.",
                    "For {account}, what timestamps did the register log for submission and acceptance?",
                )
            ),
            (REQUEST,),
            "Requested {change.requested}; accepted {change.accepted}.",
        ),
        _task(
            "register_projection",
            User(
                (
                    "Under the change register, what plan should {account} have at {at}? No support note.",
                    "For {account} at {at}, project the plan from acceptance, activation and cancellation records, not the service snapshot.",
                    "Was {account}'s switch supposed to be in force at {at}? Use the change timestamps and leave the ticket alone.",
                )
            ),
            (REQUEST, EVALUATE),
            "At {at}, the register indicates {expected.plan} (change status: {expected.status}).",
        ),
        _task(
            "served_plan_only",
            User(
                (
                    "What plan did provisioning actually show for {account} at {at}?",
                    "For {account} at {at}, I want the captured plan, not the one the schedule predicts.",
                    "Look up observed service state for {account} at {at}. Which plan is recorded?",
                )
            ),
            (SNAPSHOT,),
            "The service snapshot shows {seen.plan}.",
        ),
        _task(
            "boundary_policy",
            User(
                (
                    "For {account}, does the switch count at the exact effective minute or just afterward, and in which zone?",
                    "What's {account}'s effective-time convention: time zone and inclusive or exclusive cutoff?",
                    "I only need the boundary rule for {account}: what clock governs the switch and does the boundary count?",
                )
            ),
            (CLOCK,),
            "The rule uses {time_rule.zone} and is {time_rule.boundary}.",
        ),
        _task(
            "missing_note_scope",
            User(
                (
                    "Put a verified plan note on {ticket} for {account}. I haven't picked the date or time yet.",
                    "Add the checked plan to {ticket} for {account}, but I don't know which instant the ticket should cover.",
                    "For {account}, note the plan in {ticket}. The incident time is still unknown; don't assume it's today.",
                )
            ),
            (REQUEST,),
            "I found the change record. What UTC date and time should the note cover? I haven't added one.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("request", _request),
        ("snapshot", _snapshot),
        ("evaluate", _evaluate),
        ("clock", _clock),
        ("annotate", _annotate),
    )
}
