"""Draft a club succession packet without treating open work as delegated."""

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


SCOPES = (
    "site bookings",
    "speaker scheduling",
    "equipment inventory",
    "member registration",
)
WORK = (
    "return key",
    "update room map",
    "print sign-in sheet",
    "label eyepiece bins",
    "post meeting minutes",
    "reconcile badge count",
    "collect access forms",
    "file room checklist",
)


def _files():
    rng = Random(78071)
    ids = rng.sample(range(0x100000, 0x1000000), 1250 * 8)
    for i in range(1250):
        handoff, ledger, delegation, ack, review, receipt, closed, opened = (
            f"{n:06x}" for n in ids[i * 8 : (i + 1) * 8]
        )
        mode = i % 5
        incoming, owner = rng.sample(("Inez", "Rafi", "Mei", "Anya", "Owen", "Cal"), 2)
        scope, other_scope = rng.sample(SCOPES, 2)
        completed, pending = rng.sample(WORK, 2)
        if mode == 2:
            opened, pending = closed, completed
        yield (
            handoff,
            (
                {
                    "ref": ledger,
                    "closed_id": closed,
                    "closed": completed,
                    "open_id": opened,
                    "open": pending,
                    "owner": owner,
                },
                {
                    "ref": delegation,
                    "successor": incoming,
                    "scope": scope,
                    "status": "proposed" if mode == 1 else "approved",
                },
                {
                    "ref": ack,
                    "successor": incoming,
                    "scope": other_scope if mode == 3 else scope,
                    "status": "awaiting signature" if mode == 4 else "signed",
                },
                review,
                receipt,
            ),
        )


FILES = dict(_files())


def _ledger(handoff):
    return FILES[handoff][0]


def _delegation(handoff):
    return FILES[handoff][1]


def _acceptance(handoff):
    return FILES[handoff][2]


def _review(handoff, ledger):
    work, _, _, review, _ = FILES[handoff]
    if work["ref"] != ledger:
        return {"status": "stale ledger"}
    if work["closed_id"] == work["open_id"]:
        return {"conflict": work["open_id"], "status": "blocked"}
    return {"ref": review, "status": "ready"}


def _outcome(handoff):
    work, grant, ack, _, _ = FILES[handoff]
    if grant["status"] != "approved":
        return "nomination_only"
    if _review(handoff, work["ref"])["status"] != "ready":
        return "ledger_conflict"
    if ack["status"] != "signed":
        return "unsigned"
    if (grant["successor"], grant["scope"]) != (ack["successor"], ack["scope"]):
        return "scope_conflict"
    return "file"


def _file(handoff, review, delegation, acceptance):
    _, grant, ack, check, receipt = FILES[handoff]
    if (review, delegation, acceptance) != (
        check,
        grant["ref"],
        ack["ref"],
    ) or _outcome(handoff) != "file":
        return {"status": "not filed"}
    return {"status": "draft filed", "receipt": receipt}


def _cases(rng, count, *, outcome=None):
    pool = [
        handoff for handoff in FILES if outcome is None or _outcome(handoff) == outcome
    ]
    for handoff in rng.sample(pool, count):
        yield {"handoff": handoff}


HANDOFF = Parameter(("handoff", "packet_id"))
LEDGER = Call("ledger", handoff="{handoff}", save_as="ledger")
DELEGATION = Call("delegation", handoff="{handoff}", save_as="grant")
ACCEPTANCE = Call("acceptance", handoff="{handoff}", save_as="ack")
PACKET = User(
    (
        "For {handoff}, file a draft only if the work ledger is consistent and the approved grant matches the successor's signed acceptance. Keep completed work, open work owners, and accepted authority separate.",
        "Draft the handoff for {handoff} if the work check passes and approval and signed acceptance match. List done and pending separately; don't reassign pending work.",
        "Can you file a handoff draft for {handoff}? Do it only with a clean work ledger and matching approved and signed scope. Distinguish finished jobs, current open owners, and the successor's authority.",
    )
)


def _conditional(outcome):
    trace = (PACKET, DELEGATION)
    if outcome == "nomination_only":
        trace += (
            Assistant(
                (
                    "{grant.successor} is proposed for {grant.scope}, but the grant isn't approved. No draft filed.",
                )
            ),
        )
    else:
        trace += (
            LEDGER,
            Call(
                "review", handoff="{handoff}", ledger="{ledger.ref}", save_as="review"
            ),
        )
        if outcome == "ledger_conflict":
            trace += (
                Assistant(
                    (
                        "The ledger puts {review.conflict} ({ledger.open}) in both completed and open work. No draft filed.",
                    )
                ),
            )
        else:
            trace += (ACCEPTANCE,)
            if outcome == "scope_conflict":
                trace += (
                    Assistant(
                        (
                            "Approved: {grant.scope}. Signed: {ack.scope}. The scopes don't match, so no draft was filed.",
                        )
                    ),
                )
            elif outcome == "unsigned":
                trace += (
                    Assistant(
                        (
                            "{grant.successor} has approval for {grant.scope}, but acceptance is still unsigned. No draft filed.",
                        )
                    ),
                )
            else:
                trace += (
                    Call(
                        "file",
                        handoff="{handoff}",
                        review="{review.ref}",
                        delegation="{grant.ref}",
                        acceptance="{ack.ref}",
                    ),
                    Assistant(
                        (
                            "Draft {result.receipt}. Completed: {ledger.closed}. Pending: {ledger.open} (still with {ledger.owner}). Accepted authority: {ack.successor} for {ack.scope} only.",
                        )
                    ),
                )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="astronomy_club_event_role_successor_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "ledger",
            ("read_handoff_work", "get_transition_ledger"),
            (
                "Read completed and pending tasks and the pending owner.",
                "Get work statuses; they do not transfer authority.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "delegation",
            ("read_successor_grant", "get_delegation_record"),
            (
                "Read nominated successor, delegated scope, and approval.",
                "Get the club's grant, not the successor's consent.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "acceptance",
            ("read_successor_acceptance", "get_scope_acknowledgment"),
            (
                "Get separately signed or unsigned successor scope.",
                "Read the successor's acceptance and signature status.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "review",
            ("preview_handoff_work_check", "inspect_packet_work_split"),
            (
                "With a ledger ref, preview conflicts between open and closed work.",
                "Check the work split using the ledger ref; no edits.",
            ),
            (HANDOFF, Parameter(("ledger", "work_ref"))),
        ),
        Tool(
            "file",
            ("file_draft_successor_packet", "save_practice_handoff"),
            (
                "File a draft using passing work review, grant and signed acceptance refs.",
                "Save a packet without transferring work, using review, delegation and consent refs.",
            ),
            (
                HANDOFF,
                Parameter(("review", "preview_ref")),
                Parameter(("delegation", "grant_ref")),
                Parameter(("acceptance", "consent_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            _conditional(outcome)
            for outcome in (
                "file",
                "nomination_only",
                "ledger_conflict",
                "unsigned",
                "scope_conflict",
            )
        ),
        Task(
            "work_only",
            (
                (
                    User(
                        (
                            "What's marked completed or pending on {handoff}, and who holds the open work? No packet yet.",
                            "Read the work statuses for {handoff} without asking the successor to take them.",
                            "For {handoff}, list the ledger's closed item and open item with its current owner.",
                        )
                    ),
                    LEDGER,
                    Assistant(
                        (
                            "Ledger: completed entry {ledger.closed}; pending entry {ledger.open}, owned by {ledger.owner}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "grant_only",
            (
                (
                    User(
                        (
                            "What authority did the club propose or approve on {handoff}? Don't check what was accepted.",
                            "Look up the delegation for {handoff}; don't file anything.",
                            "For {handoff}, who is on the grant, what's its scope and was it approved?",
                        )
                    ),
                    DELEGATION,
                    Assistant(
                        (
                            "Grant: {grant.successor} for {grant.scope}, marked {grant.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "acceptance_only",
            (
                (
                    User(
                        (
                            "For {handoff}, what scope did the successor put on their acceptance, and is it signed?",
                            "Read the acceptance record for {handoff}, not the club's delegation.",
                            "Can you check the sign-off for {handoff} without drafting the packet?",
                        )
                    ),
                    ACCEPTANCE,
                    Assistant(
                        ("{ack.successor}: {ack.scope}; acceptance is {ack.status}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("ledger", _ledger),
        ("delegation", _delegation),
        ("acceptance", _acceptance),
        ("review", _review),
        ("file", _file),
    )
}
