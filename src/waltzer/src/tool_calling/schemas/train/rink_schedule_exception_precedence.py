"""Reconcile independently dated rink notices before releasing one calendar date."""

from datetime import date, timedelta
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


_AUTHORITY = {"desk": 1, "scheduler": 2, "director": 3}
_SESSIONS = (
    "Open Skate",
    "Skills Hour",
    "Family Skate",
    "Adult Practice",
    "Glide Club",
    "Quiet Ice",
)
_STATES = ("override", "template", "tie", "stale")


def _fixtures():
    rng = Random(72423)
    states = list(_STATES) * 200
    rng.shuffle(states)
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * len(states)))
    for state in states:
        packet, template, notices, permit, receipt = (
            f"{next(refs):05X}" for _ in range(5)
        )
        day = date(2027, 1, 1) + timedelta(days=rng.randrange(330))
        other = day + timedelta(days=rng.choice((-7, -1, 1, 7)))
        base, top, lower, adjacent = rng.sample(_SESSIONS, 4)
        top_by, low_by = rng.choice(
            (("director", "scheduler"), ("director", "desk"), ("scheduler", "desk"))
        )
        rows = [
            (other, "director", adjacent, True),
            (
                day,
                "director",
                rng.choice(("Use east lobby", "Bring a lock", "Desk opens early")),
                False,
            ),
        ]
        if state in ("override", "stale"):
            rows.extend(((day, low_by, lower, True), (day, top_by, top, True)))
        elif state == "tie":
            rows.extend(((day, top_by, top, True), (day, top_by, lower, True)))
        rng.shuffle(rows)
        expected = (
            None if state == "tie" else (str(day), base if state == "template" else top)
        )
        observed = (str(day), base if state in ("template", "stale") else top)
        if state == "stale" and rng.choice((True, False)):
            observed = (str(other), top)
        yield (
            packet,
            (day, template, notices, permit, receipt, base, tuple(rows), state),
            expected,
            observed,
        )


_PACKETS = {}
_RELEASE_LOG = {}
_PUBLIC_ROWS = {}
for _packet, _row, _release_row, _public_row in _fixtures():
    _PACKETS[_packet] = _row
    if _release_row is not None:
        _RELEASE_LOG[_row[4]] = _release_row
    _PUBLIC_ROWS[_row[4]] = _public_row
_PERMITS = {row[3]: packet for packet, row in _PACKETS.items()}


def _template(packet):
    day, template, _, _, _, base, *_ = _PACKETS[packet]
    return {"template": template, "weekday": day.strftime("%A"), "session": base}


def _notices(packet):
    _, _, notices, _, _, _, rows, _ = _PACKETS[packet]
    return {
        "bulletin": notices,
        "rows": "; ".join(
            f"{day} {authority} {'replaces' if changes else 'FYI:'} {text}"
            for day, authority, text, changes in rows
        ),
    }


def _resolve(packet, day, template, bulletin):
    target, version, notices, permit, _, base, rows, _ = _PACKETS[packet]
    if (day, template, bulletin) != (str(target), version, notices):
        return {"finding": "The records do not cover the requested date and revisions."}
    changes = [
        (_AUTHORITY[authority], text, authority)
        for when, authority, text, edits in rows
        if when == target and edits
    ]
    if not changes:
        return {
            "finding": f"No dated schedule replacement; use {base} from the weekly template.",
            "session": base,
            "permit": permit,
        }
    best = max(rank for rank, _, _ in changes)
    winners = sorted({(text, author) for rank, text, author in changes if rank == best})
    if len(winners) != 1:
        return {
            "finding": f"Tied {winners[0][1]} replacements: {' / '.join(text for text, _ in winners)}."
        }
    session, authority = winners[0]
    return {
        "finding": f"The dated {authority} replacement wins: {session}.",
        "session": session,
        "permit": permit,
    }


def _publish(permit):
    packet = _PERMITS[permit]
    day, template, bulletin, _, receipt, *_ = _PACKETS[packet]
    plan = _resolve(packet, str(day), template, bulletin)
    if "session" not in plan:
        return {"status": "refused: unresolved schedule"}
    return {"receipt": receipt, "date": str(day), "session": plan["session"]}


def _check(receipt):
    expected = _RELEASE_LOG.get(receipt)
    if expected is None:
        return {"finding": "No unambiguous release was authorized for this date."}
    day, planned = expected
    observed_day, observed = _PUBLIC_ROWS[receipt]
    if (observed_day, observed) != (day, planned):
        return {
            "finding": f"Unconfirmed: expected {day} {planned}; display shows {observed_day} {observed}."
        }
    return {"finding": f"The independent display confirms {planned} on {day}."}


def _cases(rng, count, *, states=_STATES):
    for packet in rng.sample(
        [key for key, row in _PACKETS.items() if row[-1] in states], count
    ):
        day, _, _, _, receipt, *_ = _PACKETS[packet]
        yield {"packet": packet, "day": str(day), "receipt_ref": receipt}


BASE = Call("template", packet="{packet}", save_as="weekly")
NOTICES = Call("notices", packet="{packet}", save_as="dated")
RESOLVE = Call(
    "resolve",
    packet="{packet}",
    day="{day}",
    template="{weekly.template}",
    bulletin="{dated.bulletin}",
    save_as="plan",
)
RELEASE = User(
    (
        "Publish only {day} from rink packet {packet} if the weekly template and dated notices give one answer. Check the public display afterward.",
        "Use {packet} to release the rink schedule for {day} alone, but hold if the strongest notices conflict. Confirm against the display.",
        "For {day}, reconcile packet {packet}, publish that date only if settled, and verify what the public board actually shows.",
    )
)
REVIEW = Assistant(("{plan.finding} Nothing published.",))
CHECK = Assistant(("{result.finding}",))
PACKET = Parameter(("packet", "rink_packet"))
RECEIPT = Parameter(("receipt", "release_ref"))


SCHEMA = Schema(
    "rink_schedule_exception_precedence",
    (
        Tool(
            "template",
            ("weekly_rink_template", "read_recurring_ice_plan"),
            (
                "Read the recurring template without dated changes.",
                "Get the week's baseline session and version.",
            ),
            (PACKET,),
        ),
        Tool(
            "notices",
            ("rink_notice_bulletin", "read_date_exceptions"),
            (
                "Read dated notices, issuers and FYIs without settling conflicts.",
                "List dated schedule and informational notices.",
            ),
            (PACKET,),
        ),
        Tool(
            "resolve",
            ("resolve_rink_date", "reconcile_template_and_notices"),
            (
                "For one date, apply only replacements: director outranks scheduler, then desk. Hold ties.",
                "Resolve one date from both revisions using director > scheduler > desk; ignore FYIs.",
            ),
            (
                PACKET,
                Parameter(("day", "schedule_date")),
                Parameter(("template", "weekly_version")),
                Parameter(("bulletin", "notice_version")),
            ),
        ),
        Tool(
            "publish",
            ("release_resolved_rink_day", "publish_one_ice_date"),
            (
                "Publish only the exact date bound to a resolution permit.",
                "Record one resolved date in the local release log.",
            ),
            (Parameter(("permit", "date_permit")),),
        ),
        Tool(
            "check",
            ("verify_rink_release", "compare_release_to_public_board"),
            (
                "Compare an exact dated release against the independent public display.",
                "Check whether the public day and session match a release receipt.",
            ),
            (RECEIPT,),
        ),
    ),
    (
        Task(
            "release_unambiguous",
            (
                (
                    RELEASE,
                    BASE,
                    NOTICES,
                    RESOLVE,
                    Call("publish", permit="{plan.permit}", save_as="release"),
                    Call("check", receipt="{release.receipt}"),
                    CHECK,
                ),
            ),
            partial(_cases, states=("template", "override", "stale")),
        ),
        Task(
            "hold_tied_replacements",
            ((RELEASE, BASE, NOTICES, RESOLVE, REVIEW),),
            partial(_cases, states=("tie",)),
        ),
        Task(
            "preview_date",
            (
                (
                    User(
                        (
                            "Work out the rink schedule for {day} using {packet}; do not publish.",
                            "For packet {packet}, what would go on {day}? Read both sources, preview only.",
                            "Resolve {day} from {packet}, but leave the public schedule alone.",
                        )
                    ),
                    BASE,
                    NOTICES,
                    RESOLVE,
                    REVIEW,
                ),
            ),
            _cases,
        ),
        Task(
            "read_baseline",
            (
                (
                    User(
                        (
                            "What does the repeating schedule in {packet} say before the dated notices?",
                            "Read the weekly template in {packet} only.",
                            "Give me the baseline weekday session for {packet}, not the exceptions.",
                        )
                    ),
                    BASE,
                    Assistant(
                        ("Weekly template: {weekly.weekday}, {weekly.session}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_notices",
            (
                (
                    User(
                        (
                            "List the dated notices in {packet}, even the FYIs. Don't make a release.",
                            "Show the notice sheet in {packet} with issuers and dates, no decision yet.",
                            "What was posted in {packet}'s dated bulletin? Include messages that aren't schedule changes.",
                        )
                    ),
                    NOTICES,
                    Assistant(("{dated.rows}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_release",
            (
                (
                    User(
                        (
                            "Does the live board agree with rink release {receipt_ref}? Don't republish it.",
                            "Check receipt {receipt_ref} against the independently rendered display.",
                            "Verify what appeared on the board for {receipt_ref}; just report any mismatch.",
                        )
                    ),
                    Call("check", receipt="{receipt_ref}"),
                    CHECK,
                ),
            ),
            partial(_cases, states=("template", "override", "stale")),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("template", _template),
        ("notices", _notices),
        ("resolve", _resolve),
        ("publish", _publish),
        ("check", _check),
    )
}
