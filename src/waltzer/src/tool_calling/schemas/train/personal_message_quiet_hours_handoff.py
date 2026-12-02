"""Preview or queue an inert handoff using its recipient's dated local offset."""

from datetime import datetime, timedelta, timezone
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


OFFSETS = {
    "UTC-07:00": -420,
    "UTC-04:00": -240,
    "UTC+01:00": 60,
    "UTC+05:30": 330,
    "UTC+09:00": 540,
}
UTC_FORMAT = "%Y-%m-%dT%H:%MZ"


def _handoffs():
    rng = Random(7741)
    rows = {}
    for i, key in enumerate(rng.sample(range(1000, 10000), 660)):
        zone, other_zone = rng.sample(tuple(OFFSETS), 2)
        branch = ("ready", "missing", "conflict")[i % 3]
        directory_zone = "unknown" if branch == "missing" else zone
        schedule_zone = other_zone if branch == "conflict" else zone
        start, end = rng.choice(((21, 7), (22, 8), (23, 6)))
        due = datetime(
            2026,
            8,
            rng.randint(8, 24),
            rng.randrange(24),
            rng.choice((0, 15, 30, 45)),
            tzinfo=timezone.utc,
        )
        recipient = rng.choice(("Vela", "Kian", "Tansy", "Miro", "Sola"))
        rows[f"HO{key}"] = (
            recipient,
            directory_zone,
            schedule_zone,
            start,
            end,
            due,
            branch,
        )
    return rows


HANDOFFS = _handoffs()


def _zone(handoff):
    recipient, zone, *_ = HANDOFFS[handoff]
    return {"recipient": recipient, "offset": zone}


def _rules(handoff):
    _, _, zone, start, end, *_ = HANDOFFS[handoff]
    return {"offset": zone, "local_quiet": f"{start:02d}:00–{end:02d}:00"}


def _due(handoff):
    return {"utc": HANDOFFS[handoff][5].strftime(UTC_FORMAT)}


def _preview(handoff):
    _, directory, schedule, start, end, due, _ = HANDOFFS[handoff]
    if directory == "unknown":
        return {"utc": "unavailable", "basis": "recipient offset missing"}
    if directory != schedule:
        return {"utc": "unavailable", "basis": "offset records disagree"}
    local = due.astimezone(timezone(timedelta(minutes=OFFSETS[directory])))
    if end <= local.hour < start:
        return {"utc": due.strftime(UTC_FORMAT), "basis": "outside quiet hours"}
    if local.hour >= start:
        local += timedelta(days=1)
    opens = local.replace(hour=end, minute=0)
    return {
        "utc": opens.astimezone(timezone.utc).strftime(UTC_FORMAT),
        "basis": "quiet hours end",
    }


def _queue(handoff, ready_utc):
    expected = _preview(handoff)["utc"]
    if expected == "unavailable" or expected != ready_utc:
        return {"status": "blocked"}
    return {"status": "queued", "utc": ready_utc}


def _cases(rng, count, branch=None):
    pool = tuple(
        handoff
        for handoff, row in HANDOFFS.items()
        if branch is None or row[-1] == branch
    )
    for handoff in rng.sample(pool, count):
        yield {"handoff": handoff}


HANDOFF = Parameter(("handoff", "pending_message"))
ZONE = Call("zone", handoff="{handoff}", save_as="recipient_zone")
RULES = Call("rules", handoff="{handoff}", save_as="schedule")
PREVIEW = Call("preview", handoff="{handoff}", save_as="plan")
QUEUE = User(
    (
        "Queue {handoff} at its first allowed time, checking the recipient's offset against the quiet-hours record first. If there's no confirmed match, leave it unqueued.",
        "For {handoff}, verify the local offset in both records, then queue at the earliest allowed time. Don't queue if the recipient offset is missing or the records disagree.",
        "Please schedule delivery of {handoff} for the first time allowed by the recipient's quiet hours, but only with matching offsets in the contact and schedule records.",
    )
)
AUDIT = (QUEUE, ZONE, RULES)

SCHEMA = Schema(
    id="personal_message_quiet_hours_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "zone",
            ("read_recipient_offset", "contact_timezone"),
            (
                "Read the recipient's dated UTC offset from the directory.",
                "Look up the recipient's local offset, if recorded.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "rules",
            ("read_quiet_schedule", "quiet_hours_record"),
            (
                "Read the local quiet interval and its offset from the schedule.",
                "Look up quiet hours as recorded for this handoff.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "due",
            ("read_handoff_due", "requested_delivery_time"),
            (
                "Read the original requested UTC time before any adjustment.",
                "Look up the unadjusted handoff timestamp.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "preview",
            ("preview_allowed_delivery", "plan_quiet_hours_handoff"),
            (
                "Preview the first allowed UTC time or explain why it can't be found.",
                "Calculate a quiet-hours adjustment without queueing.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "queue",
            ("queue_handoff_delivery", "schedule_message_handoff"),
            (
                "Queue at the verified allowed UTC time; don't send now.",
                "Schedule an authorized delivery at the confirmed timestamp.",
            ),
            (HANDOFF, Parameter(("ready_utc", "allowed_time"))),
        ),
    ),
    tasks=(
        Task(
            "verified_queue",
            (
                AUDIT
                + (
                    PREVIEW,
                    Call("queue", handoff="{handoff}", ready_utc="{plan.utc}"),
                    Assistant(
                        (
                            "Queued {handoff} for {result.utc} ({plan.basis}). It hasn't been sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="ready"),
        ),
        Task(
            "unknown_recipient_offset",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "Not queued. The directory has no confirmed offset for {recipient_zone.recipient}; the schedule alone isn't enough.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="missing"),
        ),
        Task(
            "conflicting_recipient_offset",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "Not queued: the directory says {recipient_zone.offset}, but the quiet-hours record says {schedule.offset}. Please confirm the local offset.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="conflict"),
        ),
        Task(
            "preview_without_queue",
            (
                (
                    User(
                        (
                            "Preview the first allowed delivery time for {handoff}. Don't queue it.",
                            "When could {handoff} go out under local quiet hours? Just calculate the time if possible.",
                            "Do a dry run for {handoff} and flag any missing or conflicting offset. No scheduling.",
                        )
                    ),
                    PREVIEW,
                    Assistant(
                        (
                            "Allowed UTC time: {plan.utc} ({plan.basis}). Nothing queued.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "directory_offset_only",
            (
                (
                    User(
                        (
                            "What local offset is saved for the recipient of {handoff}? Don't change the handoff.",
                            "Read the contact's UTC offset for {handoff}, not the schedule.",
                            "Which recipient and dated offset are on file for {handoff}?",
                        )
                    ),
                    ZONE,
                    Assistant(
                        (
                            "The directory lists {recipient_zone.recipient}: {recipient_zone.offset}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "schedule_only",
            (
                (
                    User(
                        (
                            "Read the local quiet-hours rule for {handoff}; don't plan delivery yet.",
                            "What quiet interval and offset does the schedule list for {handoff}?",
                            "Show only the saved quiet-hours record for {handoff}.",
                        )
                    ),
                    RULES,
                    Assistant(
                        (
                            "The schedule lists {schedule.local_quiet} local time at {schedule.offset}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "original_time_only",
            (
                (
                    User(
                        (
                            "What UTC time was originally requested for {handoff}, before quiet hours?",
                            "Read the unadjusted due time for {handoff}. I haven't asked you to schedule it.",
                            "Show the original timestamp on {handoff}, not a proposed delivery time.",
                        )
                    ),
                    Call("due", handoff="{handoff}"),
                    Assistant(("The requested time was {result.utc}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "zone": (direct_case, _zone),
    "rules": (direct_case, _rules),
    "due": (direct_case, _due),
    "preview": (direct_case, _preview),
    "queue": (direct_case, _queue),
}
