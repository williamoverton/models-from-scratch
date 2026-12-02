"""Reconcile procedural events before marking an amateur-radio club minutes draft."""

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


_PROFILES = ("withdrawal", "vote", "other", "conflict", "incomplete")
_TOPICS = (
    "hall hire",
    "printing budget",
    "library display",
    "dues notice",
    "picnic date",
    "club plaque",
)
_WITHDRAWN = "withdrawn before vote"
_VOTED = "vote held"


def _records():
    rng = Random(70341)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * len(profiles)))
    for profile in profiles:
        motion, other, agenda, clerk, chair = (f"{next(refs):05X}" for _ in range(5))
        topic = rng.choice(_TOPICS)
        current = rng.choice(("pending", "unmarked", "decision to confirm"))
        draft = {"topic": topic, "status": current, "clerk": clerk, "chair": chair}
        outcome = rng.choice((_WITHDRAWN, _VOTED))
        event = {"motion": motion, "event": outcome}
        confirmation = dict(event)
        if profile == "withdrawal":
            event["event"] = confirmation["event"] = _WITHDRAWN
        elif profile == "vote":
            event["event"] = confirmation["event"] = _VOTED
        elif profile == "other":
            event = {"motion": other, "event": _WITHDRAWN}
            confirmation = dict(event)
        elif profile == "conflict":
            if rng.choice((True, False)):
                confirmation["motion"] = other
            else:
                confirmation["event"] = _VOTED if outcome == _WITHDRAWN else _WITHDRAWN
        else:
            event["event"] = rng.choice(
                ("discussion ended", "vote scheduled", "withdrawal requested")
            )
            confirmation = {"motion": motion, "event": "no procedural entry"}
        entry = {"motion": motion, "label": topic, "next": other}
        yield motion, (draft, event, confirmation, agenda, entry)


_DRAFTS = dict(_records())
_CLERK = {draft["clerk"]: event for draft, event, *_ in _DRAFTS.values()}
_CHAIR = {draft["chair"]: note for draft, _, note, *_ in _DRAFTS.values()}
_AGENDA = {ref: item for _, _, _, ref, item in _DRAFTS.values()}


def _branch(motion, event, note):
    if event["event"] not in (_WITHDRAWN, _VOTED) or note["event"] not in (
        _WITHDRAWN,
        _VOTED,
    ):
        return "incomplete"
    if event != note:
        return "conflict"
    if event["motion"] != motion:
        return "other"
    return "withdrawal" if event["event"] == _WITHDRAWN else "vote"


def _mark(motion, status):
    _, event, note, *_ = _DRAFTS[motion]
    if (
        _branch(motion, event, note) not in ("withdrawal", "vote")
        or status != event["event"]
    ):
        return {"status": "refused"}
    return {"draft_status": status}


def _cases(rng, count, *, branch=None):
    eligible = [
        {
            "motion": motion,
            "clerk": draft["clerk"],
            "chair": draft["chair"],
            "agenda": agenda,
        }
        for motion, (draft, event, note, agenda, _) in _DRAFTS.items()
        if branch is None or _branch(motion, event, note) == branch
    ]
    return rng.sample(eligible, count)


_UPDATE = User(
    (
        "For motion {motion}, set the minutes draft status only if the clerk log and chair sheet agree it was withdrawn before a vote or actually voted on. Do not change the signed minutes.",
        "Reconcile the linked clerk and chair records for {motion}. Mark withdrawal before vote or vote held in the draft only if both records support that result on this motion.",
        "Can you mark {motion} in the draft as withdrawn before a vote or voted on? Require matching clerk and chair evidence for that exact motion; leave the official copy alone.",
    )
)
_REPLIES = {
    "withdrawal": "Marked the draft withdrawn before vote. Both records identify {motion}; the signed minutes were not edited.",
    "vote": "Marked the draft vote held. Both records confirm a vote on {motion}; this does not record a vote outcome.",
    "other": "No change. The matching withdrawal is for {log.motion}, not {motion}.",
    "conflict": "No change: the clerk log says {log.event} for {log.motion}, but the chair sheet says {sheet.event} for {sheet.motion}.",
    "incomplete": "Draft unchanged. The clerk log says {log.event}; the chair sheet has no procedural entry for {motion}.",
}
_DRAFT = Call("draft", motion="{motion}", save_as="draft")


def _update(branch):
    steps = (
        _UPDATE,
        _DRAFT,
        Call("clerk", log="{draft.clerk}", save_as="log"),
        Call("chair", sheet="{draft.chair}", save_as="sheet"),
    )
    if branch in ("withdrawal", "vote"):
        steps += (Call("mark", motion="{motion}", status="{log.event}"),)
    return Task(
        branch,
        ((*steps, Assistant((_REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, call, reply):
    return Task(f"read_{tool}", ((User(prompts), call, Assistant((reply,))),), _cases)


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("draft", lambda motion: _DRAFTS[motion][0]),
        ("clerk", lambda log: _CLERK[log]),
        ("chair", lambda sheet: _CHAIR[sheet]),
        ("agenda", lambda agenda: _AGENDA[agenda]),
        ("mark", _mark),
    )
}
SCHEMA = Schema(
    id="amateur_radio_minutes_motion_withdrawal_status",
    offer_all_tools=True,
    tools=(
        Tool(
            "draft",
            ("read_motion_draft", "minutes_motion_entry"),
            (
                "Read draft status and links to procedural evidence.",
                "Find a draft motion and its clerk and chair references.",
            ),
            (Parameter(("motion", "motion_ref")),),
        ),
        Tool(
            "clerk",
            ("read_clerk_log", "clerk_event_extract"),
            (
                "Read the clerk's event and the motion it concerns.",
                "Inspect the clerical chronology entry.",
            ),
            (Parameter(("log", "clerk_ref")),),
        ),
        Tool(
            "chair",
            ("read_chair_sheet", "chair_event_record"),
            (
                "Read the chair's independent procedural entry.",
                "Retrieve the recorded event and motion from the chair sheet.",
            ),
            (Parameter(("sheet", "chair_ref")),),
        ),
        Tool(
            "agenda",
            ("read_agenda_slot", "motion_agenda_position"),
            (
                "Read agenda title and adjacent motion, not disposition.",
                "Look up the order and wording of a motion heading.",
            ),
            (Parameter(("agenda", "slot_ref")),),
        ),
        Tool(
            "mark",
            ("mark_draft_disposition", "set_minutes_draft_status"),
            (
                "Set only the specified motion's draft status.",
                "Record a verified procedural status in the unsigned draft.",
            ),
            (Parameter(("motion", "motion_ref")), Parameter(("status", "disposition"))),
        ),
    ),
    tasks=(
        *(_update(branch) for branch in _PROFILES),
        _lookup(
            "draft",
            (
                "What status is already in the draft for {motion}?",
                "Read the current draft disposition of motion {motion}, without reconciling it.",
                "How is {motion} marked in the unsigned minutes right now?",
            ),
            _DRAFT,
            "The draft for {draft.topic} lists {draft.status}.",
        ),
        _lookup(
            "clerk",
            (
                "Read the procedural entry in clerk log {clerk}.",
                "What event and motion number did the clerk put in {clerk}?",
                "Give me the chronology entry from {clerk}, not the chair's version.",
            ),
            Call("clerk", log="{clerk}"),
            "Clerk log: {result.event} for {result.motion}.",
        ),
        _lookup(
            "chair",
            (
                "Which motion and event are on chair sheet {chair}?",
                "Read only the chair's procedural record {chair}.",
                "What does the chair's entry {chair} say happened, and to which motion?",
            ),
            Call("chair", sheet="{chair}"),
            "Chair sheet: {result.event} for {result.motion}.",
        ),
        _lookup(
            "agenda",
            (
                "Give me the title and following motion at agenda slot {agenda}.",
                "Read {agenda} for the agenda order, not what passed.",
                "What was listed in {agenda}, and which motion came next?",
            ),
            Call("agenda", agenda="{agenda}"),
            "{result.label} ({result.motion}) was followed by {result.next}.",
        ),
    ),
)
