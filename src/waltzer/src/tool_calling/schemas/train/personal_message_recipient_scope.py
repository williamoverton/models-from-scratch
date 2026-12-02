"""Keep private source text out of a fictional group draft."""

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

GROUPS = ("Birch Circle", "North Crew", "Juniper Team", "Lake Table")
PEOPLE = ("Maren", "Lio", "Della", "Sima", "Arden")


def _notes():
    rng = Random(4581)
    rows = {}
    for i, key in enumerate(rng.sample(range(1000, 10000), 660)):
        group, alternate = rng.sample(GROUPS, 2)
        person = rng.choice(PEOPLE)
        public = rng.choice(
            (
                "Saturday's meetup is on.",
                "The venue is unchanged.",
                "Bring a spare notebook.",
            )
        )
        private = rng.choice(
            (
                "I need a short break before joining.",
                "Please keep my travel plans between us.",
                "I'll explain why I need a different ride later.",
            )
        )
        branch = ("both", "group", "conflict")[i % 3]
        approved_group = alternate if branch == "conflict" else group
        approved_private = "not granted" if branch == "group" else person
        rows[f"NS{key}"] = (
            group,
            person,
            approved_group,
            approved_private,
            public,
            private,
            branch,
        )
    return rows


NOTES = _notes()


def _route(note):
    group, person, *_ = NOTES[note]
    return {"group": group, "private": person}


def _approval(note):
    _, _, group, person, *_ = NOTES[note]
    return {"public_for": group, "private_for": person}


def _public(note):
    return {"text": NOTES[note][4]}


def _draft_view(note, view, audience):
    group, person, approved_group, approved_private, public, private, _ = NOTES[note]
    if view == "public" and audience == group == approved_group:
        return {"audience": audience, "text": public}
    if view == "private" and audience == person == approved_private:
        return {"audience": audience, "text": private}
    return None


def _stage(note, view, audience):
    draft = _draft_view(note, view, audience)
    return (
        {"audience": draft["audience"], "status": "drafted"}
        if draft
        else {"status": "blocked"}
    )


def _classify(audience):
    return {
        "kind": "group"
        if audience in GROUPS
        else "one person"
        if audience in PEOPLE
        else "unknown"
    }


def _cases(rng, count, branch=None):
    pool = tuple(
        note for note, row in NOTES.items() if branch is None or row[-1] == branch
    )
    for note in rng.sample(pool, count):
        yield {"note": note, "audience": rng.choice(NOTES[note][:2])}


NOTE = Parameter(("note", "source_note"))
AUDIENCE = Parameter(("audience", "recipient"))
ROUTE = Call("route", note="{note}", save_as="routing")
APPROVAL = Call("approval", note="{note}", save_as="consent")
REVIEW = User(
    (
        "For {note}, compare routing with the sharing approvals. If the group matches, draft its public view and separately draft the private view only for the approved matching person. Don't send or quote private text here.",
        "Check the addresses against consent for {note}. If the group is confirmed, stage its public copy plus a separate one-to-one copy only if that person's approved. Nothing sent; keep private wording out of this chat.",
        "Make separate unsent drafts from {note} where authorized: verify the group first and stop if it doesn't match consent. Include a separate private draft only with matching individual approval; don't repeat its contents here.",
    )
)
AUDIT = (REVIEW, ROUTE, APPROVAL)
GROUP = Call(
    "stage",
    note="{note}",
    view="public",
    audience="{routing.group}",
    save_as="group_draft",
)
PRIVATE = Call(
    "stage",
    note="{note}",
    view="private",
    audience="{routing.private}",
    save_as="private_draft",
)

SCHEMA = Schema(
    id="personal_message_recipient_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "route",
            ("read_note_routing", "note_recipients"),
            (
                "Read the planned group and individual routes for a note.",
                "Look up destination labels without checking consent.",
            ),
            (NOTE,),
        ),
        Tool(
            "approval",
            ("read_share_approval", "note_consent"),
            (
                "Read approved recipients for each view from the consent ledger.",
                "Look up public and private sharing permission.",
            ),
            (NOTE,),
        ),
        Tool(
            "public",
            ("preview_public_note", "read_group_copy"),
            (
                "Read the note's public text only; no draft.",
                "Preview the shareable excerpt without staging it.",
            ),
            (NOTE,),
        ),
        Tool(
            "stage",
            ("stage_note_view", "draft_scoped_view"),
            (
                "Stage an approved public or private view for its audience; never send.",
                "Prepare one unsent view for a confirmed recipient.",
            ),
            (NOTE, Parameter(("view", "copy_kind")), AUDIENCE),
        ),
        Tool(
            "classify",
            ("read_audience_kind", "classify_destination"),
            (
                "Identify a directory label as a group or a person.",
                "Check the kind of audience, not its permissions.",
            ),
            (AUDIENCE,),
        ),
    ),
    tasks=(
        Task(
            "two_views",
            (
                AUDIT
                + (
                    GROUP,
                    PRIVATE,
                    Assistant(
                        (
                            "Staged a public draft for {group_draft.audience} and a separate private draft for {private_draft.audience}. Neither was sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="both"),
        ),
        Task(
            "public_view_only",
            (
                AUDIT
                + (
                    GROUP,
                    Assistant(
                        (
                            "Staged only the public draft for {group_draft.audience}. There's no approval for the individual copy; nothing was sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="group"),
        ),
        Task(
            "group_scope_conflict",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "I stopped without drafting: routing lists {routing.group}, but the public approval is for {consent.public_for}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="conflict"),
        ),
        Task(
            "public_preview",
            (
                (
                    User(
                        (
                            "Read just the public wording in {note}; don't draft anything.",
                            "What's in the group-safe excerpt of {note}? Just preview it.",
                            "Show me the shareable text from {note}, not the individual note.",
                        )
                    ),
                    Call("public", note="{note}"),
                    Assistant(("Public excerpt: {result.text}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unresolved_audience",
            (
                (
                    User(
                        (
                            "Someone asked me for the private part of {note}, but I don't know who should get it. What routes are listed?",
                            "Which audiences are on {note}? I'm not sure which person the request means; don't pick one for me.",
                            "Before drafting from {note}, show me its recipient labels. I haven't authorized a copy.",
                        )
                    ),
                    ROUTE,
                    Assistant(
                        (
                            "The listed group is {routing.group}; the individual route is {routing.private}. I haven't drafted or shared anything.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "permission_only",
            (
                (
                    User(
                        (
                            "Read the sharing approval for {note}; don't make a draft.",
                            "Who, if anyone, is approved for each view of {note}?",
                            "Check the ledger for {note}, not the planned recipient list.",
                        )
                    ),
                    APPROVAL,
                    Assistant(
                        (
                            "Public approval: {consent.public_for}. Private approval: {consent.private_for}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audience_kind",
            (
                (
                    User(
                        (
                            "Is {audience} a person or a group in the address book?",
                            "Classify the destination label {audience} before I choose a view.",
                            "Look up whether {audience} names one person or a group.",
                        )
                    ),
                    Call("classify", audience="{audience}"),
                    Assistant(("The directory lists {audience} as {result.kind}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "route": (direct_case, _route),
    "approval": (direct_case, _approval),
    "public": (direct_case, _public),
    "stage": (direct_case, _stage),
    "classify": (direct_case, _classify),
}
