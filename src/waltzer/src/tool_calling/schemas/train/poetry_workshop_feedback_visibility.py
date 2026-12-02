"""Keep fictional workshop feedback within its consented audience."""

from functools import partial
from itertools import product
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


def _fixtures():
    rng = Random(6134)
    notes = (
        "Tighten the refrain",
        "Keep the broken rhyme",
        "Read the last line aloud",
        "Try a quieter opening",
        "Split the long stanza",
        "Keep the weather image",
        "Cut the second question",
        "Move the river image",
    )
    places = ("Orchard", "Marsh", "Yew", "Moor", "Quarry", "Jetty", "Dune", "Hollow")
    lines = range(1, 17)
    keys = rng.sample(range(10000, 99999), len(notes) * len(places) * len(lines))
    receipts = rng.sample(range(1 << 40), len(keys))
    group_grants = [True, False] * (len(keys) // 2)
    rng.shuffle(group_grants)
    for key, receipt, group, (idea, place, line) in zip(
        keys, receipts, group_grants, product(notes, places, lines)
    ):
        note = f"Line {line}: {idea.lower()}."
        grants = (group, rng.choice((True, False)))
        shares = tuple(a for a, grant in zip(("group", "facilitator"), grants) if grant)
        credit = rng.choice(("allowed", "withheld"))
        group_copy = (
            note if rng.randrange(4) else rng.choice(("", "Make the title plainer"))
        )
        yield f"F{key}", (note, place, shares, credit, group_copy, f"{receipt:010x}")


_RECORDS = dict(_fixtures())
_RECEIPTS = {
    record[5]: record[4] for record in _RECORDS.values() if "group" in record[2]
}


def _cases(rng, count, *, group_granted=None):
    refs = [
        ref
        for ref, (_, _, shares, credit, _, _) in _RECORDS.items()
        if group_granted is None
        or (group_granted and "group" in shares)
        or (
            not group_granted
            and "group" not in shares
            and ("facilitator" in shares or credit == "allowed")
        )
    ]
    for ref in rng.sample(refs, count):
        room = _RECORDS[ref][1]
        yield {
            "feedback": ref,
            "room": room,
            "audience": rng.choice(("facilitator", "group")),
        }


def _scope(feedback, audience):
    shares = _RECORDS[feedback][2]
    return {"permission": "permitted" if audience in shares else "not permitted"}


def _credit(feedback):
    return {"attribution": _RECORDS[feedback][3]}


def _room(feedback):
    return {"room": _RECORDS[feedback][1], "default": "private; grants are explicit"}


def _preview(feedback):
    note, _, shares, _, _, receipt = _RECORDS[feedback]
    if "group" not in shares:
        return {"status": "not prepared"}
    return {"receipt": receipt, "excerpt": note}


def _check(receipt, excerpt):
    # The stored proof copy is separate from the consent-safe source excerpt.
    proof = _RECEIPTS.get(receipt)
    if proof != excerpt:
        return {"handoff": "proof differs; withhold handoff"}
    return {"handoff": f"verified excerpt: {proof}"}


F = Parameter(("feedback", "note_ref"))
A = Parameter(("audience", "reader_group"))
SCOPE = Call("scope", feedback="{feedback}", audience="{audience}", save_as="scope")
GROUP = Call("scope", feedback="{feedback}", audience="group", save_as="scope")
CREDIT = Call("credit", feedback="{feedback}", save_as="credit")
ROOM = Call("room", feedback="{feedback}", save_as="room_info")
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("scope", _scope),
        ("credit", _credit),
        ("room", _room),
        ("preview", _preview),
        ("check", _check),
    )
}
HANDOFF = User(
    (
        "For {room} note {feedback}, check group consent, preview an anonymous excerpt if allowed, and verify the proof. Don't send it.",
        "Draft but don't deliver a group handoff for {feedback} in {room}. Check consent first, keep credit off, and compare the proof.",
        "Please check that {feedback} ({room}) can go to the group. If allowed, make an uncredited preview and check its proof, with no release.",
    )
)

SCHEMA = Schema(
    "poetry_workshop_feedback_visibility",
    (
        Tool(
            "scope",
            ("read_feedback_scope", "note_sharing"),
            (
                "Read whether an audience may see the note.",
                "Look up sharing consent for a facilitator or group.",
            ),
            (F, A),
        ),
        Tool(
            "credit",
            ("read_credit_grant", "note_attribution"),
            (
                "Read the independent attribution permission.",
                "Look up consent to credit the source, not consent to share the note.",
            ),
            (F,),
        ),
        Tool(
            "room",
            ("read_room_defaults", "workshop_baseline"),
            (
                "Read the default privacy rule for the note's room.",
                "Get the workshop baseline, not grants on a note.",
            ),
            (F,),
        ),
        Tool(
            "preview",
            ("preview_group_excerpt", "draft_anonymous_handoff"),
            (
                "Preview a permitted excerpt without credit or delivery.",
                "Draft an anonymous group handoff; do not share it.",
            ),
            (F,),
        ),
        Tool(
            "check",
            ("compare_group_proof", "verify_handoff_copy"),
            (
                "Compare an independent group proof against the expected excerpt.",
                "Return anonymous proof text only when verified; do not send.",
            ),
            (
                Parameter(("receipt", "proof_ticket")),
                Parameter(("excerpt", "expected_text")),
            ),
        ),
    ),
    (
        Task(
            "audience",
            (
                (
                    User(
                        (
                            "For {room} feedback {feedback}, check whether the {audience} may see it. Don't forward the note.",
                            "Does {feedback} in {room} allow the {audience} to read it? Just check permission.",
                            "Check {audience} access to note {feedback} ({room}). No handoff.",
                        )
                    ),
                    SCOPE,
                    Assistant(("Access for the {audience} is {scope.permission}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "credit",
            (
                (
                    User(
                        (
                            "For note {feedback} in {room}, has the contributor agreed to be credited? Don't quote or identify them.",
                            "Check credit consent on {room} note {feedback}; I don't need the note itself.",
                            "Before we credit the source, look up attribution permission for {feedback} in {room}. Report consent only.",
                        )
                    ),
                    CREDIT,
                    Assistant(("Attribution is {credit.attribution}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "baseline",
            (
                (
                    User(
                        (
                            "What's the default privacy rule in the room for {feedback} ({room})? Don't look up a grant.",
                            "I haven't asked for release. For {room} note {feedback}, tell me the room baseline only.",
                            "Use {feedback} to check {room}'s default visibility, not whether this note has an exception.",
                        )
                    ),
                    ROOM,
                    Assistant(
                        ("{room_info.room}: {room_info.default}. No handoff prepared.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "separate_grants",
            (
                (
                    User(
                        (
                            "Can the group read {room} note {feedback}, and is attribution separately allowed? No text or names.",
                            "Check {feedback} ({room}) for group sharing and for credit consent. Don't share anything.",
                            "For {room} feedback {feedback}, give me the group and attribution permissions separately.",
                        )
                    ),
                    GROUP,
                    CREDIT,
                    Assistant(
                        (
                            "Group sharing: {scope.permission}. Attribution: {credit.attribution}. No handoff made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "visibility_map",
            (
                (
                    User(
                        (
                            "Is {room} note {feedback} private, or can the facilitator or group see it? Check both grants without quoting it.",
                            "For feedback {feedback} in {room}, tell me who can read it: facilitator, group, or neither. No handoff.",
                            "Check whether {feedback} ({room}) is private-only by looking at both facilitator and group grants. Don't copy it.",
                        )
                    ),
                    Call(
                        "scope",
                        feedback="{feedback}",
                        audience="facilitator",
                        save_as="facilitator",
                    ),
                    GROUP,
                    Assistant(
                        (
                            "Facilitator: {facilitator.permission}; group: {scope.permission}. Without either grant, it remains private.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "handoff_proof",
            (
                (
                    HANDOFF,
                    GROUP,
                    Call("preview", feedback="{feedback}", save_as="preview"),
                    Call(
                        "check",
                        receipt="{preview.receipt}",
                        excerpt="{preview.excerpt}",
                        save_as="proof",
                    ),
                    Assistant(
                        (
                            "Anonymous preview {preview.receipt}: {proof.handoff}. Nothing sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, group_granted=True),
        ),
        Task(
            "handoff_denied",
            (
                (
                    HANDOFF,
                    GROUP,
                    Assistant(
                        (
                            "Group sharing is {scope.permission}. I didn't retrieve an excerpt or prepare a handoff.",
                        )
                    ),
                ),
            ),
            partial(_cases, group_granted=False),
        ),
    ),
    offer_all_tools=True,
)
