"""Keep classroom handling observations separate from effective card revisions."""

from functools import partial
from hashlib import blake2s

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


TEXTS = (
    "Return the replica to the numbered tray.",
    "Keep the group card beside the display mat.",
    "Place the replica on the blue display mat.",
    "Keep the picture key with the replica set.",
)
PROPOSED = (
    "Use the picture key on the station card.",
    "Return the replica to the tray marked for this lesson.",
    "Keep the group card in the tray pocket.",
    "Place the replica on the display mat labeled for this station.",
)
NOTES = (
    "The mat number was hard to read from the front table.",
    "Two groups looked for the tray number on the picture key.",
    "The group card slipped under the display mat.",
    "The tray and station use different color names.",
    "The picture key was easier to find beside the blank worksheets.",
)


def _draw(key):
    return blake2s(key.encode()).digest()


def _version(mark):
    return f"v{1 + mark % 4}"


def _card(card):
    version, text = _draw(f"effective:{card}")[:2]
    return {"revision": _version(version), "wording": TEXTS[text % len(TEXTS)]}


def _posted(card):
    version, text = _draw(f"station:{card}")[:2]
    return {"revision": _version(version), "wording": TEXTS[text % len(TEXTS)]}


def _approval(permit):
    mark, version, text, *scope = _draw(f"approval:{permit}")
    return {
        "card": f"C-{bytes(scope[:3]).hex()}",
        "base": _version(version),
        "wording": PROPOSED[text % len(PROPOSED)],
        "decision": "signed" if mark % 4 else "draft",
    }


def _authorized(card, permit):
    approval = _approval(permit)
    return (
        approval["decision"] == "signed"
        and approval["card"] == card
        and approval["base"] == _card(card)["revision"]
    )


def _publish(card, permit, base):
    if not _authorized(card, permit) or base != _card(card)["revision"]:
        return {"status": "not published"}
    return {"status": "effective", "revision": f"v{int(base[1:]) + 1}"}


def _append(card, note):
    ref = _draw(f"observation:{card}:{note}")[:3].hex()
    return {"observation": f"N-{ref}", "status": "appended, not effective"}


def _copies_match(card, _permit):
    return _card(card) == _posted(card)


def _cases(rng, count, *, condition=None, expected=None):
    for _ in range(count):
        while True:
            permit = f"P-{rng.getrandbits(24):06x}"
            card = (
                _approval(permit)["card"]
                if rng.randrange(3)
                else f"C-{rng.getrandbits(24):06x}"
            )
            if condition is None or condition(card, permit) == expected:
                yield {"card": card, "permit": permit, "note": rng.choice(NOTES)}
                break


CARD = Parameter(("card", "card_ref"))
PERMIT = Parameter(("permit", "approval_ref"))
EFFECTIVE = Call("effective", card="{card}", save_as="current")
POSTED = Call("posted", card="{card}", save_as="station")
APPROVAL = Call("approval", permit="{permit}", save_as="authorization")
REVISE = User(
    (
        "Make the wording from {permit} effective on {card} only if the approval is signed for this card and its current revision. Otherwise leave the card as is.",
        "For {card}, publish the revision documented in {permit} if the signed record covers this card and the active revision; don't update it on a draft or scope mismatch.",
        "Check the active revision of {card} against {permit}. Apply its wording only with a signature and a matching card and base revision.",
    )
)
VERIFY = User(
    (
        "Does the station copy of {card} match the effective revision and wording? Compare them, but don't fix either copy.",
        "Check the posted {card} against the official card, including text as well as revision number. Report without editing.",
        "For {card}, verify that the displayed revision and wording match the effective record. Just report what you see.",
    )
)

SCHEMA = Schema(
    id="education_collection_handling_card_revision",
    offer_all_tools=True,
    tools=(
        Tool(
            "effective",
            ("read_effective_card", "get_active_handling_card"),
            (
                "Read the official effective handling card revision and wording.",
                "Get the currently active instruction text and version for one card.",
            ),
            (CARD,),
        ),
        Tool(
            "posted",
            ("inspect_station_card", "read_posted_copy"),
            (
                "Read the separately observed revision and wording on the station copy.",
                "Inspect the displayed card without assuming it matches the official one.",
            ),
            (CARD,),
        ),
        Tool(
            "approval",
            ("read_revision_authorization", "get_card_approval"),
            (
                "Read the proposed wording, signed status, card and approved base revision.",
                "Look up the scope and wording of a handling-card approval record.",
            ),
            (PERMIT,),
        ),
        Tool(
            "append",
            ("append_card_observation", "log_handling_note"),
            (
                "Append an observation to the card's notes without changing effective instructions.",
                "Save a classroom note separately from the active handling-card text.",
            ),
            (CARD, Parameter(("note", "observation_text"))),
        ),
        Tool(
            "publish",
            ("publish_handling_revision", "activate_approved_card"),
            (
                "Make approved wording effective for the matching card and expected base revision.",
                "Publish the wording in the signed approval if its scope and base still match.",
            ),
            (CARD, PERMIT, Parameter(("base", "expected_revision"))),
        ),
    ),
    tasks=(
        Task(
            "authorized_revision",
            (
                (
                    REVISE,
                    EFFECTIVE,
                    APPROVAL,
                    Call(
                        "publish",
                        card="{card}",
                        permit="{permit}",
                        base="{current.revision}",
                    ),
                    Assistant(
                        (
                            "Published {card} at {result.revision}: {authorization.wording} The station copy was not updated.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_authorized, expected=True),
        ),
        Task(
            "unsupported_revision",
            (
                (
                    REVISE,
                    EFFECTIVE,
                    APPROVAL,
                    Assistant(
                        (
                            "No revision was published. {permit} is {authorization.decision} for {authorization.card} at {authorization.base}; publishing required signed approval for {card} at {current.revision}.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_authorized, expected=False),
        ),
        Task(
            "append_observation",
            (
                (
                    User(
                        (
                            "Append this observation to {card}, not to the instructions: {note}",
                            "Log a classroom note on {card} and leave the effective card alone. Note: {note}",
                            "Keep {card} as it is. Add this to its observation log: {note}",
                        )
                    ),
                    Call("append", card="{card}", note="{note}"),
                    Assistant(
                        (
                            "Added observation {result.observation}. The effective card was not changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_before_proposing",
            (
                (
                    User(
                        (
                            "We might revise {card}, but I don't have replacement wording. What does the effective card say now?",
                            "Before I draft a change for {card}, show me the official wording and revision.",
                            "Look up the current effective text of {card}; there is no approved update to apply.",
                        )
                    ),
                    EFFECTIVE,
                    Assistant(
                        (
                            "{card} is at {current.revision}: {current.wording} No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_approval_scope",
            (
                (
                    User(
                        (
                            "Is {permit} signed, and which card and base revision does it cover? Don't publish.",
                            "Open {permit} and report its approval status and scope; I am not asking for an update.",
                            "Look up the card revision record {permit}, including its proposed text. Read only.",
                        )
                    ),
                    APPROVAL,
                    Assistant(
                        (
                            "{permit} is {authorization.decision} for {authorization.card} at {authorization.base}. Proposed wording: {authorization.wording} Nothing was published.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "station_matches",
            (
                (
                    VERIFY,
                    POSTED,
                    EFFECTIVE,
                    Assistant(
                        (
                            "The station and effective records match at {current.revision}: {current.wording} Neither copy was changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_copies_match, expected=True),
        ),
        Task(
            "station_differs",
            (
                (
                    VERIFY,
                    POSTED,
                    EFFECTIVE,
                    Assistant(
                        (
                            "The station copy is {station.revision}: {station.wording} The effective copy is {current.revision}: {current.wording} They differ; nothing was changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_copies_match, expected=False),
        ),
    ),
)

SIMULATIONS = {
    "effective": (direct_case, _card),
    "posted": (direct_case, _posted),
    "approval": (direct_case, _approval),
    "append": (direct_case, _append),
    "publish": (direct_case, _publish),
}
