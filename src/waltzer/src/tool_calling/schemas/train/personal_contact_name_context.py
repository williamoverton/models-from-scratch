"""Use a contact's audience-specific form of address in draft text only."""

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


FORMS = {
    "Priya Das": {"group": "Dr. Das", "one-to-one": "Pia"},
    "Avery Bell": {"group": "Avery Bell", "one-to-one": "Ave"},
    "Robin Kwan": {"group": "Coach Kwan", "one-to-one": "Robbie"},
    "Marisol Chen": {"group": "M. Chen", "one-to-one": "Sol"},
    "Ellis Ford": {"group": "Ellis Ford", "one-to-one": "El"},
}


def _drafts():
    rng = Random(9348)
    rows = {}
    for i, key in enumerate(rng.sample(range(1000, 10000), 660)):
        contact = rng.choice(tuple(FORMS))
        audience, other = rng.sample(("group", "one-to-one"), 2)
        branch = ("match", "missing", "conflict")[i % 3]
        roster = other if branch == "conflict" else audience
        reader_count = rng.randint(2, 8) if roster == "group" else 1
        # An absent approval is for this audience; it says nothing about the other one.
        omitted = audience if branch == "missing" else None
        greeting = rng.choice(("Hello,", "Good morning,", "Greetings,"))
        rows[f"GL{key}"] = (contact, audience, reader_count, omitted, greeting, branch)
    return rows


DRAFTS = _drafts()


def _envelope(draft):
    contact, audience, *_ = DRAFTS[draft]
    return {"addressee": contact, "audience": audience}


def _roster(draft):
    count = DRAFTS[draft][2]
    return {"audience": "group" if count > 1 else "one-to-one"}


def _form(draft, audience):
    contact, _, _, omitted, *_ = DRAFTS[draft]
    name = None if audience == omitted else FORMS[contact].get(audience)
    return {"form": name or "not approved"}


def _salutation(draft):
    return {"line": DRAFTS[draft][4]}


def _stage(draft, audience, form):
    _, declared, *_ = DRAFTS[draft]
    roster = _roster(draft)["audience"]
    approved = _form(draft, audience)["form"]
    if (
        audience != declared
        or audience != roster
        or approved == "not approved"
        or form != approved
    ):
        return {"status": "blocked"}
    return {"status": "drafted", "line": f"Dear {form},"}


def _cases(rng, count, branch=None):
    pool = tuple(
        draft for draft, row in DRAFTS.items() if branch is None or row[-1] == branch
    )
    for draft in rng.sample(pool, count):
        yield {"draft": draft, "audience": rng.choice(("group", "one-to-one"))}


DRAFT = Parameter(("draft", "message_draft"))
AUDIENCE = Parameter(("audience", "visibility"))
ENVELOPE = Call("envelope", draft="{draft}", save_as="mail")
ROSTER = Call("roster", draft="{draft}", save_as="readers")
FORM = Call(
    "form", draft="{draft}", audience="{readers.audience}", save_as="preference"
)
GREET = User(
    (
        "On {draft}, confirm the visible audience against the recipient roster. Stage just a greeting with the addressee's approved form for that audience. If either check fails, leave it alone. No contact edits or sending.",
        "Use the audience-approved name in the greeting of {draft}, only if the envelope and roster agree and a form is on file. Stage an unsent greeting change, not a contact update.",
        "Please draft a salutation change for {draft} after verifying its audience in both records. Use only a form approved for those readers; don't send or change any saved identity names.",
    )
)
AUDIT = (GREET, ENVELOPE, ROSTER)

SCHEMA = Schema(
    id="personal_contact_name_context",
    offer_all_tools=True,
    tools=(
        Tool(
            "envelope",
            ("read_greeting_envelope", "draft_address_context"),
            (
                "Read the addressee and declared audience from the draft.",
                "Check draft address metadata, not recipient membership.",
            ),
            (DRAFT,),
        ),
        Tool(
            "roster",
            ("read_reader_scope", "greeting_roster_audience"),
            (
                "Read actual audience scope from the recipient roster.",
                "Classify the saved readers as group or one-to-one.",
            ),
            (DRAFT,),
        ),
        Tool(
            "form",
            ("lookup_address_form", "read_scoped_preference"),
            (
                "Look up the addressee's approved name for one audience only.",
                "Read the greeting preference scoped to group or one-to-one.",
            ),
            (DRAFT, AUDIENCE),
        ),
        Tool(
            "salutation",
            ("read_current_greeting", "preview_saved_salutation"),
            (
                "Read the existing salutation, not the contact's preferred name.",
                "Preview the greeting currently in the draft.",
            ),
            (DRAFT,),
        ),
        Tool(
            "stage",
            ("stage_draft_salutation", "apply_greeting_to_copy"),
            (
                "Use the approved form in an unsent greeting revision only.",
                "Draft a salutation for a verified audience; don't edit identity records.",
            ),
            (DRAFT, AUDIENCE, Parameter(("form", "preferred_address"))),
        ),
    ),
    tasks=(
        Task(
            "verified_preference",
            (
                AUDIT
                + (
                    FORM,
                    Call(
                        "stage",
                        draft="{draft}",
                        audience="{readers.audience}",
                        form="{preference.form}",
                    ),
                    Assistant(
                        (
                            "Staged this greeting for the verified {readers.audience} audience: {result.line} No contact records changed, and nothing was sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="match"),
        ),
        Task(
            "no_audience_preference",
            (
                AUDIT
                + (
                    FORM,
                    Assistant(
                        (
                            "I left the draft alone. No greeting form is approved for the {readers.audience} audience.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="missing"),
        ),
        Task(
            "audience_disagreement",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "No change: the envelope says {mail.audience}, but the recipient roster says {readers.audience}. Please confirm who will see it.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="conflict"),
        ),
        Task(
            "read_specified_preference",
            (
                (
                    User(
                        (
                            "For the addressee of {draft}, what form can I use in a {audience} greeting? Don't stage one.",
                            "Look up the {audience} greeting preference for {draft}'s addressee, without changing the draft.",
                            "Check what name, if any, is approved for a {audience} greeting to the addressee of {draft}.",
                        )
                    ),
                    Call("form", draft="{draft}", audience="{audience}"),
                    Assistant(
                        ("Approved form for a {audience} greeting: {result.form}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_existing_greeting",
            (
                (
                    User(
                        (
                            "Read the opening greeting already in {draft}, without editing it.",
                            "What's the saved salutation in {draft}? I don't want a proposed replacement.",
                            "Show the current greeting line of {draft}, not the contact record.",
                        )
                    ),
                    Call("salutation", draft="{draft}"),
                    Assistant(("The current greeting is: {result.line}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_visible_recipients",
            (
                (
                    User(
                        (
                            "Who can see {draft}, a group or just the addressee? Check the recipient roster before I decide on wording.",
                            "Check whether the saved readers of {draft} are one-to-one or group. Don't draft a greeting yet.",
                            "I don't know how public {draft} is. Check the recipient list and leave the text alone.",
                        )
                    ),
                    ROSTER,
                    Assistant(
                        (
                            "The roster shows a {readers.audience} audience. I haven't staged a greeting.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_declared_context",
            (
                (
                    User(
                        (
                            "What addressee and audience does the envelope for {draft} declare? Just read it.",
                            "Show the address label and intended audience on {draft} itself, not the reader roster.",
                            "Read the draft envelope of {draft} before I choose a form of address.",
                        )
                    ),
                    ENVELOPE,
                    Assistant(
                        (
                            "The envelope names {mail.addressee} with {mail.audience} visibility.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "envelope": (direct_case, _envelope),
    "roster": (direct_case, _roster),
    "form": (direct_case, _form),
    "salutation": (direct_case, _salutation),
    "stage": (direct_case, _stage),
}
