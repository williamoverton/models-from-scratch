"""Keep operational handoff readiness separate from permission to post notes."""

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

_AUDIENCES = (
    "incoming facilitators",
    "room volunteers",
    "session hosts",
    "conversation mentors",
)
_APPROVED = (
    "Put the spare prompt cards by the welcome desk.",
    "Leave the opening round at ten minutes.",
    "Start with pairs before moving to tables.",
    "Bring a spare set of language signs.",
    "Use the side entrance for room setup.",
)


def _fixtures():
    rng = Random(88427)
    masks = [mask for mask in range(8) for _ in range(196)]
    rng.shuffle(masks)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(masks) * 6))
    handoffs, grants, shifts = {}, {}, {}
    for mask in masks:
        handoff, grant, shift, incoming, alternate, receipt = (
            f"{next(refs):06X}" for _ in range(6)
        )
        destination, alternative = rng.sample(_AUDIENCES, 2)
        status = (
            "accepted" if mask & 1 else rng.choice(("awaiting acceptance", "paused"))
        )
        approved_for = destination if mask & 2 else alternative
        permission = "approved excerpt" if mask & 4 else "no release"
        handoffs[handoff] = (
            {"status": status, "assignee": incoming, "shift": shift, "grant": grant},
            destination,
            receipt,
        )
        grants[grant] = (
            {"audience": approved_for, "scope": permission},
            rng.choice(_APPROVED),
        )
        shifts[shift] = {
            "on_duty": rng.choice((incoming, incoming, alternate)),
            "start": rng.choice(("Mon 18:00", "Wed 17:30", "Thu 19:00", "Sat 10:00")),
        }
    return handoffs, grants, shifts


_HANDOFFS, _GRANTS, _SHIFTS = _fixtures()


def _handoff(handoff):
    return _HANDOFFS[handoff][0]


def _grant(grant):
    return _GRANTS[grant][0]


def _shift(shift):
    return _SHIFTS[shift]


def _allowed(scope, audience):
    return scope["audience"] == audience and scope["scope"] == "approved excerpt"


def _preview(grant, audience):
    scope, excerpt = _GRANTS[grant]
    if not _allowed(scope, audience):
        return {"preview": "No excerpt authorized for this audience"}
    return {"preview": excerpt}


def _post(handoff, grant, audience):
    state, _, receipt = _HANDOFFS[handoff]
    if (
        state["status"] != "accepted"
        or grant != state["grant"]
        or not _allowed(_grant(grant), audience)
    ):
        return {"status": "not posted"}
    # No private notes exist in the fixture; only a separately approved excerpt can be posted.
    return {"status": "posted", "receipt": receipt}


def _cases(rng, count, *, branch=None, preview_allowed=None):
    pool = []
    for handoff, (state, audience, _) in _HANDOFFS.items():
        grant, shift = state["grant"], state["shift"]
        allowed = _allowed(_grant(grant), audience)
        route = (
            "waiting"
            if state["status"] != "accepted"
            else "post"
            if allowed
            else "scope"
        )
        if (
            branch is not None
            and route != branch
            or preview_allowed is not None
            and allowed != preview_allowed
        ):
            continue
        pool.append(
            {
                "handoff": handoff,
                "audience": audience,
                "grant": grant,
                "shift": shift,
                "audit": "agrees with"
                if state["assignee"] == _SHIFTS[shift]["on_duty"]
                else "differs from",
            }
        )
    return rng.sample(pool, count)


HANDOFF = Parameter(("handoff", "transfer_ref"))
GRANT = Parameter(("grant", "release_record"))
AUDIENCE = Parameter(("audience", "recipient_group"))
STATE = Call("handoff", handoff="{handoff}", save_as="state")
SCOPE = Call("grant", grant="{state.grant}", save_as="permission")
SHARE = User(
    (
        "Post only the approved excerpt for handoff {handoff} to {audience}, and only if the handoff is accepted and that group is authorized. Otherwise don't post.",
        "For handoff {handoff}, share just the cleared note excerpt with {audience} if both acceptance and permission are on file. If either is missing, leave it alone.",
        "Has {handoff} been accepted, and may {audience} receive its excerpt? Post the excerpt only if both are true; never send the full notes.",
    )
)
PREVIEW = User(
    (
        "Preview only what release {grant} allows {audience} to see. Don't post anything.",
        "Under grant {grant}, can I preview the note excerpt for {audience}? No delivery.",
        "Show the authorized excerpt for {audience} from {grant} if permitted; otherwise say it's unavailable. Keep this private and don't post.",
    )
)

SIMULATIONS = {
    "handoff": (direct_case, _handoff),
    "grant": (direct_case, _grant),
    "shift": (direct_case, _shift),
    "preview": (direct_case, _preview),
    "post": (direct_case, _post),
}

SCHEMA = Schema(
    id="language_exchange_facilitator_handoff_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "handoff",
            ("read_facilitator_handoff", "handoff_status"),
            (
                "Read acceptance, assignee, shift and note-grant reference.",
                "Find the transfer's operational state and linked records.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "grant",
            ("read_handoff_release_scope", "get_note_permission"),
            (
                "Read who may receive a note excerpt and the permitted scope.",
                "Find note-release metadata without returning note content.",
            ),
            (GRANT,),
        ),
        Tool(
            "shift",
            ("read_facilitator_shift", "get_duty_roster"),
            (
                "Read the independent duty roster for a shift.",
                "Find the scheduled facilitator and shift start.",
            ),
            (Parameter(("shift", "duty_ref")),),
        ),
        Tool(
            "preview",
            ("preview_safe_handoff_excerpt", "get_releasable_note_text"),
            (
                "Preview only an excerpt authorized for the supplied audience.",
                "Show shareable text for one recipient group without posting.",
            ),
            (GRANT, AUDIENCE),
        ),
        Tool(
            "post",
            ("post_handoff_excerpt", "publish_approved_note"),
            (
                "Post the approved excerpt after verifying acceptance and audience permission.",
                "Send only the cleared note excerpt for an accepted handoff.",
            ),
            (HANDOFF, GRANT, AUDIENCE),
        ),
    ),
    tasks=(
        Task(
            "post_accepted_and_allowed",
            (
                (
                    SHARE,
                    STATE,
                    SCOPE,
                    Call(
                        "post",
                        handoff="{handoff}",
                        grant="{state.grant}",
                        audience="{audience}",
                    ),
                    Assistant(
                        (
                            "Posted only the approved excerpt to {audience}. Receipt {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="post"),
        ),
        Task(
            "do_not_post_pending",
            (
                (
                    SHARE,
                    STATE,
                    SCOPE,
                    Assistant(
                        (
                            "Nothing posted. Handoff {handoff} is {state.status}, not accepted. The grant lists {permission.audience} with scope: {permission.scope}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="waiting"),
        ),
        Task(
            "do_not_post_outside_scope",
            (
                (
                    SHARE,
                    STATE,
                    SCOPE,
                    Assistant(
                        (
                            "Nothing posted. The handoff is accepted, but the grant lists {permission.audience} with scope '{permission.scope}', so it doesn't authorize an excerpt for {audience}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="scope"),
        ),
        Task(
            "preview_authorized_excerpt",
            (
                (
                    PREVIEW,
                    Call("preview", grant="{grant}", audience="{audience}"),
                    Assistant(
                        ("Approved preview: {result.preview} Nothing was posted.",)
                    ),
                ),
            ),
            partial(_cases, preview_allowed=True),
        ),
        Task(
            "preview_unavailable_excerpt",
            (
                (
                    PREVIEW,
                    Call("preview", grant="{grant}", audience="{audience}"),
                    Assistant(("{result.preview}. Nothing was posted.",)),
                ),
            ),
            partial(_cases, preview_allowed=False),
        ),
        Task(
            "inspect_scope",
            (
                (
                    User(
                        (
                            "Which audience and note-release scope are recorded in {grant}? No note text or posting.",
                            "Read the scope metadata for grant {grant}; I haven't picked a recipient. Don't display the excerpt.",
                            "Give me the audience and permission level on note grant {grant}. Metadata only.",
                        )
                    ),
                    Call("grant", grant="{grant}"),
                    Assistant(
                        (
                            "Recorded audience: {result.audience}. Scope: {result.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_assignment",
            (
                (
                    User(
                        (
                            "From duty roster {shift}, check whether the scheduled facilitator matches handoff {handoff}'s assignee.",
                            "Compare the person on duty for {shift} with the assignee of handoff {handoff}. Don't change either record.",
                            "Does shift {shift}'s roster agree with facilitator handoff {handoff} about who is assigned?",
                        )
                    ),
                    Call("shift", shift="{shift}", save_as="duty"),
                    STATE,
                    Assistant(
                        (
                            "Shift {shift} lists {duty.on_duty}, which {audit} handoff {handoff}'s assignee {state.assignee}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
