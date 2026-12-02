"""Keep a shared plot's contact designation separate from roster authority."""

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


def _ref(value):
    return f"{value:08x}"


def authority(plot):
    rng = Random(f"authority:{plot}")
    lead, co, viewer = (_ref(n) for n in rng.sample(range(2**32), 3))
    return {
        "lead": lead,
        "co_steward": co,
        "viewer": viewer,
        "designated_contact": rng.choice((lead, co)),
    }


def policy(plot):
    rng = Random(f"edit-windows:{plot}")
    return {
        "contact_roles": "lead or co-steward",
        "roster_roles": "lead only",
        "contact_edits": rng.choice(("open", "open", "paused")),
        "roster_invites": rng.choice(("open", "open", "paused")),
    }


def contact(plot):
    roster = authority(plot)
    rng = Random(f"published-directory:{plot}")
    return {"published_contact": rng.choice((roster["lead"], roster["co_steward"]))}


def change_contact(plot, actor, steward):
    roster = authority(plot)
    stewards = (roster["lead"], roster["co_steward"])
    if (
        actor not in stewards
        or steward not in stewards
        or steward == roster["designated_contact"]
        or policy(plot)["contact_edits"] != "open"
    ):
        return {"status": "refused"}
    return {"status": "changed", "contact": steward}


def invite(plot, actor, nominee):
    roster = authority(plot)
    if (
        actor != roster["lead"]
        or nominee in roster.values()
        or policy(plot)["roster_invites"] != "open"
    ):
        return {"status": "refused"}
    return {"status": "invited", "nominee": nominee}


def _cases(intent, branch=None):
    def cases(rng, count):
        seen = set()
        while len(seen) < count:
            plot = _ref(rng.getrandbits(32))
            if plot in seen:
                continue
            roster, rules = authority(plot), policy(plot)
            role = rng.choice(("lead", "co_steward", "viewer"))
            alternate = (
                roster["co_steward"]
                if roster["designated_contact"] == roster["lead"]
                else roster["lead"]
            )
            nominee = _ref(rng.getrandbits(32))
            if nominee in roster.values():
                continue
            if intent == "contact":
                outcome = (
                    "role"
                    if role == "viewer"
                    else "paused"
                    if rules["contact_edits"] == "paused"
                    else "open"
                )
            elif intent == "invite":
                outcome = (
                    "role"
                    if role != "lead"
                    else "paused"
                    if rules["roster_invites"] == "paused"
                    else "open"
                )
            elif intent == "audit":
                outcome = (
                    "match"
                    if contact(plot)["published_contact"]
                    == roster["designated_contact"]
                    else "mismatch"
                )
            else:
                outcome = None
            if outcome != branch:
                continue
            seen.add(plot)
            yield {
                "plot": plot,
                "actor": roster[role],
                "alternate": alternate,
                "nominee": nominee,
            }

    return cases


_CONTACT = User(
    (
        "I'm {actor}. Set the contact on {plot} to {alternate} if my role and the edit window allow it. Don't touch membership.",
        "For {plot}, change only the contact to {alternate} as {actor}, provided I have permission and contact edits are open.",
        "Please make {alternate} the contact for {plot}. My ID is {actor}; check my role and whether contact changes are open first.",
    )
)
_INVITE = User(
    (
        "I'm {actor}. Invite {nominee} to the roster on {plot} if my role and the invite window allow it. Keep the same contact.",
        "Use my ID {actor} to invite {nominee} as a steward on {plot}, provided I have permission and roster invites are open.",
        "Please send {nominee} a roster invite for {plot} as {actor} if both my role and the invite window permit it.",
    )
)
_AUDIT = User(
    (
        "Does the published contact for {plot} agree with the roster's designation? Don't fix anything.",
        "Compare the directory contact for {plot} with the official roster contact, without making an edit.",
        "Audit the contact on {plot}: is the public directory showing the same steward as the roster?",
    )
)
_ROSTER = Call("authority", save_as="roster", plot="{plot}")
_POLICY = Call("policy", save_as="rules", plot="{plot}")
_DIRECTORY = Call("contact", save_as="directory", plot="{plot}")


def _change(intent, branch, steps, answer):
    prompt = _CONTACT if intent == "contact" else _INVITE
    return Task(
        f"{intent}_{branch}",
        ((prompt, _ROSTER, _POLICY, *steps, Assistant((answer,))),),
        _cases(intent, branch),
    )


def _audit(branch, answer):
    return Task(
        f"directory_{branch}",
        ((_AUDIT, _DIRECTORY, _ROSTER, Assistant((answer,))),),
        _cases("audit", branch),
    )


SCHEMA = Schema(
    "garden_plot_shared_steward_authority",
    (
        Tool(
            "authority",
            ("get_plot_roster", "read_steward_roles"),
            (
                "Read the official roster roles and designated contact.",
                "Find the plot lead, co-steward, viewer and roster contact.",
            ),
            (Parameter(("plot", "plot_id")),),
        ),
        Tool(
            "policy",
            ("plot_edit_policy", "read_steward_edit_rules"),
            (
                "Check role requirements and the separate contact and invite windows.",
                "Read who can edit what and which edits are open on a plot.",
            ),
            (Parameter(("plot", "plot_code")),),
        ),
        Tool(
            "contact",
            ("get_public_plot_contact", "read_garden_directory"),
            (
                "Read the contact currently published in the garden directory.",
                "Check the public plot contact independently of the roster.",
            ),
            (Parameter(("plot", "plot_id")),),
        ),
        Tool(
            "change_contact",
            ("set_plot_contact", "switch_roster_contact"),
            (
                "Designate an existing steward as contact without changing membership.",
                "Change just the plot contact on behalf of the actor.",
            ),
            (
                Parameter(("plot", "plot_id")),
                Parameter(("actor", "acting_id")),
                Parameter(("steward", "new_contact")),
            ),
        ),
        Tool(
            "invite",
            ("invite_plot_steward", "send_roster_invite"),
            (
                "Send a roster invitation as the lead without changing the contact.",
                "Invite a nominee to join the plot roster on behalf of the actor.",
            ),
            (
                Parameter(("plot", "plot_id")),
                Parameter(("actor", "acting_id")),
                Parameter(("nominee", "invitee")),
            ),
        ),
    ),
    (
        _change(
            "contact",
            "open",
            (
                Call(
                    "change_contact",
                    save_as="receipt",
                    plot="{plot}",
                    actor="{actor}",
                    steward="{alternate}",
                ),
            ),
            "Set {receipt.contact} as contact. The roster membership didn't change.",
        ),
        _change(
            "contact",
            "role",
            (),
            "{actor} is a viewer, not a steward. I left the contact alone.",
        ),
        _change(
            "contact",
            "paused",
            (),
            "Your role allows contact edits, but this plot's contact window is paused. No change.",
        ),
        _change(
            "invite",
            "open",
            (
                Call(
                    "invite",
                    save_as="receipt",
                    plot="{plot}",
                    actor="{roster.lead}",
                    nominee="{nominee}",
                ),
            ),
            "Invited {receipt.nominee} to join the roster; the designated contact is unchanged.",
        ),
        _change(
            "invite",
            "role",
            (),
            "Only lead {roster.lead} can invite someone to this roster. I didn't send an invite.",
        ),
        _change(
            "invite",
            "paused",
            (),
            "You're the lead, but roster invitations are paused for this plot. I didn't send one.",
        ),
        _audit(
            "match",
            "Yes. The roster and the public directory both show {roster.designated_contact}.",
        ),
        _audit(
            "mismatch",
            "No. The roster designates {roster.designated_contact}, but the directory shows {directory.published_contact}. I left them as-is.",
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "Which contact and roster edits are allowed on {plot} right now?",
                            "Read the role rules and open edit windows for {plot}; don't edit it.",
                            "Show who can switch contacts or invite members on {plot}, and whether each is open.",
                        )
                    ),
                    _POLICY,
                    Assistant(
                        (
                            "Contact: {rules.contact_roles}; edits {rules.contact_edits}. Roster invites: {rules.roster_roles}; {rules.roster_invites}.",
                        )
                    ),
                ),
            ),
            _cases("policy"),
        ),
        Task(
            "unclear_handoff",
            (
                (
                    User(
                        (
                            "Can you help with a handoff for the contact on {plot}?",
                            "Someone else should probably take contact duty for {plot}. Can you help?",
                            "I'm considering a contact change on {plot}. What do you need?",
                        )
                    ),
                    _ROSTER,
                    Assistant(
                        (
                            "The designated contact is {roster.designated_contact}. Who should take over, and are you authorizing the change? I haven't made one.",
                        )
                    ),
                ),
            ),
            _cases("handoff"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "authority": (direct_case, authority),
    "policy": (direct_case, policy),
    "contact": (direct_case, contact),
    "change_contact": (direct_case, change_contact),
    "invite": (direct_case, invite),
}
