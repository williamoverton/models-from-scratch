"""Assign scoped draft and review owners from matching club records."""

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


_PROFILES = (
    "verified",
    "readback_differs",
    "wrong_drafter",
    "wrong_reviewer",
    "incomplete",
)
_ITEMS = (
    "hall booking note",
    "dues reminder",
    "visitor leaflet",
    "library display blurb",
    "picnic notice",
)
_NAMES = ("Jo Ellis", "Sam Ford", "Lee Shaw", "Ari Park", "Drew Bell", "Kit Cole")


def _records():
    rng = Random(31106)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 7 * len(profiles)))
    for profile in profiles:
        action, slip, register, receipt, drafter, reviewer, namesake = (
            f"{next(refs):05X}" for _ in range(7)
        )
        draft_name, review_name = rng.sample(_NAMES, 2)
        if rng.choice((True, False)):
            review_name = draft_name
        entry = {"item": rng.choice(_ITEMS), "slip": slip, "register": register}
        assignment = {
            "draft": drafter,
            "review": reviewer,
            "draft_name": draft_name,
            "review_name": review_name,
        }
        roles = {
            "draft": drafter,
            "review": reviewer,
            "draft_name": draft_name,
            "review_name": review_name,
        }
        seen = {"draft": drafter, "review": reviewer}
        if profile == "wrong_drafter":
            roles["draft"] = namesake
        elif profile == "wrong_reviewer":
            roles["review"] = namesake
        elif profile == "incomplete":
            missing = rng.choice(("draft", "review"))
            record = rng.choice((assignment, roles))
            record[missing] = "unassigned"
            record[f"{missing}_name"] = "not recorded"
        elif profile == "readback_differs":
            if rng.choice((True, False)):
                seen["draft"], seen["review"] = seen["review"], seen["draft"]
            else:
                seen[rng.choice(("draft", "review"))] = "missing"
        else:
            name_field = rng.choice(("draft_name", "review_name"))
            first, last = roles[name_field].split()
            roles[name_field] = f"{first[0]}. {last}"
        yield action, (entry, assignment, roles, receipt, seen)


def _evidence_issue(slip, roles):
    if any(
        "unassigned" in (record["draft"], record["review"]) for record in (slip, roles)
    ):
        return "incomplete"
    if slip["draft"] != roles["draft"]:
        return "wrong_drafter"
    if slip["review"] != roles["review"]:
        return "wrong_reviewer"
    return None


_ACTIONS = dict(_records())
_SLIPS = {entry["slip"]: slip for entry, slip, *_ in _ACTIONS.values()}
_ROLES = {entry["register"]: roles for entry, _, roles, *_ in _ACTIONS.values()}
_READBACK = {
    receipt: seen
    for _, slip, roles, receipt, seen in _ACTIONS.values()
    if _evidence_issue(slip, roles) is None
}


def _branch(slip, roles, seen):
    issue = _evidence_issue(slip, roles)
    if issue is not None:
        return issue
    return (
        "verified"
        if all(slip[scope] == seen[scope] for scope in ("draft", "review"))
        else "readback_differs"
    )


def _set(action, drafter, reviewer):
    _, slip, roles, receipt, _ = _ACTIONS[action]
    if _evidence_issue(slip, roles) is not None or (drafter, reviewer) != (
        slip["draft"],
        slip["review"],
    ):
        return {"status": "refused"}
    return {"receipt": receipt}


def _cases(rng, count, *, branch=None):
    eligible = [
        {"action": action, "slip_ref": entry["slip"], "register": entry["register"]}
        for action, (entry, slip, roles, _, seen) in _ACTIONS.items()
        if branch is None or _branch(slip, roles, seen) == branch
    ]
    return rng.sample(eligible, count)


def _receipt_cases(rng, count):
    return [{"receipt": receipt} for receipt in rng.sample(list(_READBACK), count)]


_UPDATE = User(
    (
        "For action {action}, enter separate drafting and reviewing owners in the draft only if the assignment slip and role register match by member ID for both. Verify the two saved entries.",
        "Record who drafts and who reviews {action}, but only when both scopes have matching IDs on the slip and in the register. Check the saved scopes separately afterward.",
        "Set the draft and review owners for {action} only on matching role evidence from the slip and register; names alone won't do. Read back both entries if you save them.",
    )
)
_ACTION = Call("action", action="{action}", save_as="entry")
_REPLIES = {
    "verified": "Verified separate entries: drafting {saved.draft}, reviewing {saved.review}.",
    "readback_differs": "The save returned a receipt, but the separate entries do not verify. Expected draft {slip.draft} and review {slip.review}; read back draft {saved.draft} and review {saved.review}.",
    "wrong_drafter": "No change. Both drafting records say {slip.draft_name}, but the slip gives {slip.draft} and the register gives {roles.draft}.",
    "wrong_reviewer": "No change. The reviewing name {slip.review_name} matches, but the slip gives {slip.review} and the register gives {roles.review}.",
    "incomplete": "No change. Both scopes need confirmed owners. Slip: draft {slip.draft}, review {slip.review}; register: draft {roles.draft}, review {roles.review}.",
}


def _update(branch):
    steps = (
        _UPDATE,
        _ACTION,
        Call("slip", slip="{entry.slip}", save_as="slip"),
        Call("register", register="{entry.register}", save_as="roles"),
    )
    if branch in ("verified", "readback_differs"):
        steps += (
            Call(
                "set",
                action="{action}",
                drafter="{slip.draft}",
                reviewer="{slip.review}",
                save_as="write",
            ),
            Call("readback", receipt="{write.receipt}", save_as="saved"),
        )
    return Task(
        branch,
        ((*steps, Assistant((_REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, call, reply, cases=_cases):
    return Task(f"inspect_{tool}", ((User(prompts), call, Assistant((reply,))),), cases)


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("action", lambda action: _ACTIONS[action][0]),
        ("slip", lambda slip: _SLIPS[slip]),
        ("register", lambda register: _ROLES[register]),
        ("set", _set),
        ("readback", lambda receipt: _READBACK[receipt]),
    )
}
SCHEMA = Schema(
    id="amateur_radio_minutes_action_owner_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "action",
            ("read_minutes_action", "action_evidence_links"),
            (
                "Read draft action and its assignment evidence links.",
                "Locate the action's slip and role register.",
            ),
            (Parameter(("action", "action_ref")),),
        ),
        Tool(
            "slip",
            ("read_assignment_slip", "action_owner_nomination"),
            (
                "Read both scoped assignments on the slip.",
                "Get the slip's draft and review member IDs.",
            ),
            (Parameter(("slip", "assignment_ref")),),
        ),
        Tool(
            "register",
            ("read_role_register", "minutes_role_evidence"),
            (
                "Read drafting and reviewing identities from the independent register.",
                "Get scoped member IDs certified in the role register.",
            ),
            (Parameter(("register", "register_ref")),),
        ),
        Tool(
            "set",
            ("save_draft_action_owners", "write_scoped_owners"),
            (
                "Save distinct drafting and reviewing fields on a draft action.",
                "Enter both scoped owner IDs and return a read-back receipt.",
            ),
            (
                Parameter(("action", "action_ref")),
                Parameter(("drafter", "draft_member")),
                Parameter(("reviewer", "review_member")),
            ),
        ),
        Tool(
            "readback",
            ("read_saved_owner_slots", "inspect_scoped_owner_receipt"),
            (
                "Read separate stored owner fields against a save receipt.",
                "Inspect observed drafting and reviewing entries for a receipt.",
            ),
            (Parameter(("receipt", "save_ref")),),
        ),
    ),
    tasks=(
        *(_update(branch) for branch in _PROFILES),
        _lookup(
            "action",
            (
                "What work item and evidence links are on action {action}?",
                "Find the assignment slip and role register refs for {action}.",
                "Give me the draft action {action} and pointers to its owner records.",
            ),
            _ACTION,
            "{entry.item}: assignment slip {entry.slip}, role register {entry.register}.",
        ),
        _lookup(
            "slip",
            (
                "Who is down to draft and review on assignment slip {slip_ref}?",
                "Read both scopes from slip {slip_ref} without setting owners.",
                "Get the draft and review member IDs as written on {slip_ref}.",
            ),
            Call("slip", slip="{slip_ref}"),
            "Slip: drafting {result.draft}, reviewing {result.review}.",
        ),
        _lookup(
            "register",
            (
                "Which draft and review IDs are certified in role register {register}?",
                "Read the scoped role evidence in {register}, not the assignment slip.",
                "Who is registered to draft and to review in {register}?",
            ),
            Call("register", register="{register}"),
            "Register: drafting {result.draft}, reviewing {result.review}.",
        ),
        _lookup(
            "receipt",
            (
                "Read the separate drafting and reviewing fields saved for receipt {receipt}.",
                "What actually shows in each owner field on receipt {receipt}?",
                "Give me the stored draft owner and review owner for {receipt}.",
            ),
            Call("readback", receipt="{receipt}"),
            "Stored: drafting {result.draft}, reviewing {result.review}.",
            _receipt_cases,
        ),
    ),
)
