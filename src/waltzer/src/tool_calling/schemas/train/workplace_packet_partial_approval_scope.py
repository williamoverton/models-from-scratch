"""Release only explicitly cleared components under the requested version's policy."""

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


def _fixtures():
    rng = Random(77523)
    policy, reviews, gates, previews = {}, {}, {}, {}
    kinds = (
        "optional",
        "optional_held",
        "full",
        "required",
        "required_held",
        "conflict",
        "preview",
        "stale",
    )
    pools = {key: [] for key in (*kinds, "scope", "clear")}
    for kind in kinds:
        for _ in range(224):
            packet = f"P-{rng.randrange(1 << 36):09x}"
            previous = rng.randint(1, 45)
            version = previous + rng.randint(1, 8)
            key = packet, f"v{version}"
            old = packet, f"v{previous}"
            if kind in ("required", "required_held"):
                requirement = "required"
            elif kind in ("optional", "optional_held"):
                requirement = "optional"
            else:
                requirement = rng.choice(("required", "optional"))
            policy[key] = requirement
            policy[old] = "required" if requirement == "optional" else "optional"
            appendix = (
                "pending" if kind in ("optional", "required", "preview") else "approved"
            )
            scope = (
                rng.choice(("draft only", "preview only"))
                if kind == "preview"
                else "release"
            )
            reviews[key] = (
                old[1] if kind == "stale" else key[1],
                scope,
                "approved",
                appendix,
            )
            reviews[old] = (
                old[1],
                "release",
                "approved",
                rng.choice(("approved", "pending")),
            )
            gates[key] = (
                "hold" if kind == "conflict" else "clear",
                "hold" if kind in ("optional_held", "required_held") else "clear",
            )
            gates[old] = ("clear", rng.choice(("clear", "hold")))
            previews[key] = (
                rng.choice(
                    ("Room layout", "Staff briefing", "Team schedule", "Workshop plan")
                ),
                rng.choice(("Setup notes", "Q&A", "Floor map", "Attendance guide")),
            )
            row = {"packet": packet, "version": key[1]}
            pools[kind].append(row)
            if kind == "full":
                pools["clear"].append(row)
            elif kind == "required_held":
                pools["required"].append(row)
            elif kind in ("preview", "stale"):
                pools["scope"].append(row)
    return policy, reviews, gates, previews, pools


POLICIES, REVIEWS, GATES, PREVIEWS, POOLS = _fixtures()


def _cases(rng, count, *, pool):
    yield from (rng.choice(POOLS[pool]) for _ in range(count))


def _approvals(packet, version):
    reviewed, scope, core, appendix = REVIEWS[packet, version]
    return {"version": reviewed, "scope": scope, "core": core, "appendix": appendix}


def _policy(packet, version):
    return {"core": "required", "appendix": POLICIES[packet, version]}


def _gate(packet, version):
    core, appendix = GATES[packet, version]
    return {"core": core, "appendix": appendix}


def _preview(packet, version):
    core, appendix = PREVIEWS[packet, version]
    return {"core": core, "appendix": appendix, "visibility": "local preview"}


def _release(packet, version, parts):
    key = packet, version
    reviewed, scope, core, appendix = REVIEWS[key]
    core_gate, appendix_gate = GATES[key]
    if (
        reviewed != version
        or scope != "release"
        or core != "approved"
        or core_gate != "clear"
    ):
        return {"status": "blocked"}
    appendix_allowed = appendix == "approved" and appendix_gate == "clear"
    if parts == "core" and POLICIES[key] == "optional":
        return {"released": "core"}
    if parts == "core+appendix" and appendix_allowed:
        return {"released": "core and appendix"}
    return {"status": "blocked"}


RELEASE = User(
    (
        "If approved and allowed by policy, prepare the local release manifest for {packet} {version}. Leave out any optional, uncleared appendix.",
        "Release {packet} {version} locally only if the recorded approvals and release checks permit it. Do not include an uncleared optional appendix.",
        "For {packet} {version}, write the local release manifest if authorized. Include only cleared pieces and honor this version's requirements.",
    )
)
AUDIT = User(
    (
        "Compare core approval and release-register status for {packet} {version}; audit only.",
        "Does the independent register corroborate the core approval for {packet} {version}? Don't release.",
        "Check the core signoff against the release gate for {packet} {version}. No changes.",
    )
)
APPROVAL = Call("approval", packet="{packet}", version="{version}", save_as="review")
POLICY = Call("policy", packet="{packet}", version="{version}", save_as="rules")
GATE = Call("gate", packet="{packet}", version="{version}", save_as="register")


def _task(task_id, pool, *trace):
    return Task(task_id, (trace,), partial(_cases, pool=pool))


def _release_task(kind):
    if kind == "scope":
        tail = (
            Assistant(
                (
                    "The signoff names {review.version} with scope '{review.scope}'. It doesn't authorize a release of {version}; nothing was released.",
                )
            ),
        )
    elif kind == "required":
        tail = (
            POLICY,
            GATE,
            Assistant(
                (
                    "The appendix is {rules.appendix}. Its signoff is {review.appendix} and its register status is {register.appendix}. It needs approval and clearance, so nothing was released.",
                )
            ),
        )
    elif kind == "conflict":
        tail = (
            POLICY,
            GATE,
            Assistant(
                (
                    "The core is signed off, but the release register has a core {register.core}. Nothing was released.",
                )
            ),
        )
    else:
        parts = "core+appendix" if kind == "full" else "core"
        reply = {
            "optional": "Local release manifest: {result.released} only. The optional appendix is still pending.",
            "optional_held": "Local release manifest: {result.released} only. The optional appendix is approved but on hold in the register.",
            "full": "Local release manifest: {result.released}. Both components were cleared for {version}.",
        }[kind]
        tail = (
            POLICY,
            GATE,
            Call("release", packet="{packet}", version="{version}", parts=parts),
            Assistant((reply,)),
        )
    return _task(f"release_{kind}", kind, RELEASE, APPROVAL, *tail)


def _audit_task(kind):
    reply = (
        "The core is {review.core} and the release register shows {register.core}. I didn't release anything."
        if kind == "clear"
        else "The core is {review.core}, but the register shows {register.core}. Those records conflict; I didn't release anything."
    )
    return _task(f"audit_{kind}", kind, AUDIT, APPROVAL, GATE, Assistant((reply,)))


PACKET = Parameter(("packet", "bundle"))
VERSION = Parameter(("version", "edition"))
SCHEMA = Schema(
    id="workplace_packet_partial_approval_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "approval",
            ("component_signoffs", "read_component_approval"),
            (
                "Read component decisions and their exact version and scope.",
                "Look up the version and scope named by a signoff.",
            ),
            (PACKET, VERSION),
        ),
        Tool(
            "policy",
            ("version_release_policy", "required_packet_parts"),
            (
                "Read the required and optional parts for this version.",
                "Check which pieces the version's release rule requires.",
            ),
            (PACKET, VERSION),
        ),
        Tool(
            "gate",
            ("release_register", "component_release_holds"),
            (
                "Read independent release holds by component and version.",
                "Check the register for component-level blockers.",
            ),
            (PACKET, VERSION),
        ),
        Tool(
            "preview",
            ("preview_packet", "preview_component_list"),
            (
                "Read component titles for local preview only.",
                "Show draft contents without preparing a release.",
            ),
            (PACKET, VERSION),
        ),
        Tool(
            "release",
            ("write_release_manifest", "record_local_release"),
            (
                "Record a local release of 'core' or 'core+appendix' if cleared.",
                "Write a local manifest for cleared parts: 'core' or 'core+appendix'.",
            ),
            (PACKET, VERSION, Parameter(("parts", "included_components"))),
        ),
    ),
    tasks=(
        *(
            _release_task(kind)
            for kind in (
                "optional",
                "optional_held",
                "full",
                "required",
                "conflict",
                "scope",
            )
        ),
        *(_audit_task(kind) for kind in ("clear", "conflict")),
        _task(
            "policy_only",
            "optional",
            User(
                (
                    "Is the appendix mandatory for {packet} {version}? Just read the rule.",
                    "Look up which components are required for {packet} {version}.",
                    "Tell me the release requirements for {packet} {version}, not the signoff status.",
                )
            ),
            POLICY,
            Assistant(
                (
                    "For {version}, the core is {rules.core} and the appendix is {rules.appendix}.",
                )
            ),
        ),
        _task(
            "preview_only",
            "preview",
            User(
                (
                    "Preview the component titles of {packet} {version}; don't release.",
                    "Show only the titles in the draft of {packet} {version}.",
                    "Give me a private local preview of what {packet} {version} contains.",
                )
            ),
            Call("preview", packet="{packet}", version="{version}"),
            Assistant(
                (
                    "Local preview: {result.core} (core), {result.appendix} (appendix). Nothing released.",
                )
            ),
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("approval", _approvals),
        ("policy", _policy),
        ("gate", _gate),
        ("preview", _preview),
        ("release", _release),
    )
}
