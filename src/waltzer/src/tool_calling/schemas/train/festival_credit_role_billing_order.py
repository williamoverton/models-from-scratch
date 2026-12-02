"""Keep role sequence, contributor sequence and joint-billing groups distinct."""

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


ROLES = ("Direction", "Production", "Editing", "Sound", "Music", "Camera")
NAMES = (
    "A. Bell",
    "L. Díaz",
    "M. Imai",
    "T. Khan",
    "M. Li",
    "S. Ng",
    "J. Okafor",
    "R. Shah",
    "F. Yu",
)
CHANGES = ("exact", "roles", "contributors", "split")


def _group_sequence(groups):
    return " / ".join(" + ".join(group) for group in groups)


def _text(rows):
    return "; ".join(f"{role}: {_group_sequence(groups)}" for role, groups in rows)


def _layout(rows, change):
    if change == "roles":
        return rows[::-1]
    role, (first, second) = rows[0]
    if change == "contributors":
        return ((role, (second, first)), rows[1])
    if change == "split":
        return ((role, tuple((name,) for name in first) + (second,)), rows[1])
    return rows


def _fixtures():
    rng = Random(81107)
    keys = iter(rng.sample(range(0x10000000, 0xFFFFFFFF), 5 * 224 * 3))
    entries, receipts, proofs, live = {}, {}, {}, {}
    groups = {kind: [] for kind in (*CHANGES, "hold", "live_match", "live_diff")}
    for _ in range(224):
        # The public export is sampled separately from the proof.
        public_versions = rng.sample((*CHANGES, "exact"), 5)
        for kind, public_change in zip(
            (*CHANGES, "hold"), public_versions, strict=True
        ):
            film, edition, receipt = (f"{next(keys):08x}" for _ in range(3))
            role, other = rng.sample(ROLES, 2)
            a, b, c, d = rng.sample(NAMES, 4)
            rows = ((role, ((a, b), (c,))), (other, ((d,),)))
            approved = _text(rows)
            candidate = _text(_layout(rows, kind))
            entries[film] = (edition, rows)
            proofs[edition] = (candidate, kind == "hold", receipt)
            receipts[receipt] = (film, edition)
            live[film] = _text(_layout(rows, public_change))
            groups[kind].append(film)
            groups["live_match" if live[film] == approved else "live_diff"].append(film)
    return entries, receipts, proofs, live, groups


ENTRIES, RECEIPTS, PROOFS, LIVE, POOLS = _fixtures()


def _approved(film):
    edition, rows = ENTRIES[film]
    return {"edition": edition, "billing": _text(rows)}


def _proof(edition):
    candidate, held, receipt = PROOFS[edition]
    return {
        "billing": candidate,
        "press": "held" if held else "clear",
        "receipt": receipt,
    }


def _publish(receipt):
    film, edition = RECEIPTS[receipt]
    candidate, held, _ = PROOFS[edition]
    if held or candidate != _text(ENTRIES[film][1]):
        return {"status": "refused"}
    return {"status": "published"}


def _public(film):
    return {"billing": LIVE[film]}


def _groups(film, role):
    rows = dict(ENTRIES[film][1])
    return (
        {"groups": _group_sequence(rows[role])}
        if role in rows
        else {"status": "no approved role"}
    )


def _cases(rng, count, *, kinds):
    for film in rng.sample([film for kind in kinds for film in POOLS[kind]], count):
        edition, rows = ENTRIES[film]
        role, _ = rng.choice(rows)
        yield {"film": film, "edition": edition, "role": role}


def _task(id, user, calls, reply, *kinds):
    return Task(
        id, ((user, *calls, Assistant((reply,))),), partial(_cases, kinds=kinds)
    )


PUBLISH = User(
    (
        "Publish the billing proof for film {film} only if the press is clear and role order, contributor order, and joint groups match the signed layout. In both layouts, / separates groups and + joins names.",
        "For {film}, compare the proof to signed billing before publishing. Require a clear press and identical role and contributor sequence, keeping + groups intact (the / separates groups).",
        "Send {film}'s billing to press only if the proof matches signed roles, ordered contributors and joint groups exactly, and the press isn't held. Read + as joint and / as successive groups.",
    )
)
VERIFY = User(
    (
        "Does the public billing for {film} match the signed layout, including + joint groups and / group order?",
        "Compare the published credit order for {film} to the approved order. Keep + groups together and / groups in sequence.",
        "Without editing {film}, verify public roles and contributor groups against the signed layout (+ joins; / separates).",
    )
)
APPROVED = Call("approved", film="{film}", save_as="source")
PROOF = Call("proof", edition="{source.edition}", save_as="proof_data")
PUBLIC = Call("public", film="{film}", save_as="printed")
FILM = Parameter(("film", "entry_id"))
EDITION = Parameter(("edition", "billing_revision"))
SCHEMA = Schema(
    "festival_credit_role_billing_order",
    (
        Tool(
            "approved",
            ("read_signed_billing", "approved_credit_layout"),
            (
                "Read the signed role and contributor sequence and its edition.",
                "Get approved billing, including joint groups, for a film.",
            ),
            (FILM,),
        ),
        Tool(
            "proof",
            ("inspect_billing_proof", "preview_credit_edition"),
            (
                "Read an edition's proof, press state and release receipt.",
                "Preview typeset billing and press status without publishing.",
            ),
            (EDITION,),
        ),
        Tool(
            "publish",
            ("publish_billing_proof", "release_credit_edition"),
            (
                "Publish the exact proof bound to a release receipt.",
                "Send the receipted billing proof to press.",
            ),
            (Parameter(("receipt", "proof_receipt")),),
        ),
        Tool(
            "public",
            ("read_public_billing", "get_printed_credit_order"),
            (
                "Read the actual public billing independently of the proof.",
                "Fetch published role and contributor order for a film.",
            ),
            (FILM,),
        ),
        Tool(
            "groups",
            ("read_signed_role_groups", "get_approved_role_contributors"),
            (
                "Read ordered contributor groups for one approved role.",
                "Get the selected role's signed solo and joint billing groups.",
            ),
            (FILM, Parameter(("role", "credit_role"))),
        ),
    ),
    (
        _task(
            "publish_approved",
            PUBLISH,
            (APPROVED, PROOF, Call("publish", receipt="{proof_data.receipt}")),
            "Role sequence and ordered contributor groups match the signed layout. The proof is {result.status}.",
            "exact",
        ),
        _task(
            "retain_role_order",
            PUBLISH,
            (APPROVED, PROOF),
            "I didn't publish. The proof reverses the roles even though the contributors within each role are unchanged.",
            "roles",
        ),
        _task(
            "retain_contributor_order",
            PUBLISH,
            (APPROVED, PROOF),
            "I didn't publish. The roles are in order, but the proof moves the first role's joint group behind the solo contributor.",
            "contributors",
        ),
        _task(
            "retain_joint_group",
            PUBLISH,
            (APPROVED, PROOF),
            "I didn't publish. The first role's joint group was split, even though the names still appear in the same order.",
            "split",
        ),
        _task(
            "press_hold",
            PUBLISH,
            (APPROVED, PROOF),
            "The proof matches, but the press is {proof_data.press}. I didn't publish it.",
            "hold",
        ),
        _task(
            "proof_only",
            User(
                (
                    "Pull the billing proof for edition {edition}, without sending it to press.",
                    "Show me what's typeset for {edition} and whether the press is held.",
                    "Read edition {edition}'s proof and press state; don't publish.",
                )
            ),
            (Call("proof", edition="{edition}"),),
            "Proof: {result.billing}. Press: {result.press}.",
            *CHANGES,
            "hold",
        ),
        _task(
            "verify_match",
            VERIFY,
            (PUBLIC, APPROVED),
            "The public billing matches the signed role order and contributor groups.",
            "live_match",
        ),
        _task(
            "verify_difference",
            VERIFY,
            (PUBLIC, APPROVED),
            "The public billing differs from the signed role or contributor layout. I changed nothing.",
            "live_diff",
        ),
        _task(
            "role_groups_only",
            User(
                (
                    "Which groups are billed for {role} on film {film}, in signed order?",
                    "Read the approved contributor sequence just for {role} on {film}. Keep any joint group intact.",
                    "For {film}, show the ordered solo and joint groups for {role}. I don't need other roles or the proof.",
                )
            ),
            (Call("groups", film="{film}", role="{role}"),),
            "{role}: {result.groups}. A plus joins names in the same group; slashes separate groups.",
            *CHANGES,
            "hold",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("approved", _approved),
        ("proof", _proof),
        ("publish", _publish),
        ("public", _public),
        ("groups", _groups),
    )
}
