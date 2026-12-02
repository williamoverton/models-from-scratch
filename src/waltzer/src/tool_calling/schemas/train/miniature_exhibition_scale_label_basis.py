"""Use a designated principal object's scale or retain all listed scales."""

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


DENOMINATORS = (12, 24, 48, 72, 87, 120, 144)
POLICY = "Use the designated object's scale. With no principal, list all distinct scales in denominator order. Never guess a required unknown scale."


def _label_text(scales, principal):
    """Return label text only when all scales required by the policy are known."""
    required = (scales[principal],) if principal != "none" else scales.values()
    if None in required:
        return None
    return " / ".join(f"1:{n}" for n in sorted(set(required)))


def _build():
    """Vary the registrar's designation separately from scale cards and proofs."""
    rng = Random(76318)
    records = {}
    pools = {key: [] for key in ("single", "multiple", "unknown", "match", "mismatch")}
    for number in rng.sample(range(10000, 99999), 2200):
        exhibit = f"E{number}"
        objects = rng.sample(
            ("cottage", "tram", "greenhouse", "kiosk", "tree", "gazebo"),
            rng.choice((2, 3)),
        )
        scales = dict(zip(objects, rng.sample(DENOMINATORS, len(objects))))
        principal = rng.choice(("none", *objects, "none"))
        # The existing proof was captured from a separate, potentially stale card set.
        proof_scales = scales.copy()
        if rng.choice((True, False)):
            obj = rng.choice(objects)
            proof_scales[obj] = rng.choice(DENOMINATORS)
        proof_principal = (
            principal
            if rng.choice((True, True, False))
            else rng.choice(("none", *objects))
        )
        proof = _label_text(proof_scales, proof_principal)
        # A missing card can affect the required basis or only an incidental object.
        if rng.randrange(4) == 0:
            scales[rng.choice(objects)] = None
        value = _label_text(scales, principal)
        basis = (
            "unknown"
            if value is None
            else "multiple"
            if principal == "none"
            else "single"
        )
        records[exhibit] = (scales, principal, proof)
        case = {"exhibit": exhibit, "value": value}
        pools[basis].append(case)
        if value is not None:
            pools["match" if proof == value else "mismatch"].append(case)
    return records, pools, pools["single"] + pools["multiple"] + pools["unknown"]


RECORDS, POOLS, ALL = _build()


def _guide(exhibit):
    """Read the local rule for scale labels."""
    return POLICY


def _cards(exhibit):
    """Read the object scale cards without assigning any principal."""
    scales, _, _ = RECORDS[exhibit]
    return {
        "cards": ", ".join(
            f"{obj}: {f'1:{n}' if n else 'unknown'}" for obj, n in scales.items()
        )
    }


def _principal(exhibit):
    """Read the registrar's independently recorded object designation."""
    return {"object": RECORDS[exhibit][1]}


def _proof(exhibit):
    """Read the existing label proof, not a fresh calculation."""
    return {"scale": RECORDS[exhibit][2]}


def _draft(exhibit, scale):
    """Save a simulated scale draft only if its basis is complete."""
    scales, principal, _ = RECORDS[exhibit]
    return {
        "status": "saved" if scale == _label_text(scales, principal) else "not saved"
    }


def _cases(rng, count, *, outcome):
    """Sample the common setting or an evidence-based outcome pool."""
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, steps, reply, outcome=None):
    """Construct a single trace for the selected evidence outcome."""
    return Task(
        key, ((request, *steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "display_ref"))
GUIDE = Call("guide", exhibit="{exhibit}", save_as="policy")
CARDS = Call("cards", exhibit="{exhibit}", save_as="scales")
PRINCIPAL = Call("principal", exhibit="{exhibit}", save_as="principal")
PROOF = Call("proof", exhibit="{exhibit}", save_as="proof")
DRAFT = Call("draft", exhibit="{exhibit}", scale="{value}")
SAVE_REQUEST = User(
    (
        "Save a registration-scale draft for {exhibit} using the show's policy, but only if the required cards are complete.",
        "For {exhibit}, apply the label rule to the object cards and principal designation. Save a draft only if no required scale is unknown.",
        "Please work out and draft the official scale field for {exhibit}. Follow the show rule; don't save a guess if a required card is missing.",
    )
)
CHECK_REQUEST = User(
    (
        "Does the current proof for {exhibit} match the scale the rule and registration evidence require? Don't edit it.",
        "Compare the scale on {exhibit}'s proof with the scale required by the show rule, designation and cards.",
        "Audit the existing scale proof for {exhibit} against the label rule and object records. Report any discrepancy, without saving.",
    )
)
BASIS = (GUIDE, PRINCIPAL, CARDS)

SCHEMA = Schema(
    "miniature_exhibition_scale_label_basis",
    (
        Tool(
            "guide",
            ("scale_label_rule", "show_scale_policy"),
            (
                "Read the rule for choosing registration scales.",
                "Get the show's scale-label policy.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "cards",
            ("object_scale_cards", "read_scale_inventory"),
            (
                "Read reported scales per miniature object.",
                "Fetch the individual object scale cards.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "principal",
            ("principal_designation", "read_registrar_choice"),
            (
                "Read which object the registrar designated, if any.",
                "Check the independent principal-object record.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "proof",
            ("read_scale_proof", "label_scale_snapshot"),
            (
                "Read the scale field on the existing label proof.",
                "Fetch the stored proof's scale text.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "draft",
            ("save_scale_draft", "write_registration_scale"),
            (
                "Save a supported scale field to a local draft.",
                "Record the resolved scale as a draft only.",
            ),
            (EXHIBIT, Parameter(("scale", "scale_text"))),
        ),
    ),
    (
        _task(
            "cards",
            User(
                (
                    "Which object scales are on file for {exhibit}?",
                    "List the cards for {exhibit}, per object, not the label.",
                    "Read {exhibit}'s scale cards and include unknowns.",
                )
            ),
            (CARDS,),
            "Cards: {scales.cards}.",
        ),
        _task(
            "principal",
            User(
                (
                    "Which object did the registrar designate for {exhibit}?",
                    "Check whether {exhibit} has a named principal object.",
                    "Read the principal-object designation for {exhibit}, not its scale.",
                )
            ),
            (PRINCIPAL,),
            "Recorded principal: {principal.object}.",
        ),
        _task(
            "proof",
            User(
                (
                    "Read the current proof's scale for {exhibit}.",
                    "What scale text is on {exhibit}'s existing label proof?",
                    "For {exhibit}, quote the scale field from the proof as it stands.",
                )
            ),
            (PROOF,),
            "The proof reads {proof.scale}.",
        ),
        _task(
            "draft_single",
            SAVE_REQUEST,
            (*BASIS, DRAFT),
            "Saved {value} as a draft, using the designated {principal.object}.",
            "single",
        ),
        _task(
            "draft_multiple",
            SAVE_REQUEST,
            (*BASIS, DRAFT),
            "No principal is designated. Saved all listed scales: {value}.",
            "multiple",
        ),
        _task(
            "draft_unknown",
            SAVE_REQUEST,
            BASIS,
            "A required scale is unknown. I left the draft unchanged.",
            "unknown",
        ),
        _task(
            "verify_match",
            CHECK_REQUEST,
            (PROOF, *BASIS),
            "Yes. The proof reads {proof.scale}, which matches the required scale text.",
            "match",
        ),
        _task(
            "verify_mismatch",
            CHECK_REQUEST,
            (PROOF, *BASIS),
            "No. The proof reads {proof.scale}; the registration evidence requires {value}.",
            "mismatch",
        ),
        _task(
            "verify_unknown",
            CHECK_REQUEST,
            (PROOF, *BASIS),
            "The proof says {proof.scale}, but a required scale is unknown, so I can't verify it.",
            "unknown",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "guide": (direct_case, _guide),
    "cards": (direct_case, _cards),
    "principal": (direct_case, _principal),
    "proof": (direct_case, _proof),
    "draft": (direct_case, _draft),
}
