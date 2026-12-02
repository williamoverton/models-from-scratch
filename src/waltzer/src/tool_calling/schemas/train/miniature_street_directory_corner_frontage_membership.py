"""Index two sides of a fictional miniature corner without guessing a missing side."""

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


SIDES = ("front", "return")
OUTCOMES = (
    "both",
    "primary",
    "partial_front",
    "partial_return",
    "unresolved",
    "print_error",
)
TAGS = (
    "Ink",
    "Moth",
    "Leaf",
    "Shell",
    "Quill",
    "Spool",
    "Bell",
    "Fern",
    "Twig",
    "Nest",
    "Moon",
    "Amber",
    "Quartz",
    "Plume",
    "Sprig",
    "Pearl",
    "Flint",
    "Moss",
    "Thorn",
    "Slate",
)
BLOCKERS = (
    "painted over",
    "tag torn",
    "tag curled",
    "surface flaked",
    "ink smeared",
    "tag obscured by trim",
    "inset cracked",
    "low contrast",
    "paper wrinkled",
    "tag reversed",
    "foil scuffed",
    "swollen paper",
    "tag behind glazing",
    "abrasion",
    "glue residue",
    "panel chipped",
)


def _membership(policy, reads):
    values = [reads[side]["tag"] if policy in ("both", side) else "-" for side in SIDES]
    if all(value in ("?", "-") for value in values):
        return None
    return "/".join(values)


def _fixtures():
    rng = Random(81645)
    rows, proofs = {}, {}
    pending = list(OUTCOMES) * 192
    rng.shuffle(pending)
    numbers = rng.sample(range(1000, 9000), len(pending))
    tickets = rng.sample(range(1000, 9000), len(pending))
    seen = set()
    while pending:
        outcome = pending[-1]
        front, turn, stale = rng.sample(TAGS, 3)
        if outcome == "primary":
            policy = rng.choice(SIDES)
        elif outcome == "unresolved":
            policy = rng.choice(("both", *SIDES))
        else:
            policy = "both"
        if outcome == "partial_front" or (
            outcome == "unresolved" and policy in ("both", "front")
        ):
            front = "?"
        if outcome == "partial_return" or (
            outcome == "unresolved" and policy in ("both", "return")
        ):
            turn = "?"
        scans = {
            panel: {
                "tag": tag,
                "evidence": rng.choice(BLOCKERS) if tag == "?" else "legible",
            }
            for panel, tag in zip(SIDES, (front, turn))
        }
        signature = (
            outcome,
            policy,
            tuple(tuple(scan.values()) for scan in scans.values()),
        )
        if signature in seen:
            continue
        seen.add(signature)
        pending.pop()
        ref, proof = f"C{numbers.pop()}", f"Y{tickets.pop()}"
        if outcome != "unresolved":
            # The display binder keeps its own caption, sometimes with a stale return tag.
            if policy == "front":
                printed = f"{front}/-"
            elif policy == "return":
                printed = f"-/{turn}"
            else:
                printed = f"{front}/{stale if outcome == 'print_error' else turn}"
            proofs[proof] = {"pair": printed}
        caption = f"{rng.choice(('chalk', 'copper', 'lime', 'ink-blue'))} base, {rng.choice(('card', 'wood', 'resin'))} model"
        rows[ref] = outcome, policy, scans, proof, caption
    return rows, proofs


ROWS, PROOFS = _fixtures()


def _scope(corner):
    return {"eligible": ROWS[corner][1]}


def _side(corner, panel):
    return ROWS[corner][2][panel]


def _save(corner, pair):
    _, policy, scans, proof, _ = ROWS[corner]
    if pair == _membership(policy, scans):
        return {"proof": proof}
    return {"status": "not filed"}


def _readback(ticket):
    return PROOFS.get(ticket, {"status": "no proof"})


def _caption(corner):
    return ROWS[corner][4]


def _cases(rng, count, *, outcome=None, printed_only=False):
    corners = tuple(
        k
        for k, (tag, _, _, proof, _) in ROWS.items()
        if (outcome is None or tag == outcome) and (not printed_only or proof in PROOFS)
    )
    for corner in rng.sample(corners, count):
        _, policy, scans, ticket, _ = ROWS[corner]
        yield {
            "corner": corner,
            "panel": rng.choice(SIDES),
            "ticket": ticket,
            "pair": _membership(policy, scans),
        }


FILE = User(
    (
        "File toy index membership for corner {corner} using its scope card and both side tags. Keep unknown sides unresolved, don't file if no eligible tag is known, and check the display.",
        "Update {corner}'s exhibit index only if some eligible side is known. Check the rule and both panels, preserve any eligible unknown, and verify the printed pair.",
        "Reconcile both sides of miniature {corner} with its membership policy. Leave an unread side unresolved; file only if at least one in-scope panel has a tag, then verify.",
    )
)
SCOPE = Call("scope", corner="{corner}", save_as="scope")


def _review(outcome):
    steps = (
        FILE,
        SCOPE,
        Call("side", corner="{corner}", panel="front", save_as="front"),
        Call("side", corner="{corner}", panel="return", save_as="turn"),
    )
    if outcome == "unresolved":
        reply = "No panel eligible under the {scope.eligible} rule has a known tag. I left the index unchanged."
    else:
        steps += (
            Call("save", corner="{corner}", pair="{pair}", save_as="filing"),
            Call("readback", ticket="{filing.proof}", save_as="printed"),
        )
        reply = {
            "both": "The exhibit index confirms {printed.pair} (front/return).",
            "primary": "Only {scope.eligible} is eligible. The display confirms {printed.pair}; - is out of scope.",
            "partial_front": "Filed and verified {printed.pair}; the front remains unresolved.",
            "partial_return": "Filed and verified {printed.pair}; the return remains unresolved.",
            "print_error": "Filed {pair}, but the display shows {printed.pair}. The return does not match.",
        }[outcome]
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task, prompts, call, reply, *, printed_only=False):
    return Task(
        task,
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, printed_only=printed_only),
    )


CORNER = Parameter(("corner", "model_ref"))
SCHEMA = Schema(
    id="miniature_street_directory_corner_frontage_membership",
    tools=(
        Tool(
            "scope",
            ("read_corner_policy", "frontage_scope_card"),
            (
                "Read which miniature panels qualify: front, return, or both.",
                "Get the corner's eligible sides, not their tags.",
            ),
            (CORNER,),
        ),
        Tool(
            "side",
            ("inspect_panel_tag", "read_frontage_side"),
            (
                "Inspect the front or return panel; ? means unresolved.",
                "Read the physical front or return tag; ? is unknown.",
            ),
            (CORNER, Parameter(("panel", "side"))),
        ),
        Tool(
            "save",
            ("file_corner_pair", "update_frontage_membership"),
            (
                "File front/return tags with ? unresolved and - outside scope; returns proof ticket.",
                "Record toy membership as front/return, ? for unknown and - for ineligible.",
            ),
            (CORNER, Parameter(("pair", "tag_pair"))),
        ),
        Tool(
            "readback",
            ("read_corner_proof", "inspect_display_pair"),
            (
                "Read independently printed front/return membership by ticket.",
                "Check the actual display pair for a proof ticket.",
            ),
            (Parameter(("ticket", "proof_code")),),
        ),
        Tool(
            "caption",
            ("read_corner_materials", "corner_object_caption"),
            (
                "Read the corner model's materials caption.",
                "Get base color and medium, not an index tag.",
            ),
            (CORNER,),
        ),
    ),
    tasks=(
        *map(_review, OUTCOMES),
        _read(
            "scope_card",
            (
                "Which panels are eligible on {corner}'s index card?",
                "Read the membership policy for corner {corner}.",
                "Does the {corner} policy admit front, return, or both?",
            ),
            SCOPE,
            "Eligible: {scope.eligible}.",
        ),
        _read(
            "single_panel",
            (
                "Read just the {panel} tag on miniature {corner}.",
                "What's physically on {corner}'s {panel} panel?",
                "Inspect the {panel} side of {corner}, not the display index.",
            ),
            Call("side", corner="{corner}", panel="{panel}", save_as="observed"),
            "{panel} tag: {observed.tag} (? means unresolved).",
        ),
        _read(
            "printed_pair",
            (
                "Read membership proof {ticket}.",
                "Which pair printed for ticket {ticket}?",
                "Tell me what the display shows on proof {ticket}.",
            ),
            Call("readback", ticket="{ticket}", save_as="printed"),
            "Printed front/return: {printed.pair}.",
            printed_only=True,
        ),
        _read(
            "materials_caption",
            (
                "What's the material caption for {corner}?",
                "Read {corner}'s base color and model medium.",
                "Get the model materials, not the frontage tags, for {corner}.",
            ),
            Call("caption", corner="{corner}"),
            "{result}.",
        ),
    ),
    offer_all_tools=True,
)


SIMULATIONS = {
    "scope": (direct_case, _scope),
    "side": (direct_case, _side),
    "save": (direct_case, _save),
    "readback": (direct_case, _readback),
    "caption": (direct_case, _caption),
}
