"""Distinguish matching appearance, documented association and an exact pair."""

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
    rng = Random(59279)
    accessions, certificates = {}, {}
    pools = {
        outcome: []
        for outcome in ("confirmed", "associated", "unlinked", "wrong_member")
    }
    for outcome in pools:
        for _ in range(400):
            left = f"A{rng.getrandbits(36):09x}"
            right = f"A{rng.getrandbits(36):09x}"
            document = f"P{rng.getrandbits(36):09x}"
            source = f"I{rng.getrandbits(24):06x}"
            other_source = (
                f"I{rng.getrandbits(24):06x}" if outcome == "unlinked" else source
            )
            look = f"{rng.choice(('blue', 'brown', 'cream', 'gray', 'green'))} {rng.choice(('gloves', 'cuffs', 'slippers', 'socks'))}"
            display = rng.choice(
                ("separate labels", "shared heading only", "not on display")
            )
            accessions[left, right] = (source, other_source, document, look, display)
            if outcome in ("confirmed", "wrong_member"):
                member = (
                    right if outcome == "confirmed" else f"A{rng.getrandbits(36):09x}"
                )
                certificates[document] = {
                    "left": left,
                    "right": member,
                    "basis": rng.choice(("maker's pair list", "numbered costume set")),
                }
            else:
                certificates[document] = {"status": "no pair entry"}
            pools[outcome].append((left, right))
    return accessions, certificates, pools


ITEMS, CERTIFICATES, POOLS = _fixtures()


def _provenance(left, right):
    first, second, document, _, _ = ITEMS[left, right]
    return {"left_intake": first, "right_intake": second, "pair_key": document}


def _certificate(key):
    return CERTIFICATES[key]


def _appearance(left, right):
    _, _, _, look, _ = ITEMS[left, right]
    return {"matches": look, "basis": "appearance only"}


def _display(left, right):
    return {"arrangement": ITEMS[left, right][4]}


def _stage(left, right, key):
    link = _provenance(left, right)
    entry = _certificate(key)
    if (
        link["pair_key"] != key
        or link["left_intake"] != link["right_intake"]
        or (entry.get("left"), entry.get("right")) != (left, right)
    ):
        return {"status": "not staged"}
    return {"status": "pair label staged unsent", "basis": entry["basis"]}


def _cases(rng, count, *, outcome=None):
    pool = POOLS[outcome] if outcome else tuple(ITEMS)
    for left, right in rng.sample(pool, count):
        yield {"left": left, "right": right, "key": ITEMS[left, right][2]}


ASSESS = User(
    (
        "Do the matching garments {left} and {right} form a documented pair? Stage an unsent pair label only if the intake links agree and the pairing record names both exact accessions. Otherwise classify them without editing.",
        "Check whether {left} and {right} are a pair or just associated pieces. Stage a draft pair label only with shared intake and independent documentation for both IDs. Similar appearance isn't enough.",
        "Triage {left} with {right}: do the intake links and exact pairing entry support a pair? Only if both do, stage the unsent pair label; otherwise leave the labels alone.",
    )
)
FINDINGS = {
    "confirmed": "Confirmed pair: both have intake {links.left_intake}, and the {result.basis} lists these exact objects together. Staged an unsent pair label.",
    "associated": "Associated individuals: both have intake {links.left_intake}, but no pair entry was found. I didn't stage a pair label.",
    "unlinked": "Insufficient evidence for either association or pairing: separate intake links and no pair entry. The labels are unchanged.",
    "wrong_member": "Associated individuals under intake {links.left_intake}. The pair entry names {entry.right} instead of {right}, so it doesn't confirm this pair. Nothing staged.",
}


def _assess(outcome):
    steps = (
        ASSESS,
        Call("provenance", left="{left}", right="{right}", save_as="links"),
        Call("certificate", key="{links.pair_key}", save_as="entry"),
    )
    if outcome == "confirmed":
        steps += (
            Call("stage", left="{left}", right="{right}", key="{links.pair_key}"),
        )
    return Task(
        outcome,
        ((*steps, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _read_task(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


LEFT = Parameter(("left", "first_accession"))
RIGHT = Parameter(("right", "second_accession"))
KEY = Parameter(("key", "pairing_record"))
SCHEMA = Schema(
    id="clothing_donation_display_pair_association_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "provenance",
            ("compare_intake_links", "read_pair_intakes"),
            (
                "Read each exact object's intake link and candidate pairing key.",
                "Get accession-level intake provenance for two garments.",
            ),
            (LEFT, RIGHT),
        ),
        Tool(
            "certificate",
            ("read_pairing_register", "pairing_evidence"),
            (
                "Get the exact members and basis of an independent pairing entry.",
                "Read one candidate pair record, if present.",
            ),
            (KEY,),
        ),
        Tool(
            "appearance",
            ("compare_garment_appearance", "read_visual_match"),
            (
                "Compare garment type and color, not provenance.",
                "Read matching visual traits for two accessions.",
            ),
            (LEFT, RIGHT),
        ),
        Tool(
            "display",
            ("read_current_arrangement", "lookup_display_labels"),
            (
                "Read how the two items are currently labeled.",
                "Get display arrangement without judging evidence.",
            ),
            (LEFT, RIGHT),
        ),
        Tool(
            "stage",
            ("stage_confirmed_pair_label", "save_unsent_pair_draft"),
            (
                "Stage an unsent pair label only on exact pairing and shared intake.",
                "Save a pair draft after checking both accession links.",
            ),
            (LEFT, RIGHT, KEY),
        ),
    ),
    tasks=(
        *(_assess(outcome) for outcome in FINDINGS),
        _read_task(
            "appearance",
            (
                "What visual traits do {left} and {right} share? Don't make a provenance claim.",
                "Check just the color and garment type for {left} versus {right}.",
                "Compare {left} with {right} by looks alone, not by intake or pair records.",
            ),
            Call("appearance", left="{left}", right="{right}"),
            "Both are {result.matches}. That's a visual match only.",
        ),
        _read_task(
            "arrangement",
            (
                "We might relabel {left} and {right}. Before I decide, show how they're currently displayed.",
                "Read the current label arrangement for {left} with {right}; no edits yet.",
                "How have we displayed {left} and {right}? Don't infer that it's a documented pair.",
            ),
            Call("display", left="{left}", right="{right}"),
            "Current display: {result.arrangement}. No label changed.",
        ),
        _read_task(
            "exact_links",
            (
                "Read the intake record IDs for {left} and {right}. Just the original accession links.",
                "Which intake is linked separately to each of {left} and {right}?",
                "Check {left}'s and {right}'s accession-to-intake links without looking up pair evidence.",
            ),
            Call("provenance", left="{left}", right="{right}"),
            "{left} links to {result.left_intake}; {right} links to {result.right_intake}.",
        ),
    ),
)

SIMULATIONS = {
    "provenance": (direct_case, _provenance),
    "certificate": (direct_case, _certificate),
    "appearance": (direct_case, _appearance),
    "display": (direct_case, _display),
    "stage": (direct_case, _stage),
}
