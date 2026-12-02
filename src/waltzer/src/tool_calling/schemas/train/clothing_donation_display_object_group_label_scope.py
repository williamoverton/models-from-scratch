"""Check a display group's proposed origin against exact accession records."""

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

ORIGINS = (
    "North Lot wardrobe",
    "Marsh Hall costumes",
    "Mill Civic wardrobe",
    "West Pier workshop",
    "Birch Lane collection",
    "Garden Room stock",
    "Ember Club wardrobe",
    "Bell Court costumes",
)


def _fixtures():
    rng = Random(73979)
    groups, accession_links, labels = {}, {}, {}
    pools = {key: [] for key in ("supported", "split", "wrong_origin", "missing_link")}
    for outcome in pools:
        for _ in range(400):
            group, left, right = (
                f"{prefix}{rng.getrandbits(36):09x}" for prefix in "GAA"
            )
            proposed, other = rng.sample(ORIGINS, 2)
            heading = rng.choice(
                (
                    "Work clothes",
                    "Winter layers",
                    "Stage wear",
                    "School days",
                    "Mending table",
                )
            )
            groups[group] = {
                "heading": heading,
                "left": left,
                "right": right,
                "proposed": proposed,
            }
            origins = {
                "supported": (proposed, proposed),
                "split": (proposed, other),
                "wrong_origin": (other, other),
                "missing_link": (proposed, None),
            }[outcome]
            if rng.randrange(2):
                origins = origins[::-1]
            for accession, origin in zip((left, right), origins, strict=True):
                if origin is not None:
                    accession_links[accession] = origin
            scope = rng.choice(("display only", "shared origin", "not drafted"))
            labels[group] = {
                "scope": scope,
                "origin": proposed if scope == "shared origin" else "not stated",
            }
            pools[outcome].append(group)
    return groups, accession_links, labels, pools


GROUPS, ACCESSION_LINKS, LABELS, POOLS = _fixtures()


def _group(group):
    return GROUPS[group]


def _links(left, right):
    return {
        "left_origin": ACCESSION_LINKS.get(left, "no link"),
        "right_origin": ACCESSION_LINKS.get(right, "no link"),
    }


def _label(group):
    return LABELS[group]


def _heading(group):
    entry = GROUPS[group]
    return {"heading": entry["heading"], "left": entry["left"], "right": entry["right"]}


def _stage(group, scope):
    entry = _group(group)
    pair = (ACCESSION_LINKS.get(entry["left"]), ACCESSION_LINKS.get(entry["right"]))
    expected = (
        "shared origin"
        if pair == (entry["proposed"], entry["proposed"])
        else "display only"
    )
    if None in pair or scope != expected:
        return {"status": "not staged"}
    return {"status": "staged unsent", "scope": scope}


def _cases(rng, count, *, outcome=None):
    pool = POOLS[outcome] if outcome else tuple(GROUPS)
    for group in rng.sample(pool, count):
        entry = GROUPS[group]
        yield {"group": group, "left": entry["left"], "right": entry["right"]}


AUDIT = User(
    (
        "Check {group}'s proposed shared origin against both exact accession links. Stage an unsent 'shared origin' label only if both support it, or 'display only' if both links exist but don't support the claim. If a link is missing, stage nothing. Keep individual links intact.",
        "Triage the label for {group}: verify both accession records. Draft 'shared origin' if both affirm the proposal; if both are recorded but it fails, draft 'display only'. Make no draft if either is missing and don't change object links.",
        "For {group}, leave the accession records alone. Stage 'shared origin' only on two exact matches to the proposal; stage 'display only' if both sources are known but don't both match. Don't stage anything if a record is missing.",
    )
)
LINKS = "{plan.left}: {sources.left_origin}; {plan.right}: {sources.right_origin}."
REPLIES = {
    "supported": f"Both links support the proposed {{plan.proposed}} origin. Staged an unsent shared-origin label. {LINKS}",
    "split": f"The origins differ. Staged an unsent display-only label, not a shared origin. {LINKS}",
    "wrong_origin": f"Both links agree with each other, but not with the proposed {{plan.proposed}} origin. Staged display-only, unsent. {LINKS}",
    "missing_link": f"An accession link is missing; grouping isn't evidence of origin. I didn't stage anything. {LINKS}",
}


def _audit(outcome):
    steps = (
        AUDIT,
        Call("group", group="{group}", save_as="plan"),
        Call("links", left="{plan.left}", right="{plan.right}", save_as="sources"),
    )
    if outcome != "missing_link":
        steps += (
            Call(
                "stage",
                group="{group}",
                scope="shared origin" if outcome == "supported" else "display only",
            ),
        )
    return Task(
        outcome,
        ((*steps, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _read_task(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


GROUP = Parameter(("group", "display_group"))
SCHEMA = Schema(
    id="clothing_donation_display_object_group_label_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "group",
            ("read_group_proposal", "group_origin_plan"),
            (
                "Read exact member IDs and the group's proposed origin.",
                "Get a group plan and its unverified origin claim.",
            ),
            (GROUP,),
        ),
        Tool(
            "links",
            ("read_accession_origins", "lookup_exact_object_links"),
            (
                "Read each accession's independent origin link.",
                "Get exact object-level origin links, including missing links.",
            ),
            (
                Parameter(("left", "first_accession")),
                Parameter(("right", "second_accession")),
            ),
        ),
        Tool(
            "label",
            ("read_current_group_label", "preview_label_scope"),
            (
                "Read the current draft's scope and any stated origin.",
                "Inspect the label draft without checking its evidence.",
            ),
            (GROUP,),
        ),
        Tool(
            "heading",
            ("read_display_heading", "group_layout_members"),
            (
                "Read the display heading and members, not provenance.",
                "Find which accessions sit under the same heading.",
            ),
            (GROUP,),
        ),
        Tool(
            "stage",
            ("stage_group_label_scope", "save_unsent_group_label"),
            (
                "Stage an evidence-checked unsent label; preserve accession links.",
                "Save a supported shared-origin or display-only draft without changing object records.",
            ),
            (GROUP, Parameter(("scope", "label_scope"))),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in REPLIES),
        _read_task(
            "exact_links",
            (
                "What origin is linked to {left} and to {right}, individually?",
                "Read the accession sources for {left} and {right}, not their display heading.",
                "Give me the exact origin link for each object: {left}, {right}.",
            ),
            Call("links", left="{left}", right="{right}"),
            "{left}: {result.left_origin}; {right}: {result.right_origin}.",
        ),
        _read_task(
            "current_label",
            (
                "We may need to fix {group}. For now, tell me what the current draft actually claims.",
                "Show the scope and origin on {group}'s current label. No edits yet.",
                "Read the existing draft for {group}; I'm not authorizing a change.",
            ),
            Call("label", group="{group}"),
            "Current draft scope: {result.scope}; origin: {result.origin}. No changes.",
        ),
        _read_task(
            "where_displayed",
            (
                "Which accessions are shown under which heading in {group}? Just the layout.",
                "Find the wall heading and its exact members for {group}, not their origins.",
                "Read the heading and two display IDs in {group}; no provenance inference.",
            ),
            Call("heading", group="{group}"),
            "The heading '{result.heading}' lists {result.left} and {result.right}.",
        ),
    ),
)

SIMULATIONS = {
    "group": (direct_case, _group),
    "links": (direct_case, _links),
    "label": (direct_case, _label),
    "heading": (direct_case, _heading),
    "stage": (direct_case, _stage),
}
