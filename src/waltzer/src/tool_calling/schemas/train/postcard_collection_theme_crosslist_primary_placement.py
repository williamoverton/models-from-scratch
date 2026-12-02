"""Preview a primary theme marker without dropping existing cross-list entries."""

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


_THEMES = ("Rail", "Coast", "Markets", "Gardens", "Bridges")
_UNFILED = ("NightView", "Embossed", "BlueInk", "Unsorted")


def _cards():
    rng = Random(674614)
    for card, slip, sheet in zip(
        *(rng.sample(range(1000, 9999), 640) for _ in range(3)), strict=True
    ):
        known = rng.sample(_THEMES, rng.randint(1, 3))
        unknown = rng.sample(_UNFILED, rng.randint(0, 2))
        primary = rng.choice((*known, "none"))
        # Cross-list references are separate links, not inferred from tag labels.
        base = set(rng.sample(_THEMES, rng.randint(1, 3)))
        ledger = base.copy()
        index = base.copy()
        if rng.random() < 0.35:
            ledger.symmetric_difference_update((rng.choice(_THEMES),))
        if rng.random() < 0.4:
            index.symmetric_difference_update((rng.choice(_THEMES),))
        yield (
            f"C{card}",
            (f"G{slip}", f"X{sheet}", known, unknown, primary, ledger, index),
        )


def _policies():
    rng = Random(399971)
    for ref in rng.sample(range(1000, 9999), 460):
        order = rng.sample(_THEMES, rng.randint(2, len(_THEMES)))
        groups = []
        while order:
            width = rng.choice((1, 1, 2))
            groups.append(order[:width])
            del order[:width]
        yield f"P{ref}", groups


_CARDS = dict(_cards())
_SLIPS = {row[0]: row for row in _CARDS.values()}
_INDEXES = {row[1]: (row[5], row[6]) for row in _CARDS.values()}
_POLICIES = dict(_policies())


def _labels(names):
    return ", ".join(sorted(names)) or "none"


def _tags(card):
    slip, _, known, unknown, *_ = _CARDS[card]
    return {"slip": slip, "themes": _labels(known), "unknown": _labels(unknown)}


def _policy(policy):
    return {"priority": " > ".join("=".join(group) for group in _POLICIES[policy])}


def _placement(card):
    _, sheet, _, _, primary, links, _ = _CARDS[card]
    return {"primary": primary, "links": _labels(links), "index": sheet}


def _preview(slip, policy):
    _, _, known, unknown, primary, links, _ = _SLIPS[slip]
    winners = next(
        (
            match
            for group in _POLICIES[policy]
            if (match := set(known).intersection(group))
        ),
        set(),
    )
    if len(winners) == 1:
        proposal = f"mark {_labels(winners)} as primary"
    elif winners:
        proposal = f"tie: {_labels(winners)}; leave primary ({primary}) unchanged"
    else:
        proposal = f"no ranked theme matches; leave primary ({primary}) unchanged"
    return {"proposal": proposal, "links": _labels(links), "unknown": _labels(unknown)}


def _audit(index):
    ledger, observed = _INDEXES[index]
    return {
        "index_links": _labels(observed),
        "status": "agree" if ledger == observed else "disagree",
    }


def _cases(rng, count):
    policies = tuple(_POLICIES)
    for card in rng.sample(tuple(_CARDS), count):
        policy, alternate = rng.sample(policies, 2)
        yield {"card": card, "policy": policy, "alternate": alternate}


CARD = Parameter(("card", "card_ref"))
POLICY = Parameter(("policy", "priority_record"))
TAGS = Call("tags", card="{card}", save_as="tags")
PLACEMENT = Call("placement", card="{card}", save_as="listing")
SIMULATIONS = {
    "tags": (direct_case, _tags),
    "policy": (direct_case, _policy),
    "placement": (direct_case, _placement),
    "preview": (direct_case, _preview),
    "audit": (direct_case, _audit),
}
SCHEMA = Schema(
    id="postcard_collection_theme_crosslist_primary_placement",
    offer_all_tools=True,
    tools=(
        Tool(
            "tags",
            ("read_card_themes", "card_tag_evidence"),
            (
                "Read known themes, unknown tags, and tag slip ID.",
                "Find recognized and unclassified tags for a card.",
            ),
            (CARD,),
        ),
        Tool(
            "policy",
            ("read_theme_priority", "lookup_rank_groups"),
            (
                "Read ranked theme groups; equals signs are ties.",
                "Look up one independent theme preference record.",
            ),
            (POLICY,),
        ),
        Tool(
            "placement",
            ("read_theme_placement", "current_crosslist_links"),
            (
                "Read primary marker, live links, and index reference.",
                "Find current placement and cross-list entries.",
            ),
            (CARD,),
        ),
        Tool(
            "preview",
            ("preview_primary_theme", "apply_priority_virtually"),
            (
                "Preview a primary marker by tag slip and priority; retain all links.",
                "Propose primary placement; preserve unknown tags and leave ties unchanged.",
            ),
            (Parameter(("slip", "tag_slip")), POLICY),
        ),
        Tool(
            "audit",
            ("audit_theme_crosslist", "check_independent_links"),
            (
                "Compare ledger links to an independent index by sheet ID.",
                "Verify current cross-list links against the separate index.",
            ),
            (Parameter(("index", "index_sheet")),),
        ),
    ),
    tasks=(
        Task(
            "tags_without_priority",
            (
                (
                    User(
                        (
                            "I haven't picked a preference record for {card}. Just read the known and unknown tags.",
                            "For {card}, which tags are recognized and which aren't? No primary choice yet.",
                            "Read tags for {card} and leave placement alone until I give a priority.",
                        )
                    ),
                    TAGS,
                    Assistant(
                        (
                            "Recognized: {tags.themes}. Unknown: {tags.unknown}. No primary choice made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "priority_only",
            (
                (
                    User(
                        (
                            "Show the theme order and any ties in preference record {policy}.",
                            "How does {policy} rank the themes? Don't apply it to a card.",
                            "Read the priority groups from {policy}, with equal ranks intact.",
                        )
                    ),
                    Call("policy", policy="{policy}"),
                    Assistant(
                        ("Priority: {result.priority}; equals signs mean equal rank.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "current_links_only",
            (
                (
                    User(
                        (
                            "Where is {card} currently filed, and what cross-list links does it have?",
                            "Read the existing primary and secondary references for {card}; don't rerank it.",
                            "For {card}, I only want its present primary marker and links.",
                        )
                    ),
                    PLACEMENT,
                    Assistant(
                        (
                            "Primary: {listing.primary}. Cross-list entries: {listing.links}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_explicit_primary",
            (
                (
                    User(
                        (
                            "Preview a primary for {card} under {policy}. Keep all links and unknown tags; don't break ties.",
                            "Apply {policy} to {card} as a preview only. Keep cross-list entries, leave unknown tags and ties alone.",
                            "What primary would {policy} pick for {card}? Preserve links and unknown tags; leave an equal top rank undecided.",
                        )
                    ),
                    TAGS,
                    Call("preview", slip="{tags.slip}", policy="{policy}"),
                    Assistant(
                        (
                            "Preview: {result.proposal}. Retain links: {result.links}. Unknown tags untouched: {result.unknown}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_priority_records",
            (
                (
                    User(
                        (
                            "Compare virtual primary placement for {card} under {policy} and {alternate} independently. Keep links and unknowns.",
                            "For {card}, preview {policy} versus {alternate}; don't carry a choice from one policy to the other.",
                            "What would {policy} and {alternate} each propose for {card}? Keep both previews separate and don't edit links or tags.",
                        )
                    ),
                    TAGS,
                    Call(
                        "preview",
                        slip="{tags.slip}",
                        policy="{policy}",
                        save_as="first",
                    ),
                    Call("preview", slip="{tags.slip}", policy="{alternate}"),
                    Assistant(
                        (
                            "{policy}: {first.proposal}. {alternate}: {result.proposal}. Links and unknown tags stay unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_crosslist_index",
            (
                (
                    User(
                        (
                            "Do the current cross-list entries for {card} agree with its independent index?",
                            "Compare {card}'s links with the separate cross-list sheet; don't make repairs.",
                            "Verify the ledger links for {card} against the index, without changing either.",
                        )
                    ),
                    PLACEMENT,
                    Call("audit", index="{listing.index}"),
                    Assistant(
                        (
                            "Ledger: {listing.links}. Separate index: {result.index_links}. They {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
