"""Authorize each display-card field independently of revision recency."""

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


OUTCOMES = ("verified", "drift", "unsigned", "other_field")
VALUES = {
    "caption": (
        "Band of Color",
        "Two Tones",
        "Layer Study",
        "Quiet Geometry",
        "Fine Lines",
        "Cabinet Study",
    ),
    "credit": (
        "Quill Collection",
        "Moss Archive",
        "Reed Trust",
        "Kite Cabinet",
        "Wren Circle",
        "Vale Study Group",
    ),
}


def _fixtures():
    rng = Random(34813)
    refs = iter(rng.sample(range(0x10000, 0x100000), len(OUTCOMES) * 192 * 3))
    live, drafts, attestations, exports = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(192):
            card, prior, newer = (f"{next(refs):05X}" for _ in range(3))
            field, neighbor = rng.sample(tuple(VALUES), 2)
            old, proposed = rng.sample(VALUES[field], 2)
            kept, unrelated_edit = rng.sample(VALUES[neighbor], 2)
            live[card] = (prior, {field: old, neighbor: kept})
            drafts[card] = (newer, {field: proposed, neighbor: unrelated_edit})
            scope = (
                field
                if outcome in ("verified", "drift")
                else neighbor
                if outcome == "other_field"
                else None
            )
            attestations[card] = (prior, newer, scope)
            actual = {field: old, neighbor: kept}
            if outcome == "verified":
                actual[field] = proposed
            elif outcome == "drift":
                if rng.choice((True, False)):
                    actual = {field: proposed, neighbor: unrelated_edit}
            exports[card] = actual
            pools[outcome].append({"card": card, "field": field})
    return live, drafts, attestations, exports, pools


LIVE, DRAFTS, ATTESTATIONS, EXPORTS, POOLS = _fixtures()


def _view(values, field):
    neighbor = next(key for key in values if key != field)
    return {"value": values[field], "other": neighbor, "other_value": values[neighbor]}


def _live(card, field):
    revision, values = LIVE[card]
    return {"revision": revision, **_view(values, field)}


def _draft(card, field):
    revision, values = DRAFTS[card]
    return {"revision": revision, **_view(values, field)}


def _signatures(card):
    prior, newer, scope = ATTESTATIONS[card]
    return {
        "prior": prior,
        "prior_signed": "caption and credit",
        "newer": newer,
        "newer_signed": scope or "nothing",
    }


def _patch(card, revision, field, value):
    _, signed_revision, scope = ATTESTATIONS[card]
    proposed_revision, proposed_values = DRAFTS[card]
    approved = (
        revision == signed_revision == proposed_revision
        and field == scope
        and proposed_values[field] == value
    )
    return {"status": "accepted" if approved else "refused"}


def _export(card, field):
    return _view(EXPORTS[card], field)


def _cases(rng, count, *, outcome=None):
    return rng.sample(POOLS[outcome] if outcome else sum(POOLS.values(), []), count)


UPDATE = User(
    (
        "For card {card}, apply only the newest {field}, and only if that revision is signed for {field}. Keep the other field as published and check the export after posting.",
        "Update {card}'s {field} from the newest revision only with an attestation covering that exact field. Leave the other field alone. If posted, verify both in the export.",
        "Card {card}: use the latest {field} only if specifically signed. Don't carry over other edits; if you post, check that the requested field changed and the other stayed put.",
    )
)
REPLIES = {
    "verified": "The export confirms {field}: {result.value}. The {result.other} is still {result.other_value}.",
    "drift": "The edit was accepted, but the export shows {field}: {result.value}; {result.other}: {result.other_value}. Expected {draft.value} and the unchanged {live.other_value}, respectively.",
    "unsigned": "Revision {draft.revision} has no signed fields. I kept the published {field}: {live.value}.",
    "other_field": "Revision {draft.revision} is signed only for {signed.newer_signed}, not {field}. I left the published {field} as {live.value}.",
}


def _update(outcome):
    trace = (
        UPDATE,
        Call("live", card="{card}", field="{field}", save_as="live"),
        Call("draft", card="{card}", field="{field}", save_as="draft"),
        Call("signatures", card="{card}", save_as="signed"),
    )
    if outcome in ("verified", "drift"):
        trace += (
            Call(
                "patch",
                card="{card}",
                revision="{draft.revision}",
                field="{field}",
                value="{draft.value}",
                save_as="posted",
            ),
            Call("export", card="{card}", field="{field}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


CARD = Parameter(("card", "display_key"))
FIELD = Parameter(("field", "card_field"))
SCHEMA = Schema(
    id="mineral_cabinet_display_card_revision_authority",
    tools=(
        Tool(
            "live",
            ("read_published_card", "published_card_fields"),
            (
                "Read the published revision and both field values.",
                "Read live text before any proposed edit.",
            ),
            (CARD, FIELD),
        ),
        Tool(
            "draft",
            ("read_latest_revision", "latest_card_proposal"),
            (
                "Read both values proposed in the newest revision.",
                "Find the latest proposed text, regardless of signature.",
            ),
            (CARD, FIELD),
        ),
        Tool(
            "signatures",
            ("read_field_attestations", "revision_signature_scopes"),
            (
                "List which fields each revision signature covers.",
                "Read signed field scopes across the two revisions.",
            ),
            (CARD,),
        ),
        Tool(
            "patch",
            ("post_signed_field", "apply_card_field_edit"),
            (
                "Apply one explicitly signed revision field, not the whole draft.",
                "Post one attested field value and leave other fields alone.",
            ),
            (
                CARD,
                Parameter(("revision", "revision_key")),
                FIELD,
                Parameter(("value", "new_text")),
            ),
        ),
        Tool(
            "export",
            ("read_card_export", "lookup_display_projection"),
            (
                "Read both values from the independently generated export.",
                "Inspect the public export, separate from the editable card.",
            ),
            (CARD, FIELD),
        ),
    ),
    tasks=(
        *(_update(outcome) for outcome in OUTCOMES),
        Task(
            "published",
            (
                (
                    User(
                        (
                            "What's the published {field} on {card}? Ignore draft edits.",
                            "Read the current card's {field} for {card} and name its revision.",
                            "Which {field} value and revision are already published on card {card}?",
                        )
                    ),
                    Call("live", card="{card}", field="{field}"),
                    Assistant(
                        (
                            "Revision {result.revision} publishes {field}: {result.value}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "proposal",
            (
                (
                    User(
                        (
                            "Read the most recent proposed {field} for {card}; don't apply it.",
                            "What does the newest revision suggest for {card}'s {field}, signed or not?",
                            "Show the draft {field} for {card} and give the draft revision key.",
                        )
                    ),
                    Call("draft", card="{card}", field="{field}"),
                    Assistant(
                        (
                            "The newest revision, {result.revision}, proposes {field}: {result.value}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "scopes",
            (
                (
                    User(
                        (
                            "Which fields were signed off in each revision of card {card}?",
                            "For {card}, list both revision signatures by field, not the actual text.",
                            "Check what the signatures cover across the two revisions for {card}.",
                        )
                    ),
                    Call("signatures", card="{card}"),
                    Assistant(
                        (
                            "Older {result.prior}: {result.prior_signed}. Newer {result.newer}: {result.newer_signed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "exported",
            (
                (
                    User(
                        (
                            "What {field} does the public export actually show for {card}?",
                            "Read {card}'s exported {field}, not its editable version.",
                            "Check the {field} in the display export of {card}; don't edit.",
                        )
                    ),
                    Call("export", card="{card}", field="{field}"),
                    Assistant(("The export shows {field}: {result.value}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "live": _live,
        "draft": _draft,
        "signatures": _signatures,
        "patch": _patch,
        "export": _export,
    }.items()
}
