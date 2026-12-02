"""Explain a catalog's three-way history without producing a merged tree."""

from functools import partial
from itertools import product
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

LOCALES = ("en-GB", "en-CA", "en-AU", "en-NZ")
AREAS = ("cart", "library", "payments", "archive", "photos", "reports", "mail", "queue")
COPY = {
    "close": ("Close", "Dismiss", "Close panel", "Close window"),
    "retry": ("Retry", "Try again", "Retry now", "Run again"),
    "save": ("Save", "Save changes", "Keep changes", "Save updates"),
    "search": ("Search", "Find", "Search here", "Find results"),
    "send": ("Send", "Send now", "Send item", "Submit"),
    "view": ("View", "Open", "Show details", "Open preview"),
    "help": ("Help", "Get help", "Find help", "Help centre"),
    "skip": ("Skip", "Skip this step", "Skip for now", "Continue without this"),
}
OUTCOMES = (
    "left_only",
    "right_only",
    "identical",
    "reverted",
    "reverted_and_edit",
    "conflict",
    "unchanged",
)


def _fixtures():
    rng = Random(26809)
    reviews = {}
    trees = {}
    journals = {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome, locale, area, action in product(OUTCOMES, LOCALES, AREAS, COPY):
        review = f"c{rng.getrandbits(48):012x}"
        key = f"{locale}/{area}.{action}"
        base, edit, alternative = rng.sample(COPY[action], 3)
        left, right = base, base
        prior_left, prior_right = None, None
        if outcome == "left_only":
            left = edit if rng.random() < 0.75 else None
        elif outcome == "right_only":
            right = edit if rng.random() < 0.75 else None
        elif outcome == "identical":
            if rng.random() < 0.25:
                base = None
            left = right = edit
        elif outcome in ("reverted", "reverted_and_edit"):
            changed_side = rng.choice(("left", "right"))
            if changed_side == "left":
                prior_left = alternative
                if outcome == "reverted_and_edit":
                    right = edit
            else:
                prior_right = alternative
                if outcome == "reverted_and_edit":
                    left = edit
        elif outcome == "conflict":
            left, right = edit, alternative
            if rng.random() < 0.25:
                if rng.random() < 0.5:
                    left = None
                else:
                    right = None
        refs = [f"{rng.getrandbits(36):09x}" for _ in range(3)]
        for ref, text in zip(refs, (base, left, right)):
            trees[review, ref, key] = text
        reviews[review] = (
            key,
            *refs,
            rng.choice((f"{area} copy", f"{locale} editorial", f"{action} UX")),
        )
        if prior_left is not None:
            journals[review, key] = ("left", prior_left)
        elif prior_right is not None:
            journals[review, key] = ("right", prior_right)
        pools[outcome].append(review)
    return reviews, trees, journals, pools


REVIEWS, TREES, JOURNALS, POOLS = _fixtures()


def _lineage(review, message):
    key, base, left, right, _ = REVIEWS[review]
    if key != message:
        return {"status": "key not tracked"}
    prior = JOURNALS.get((review, message))
    return {
        "base": base,
        "left": left,
        "right": right,
        "earlier edit": f"{prior[0]}: {prior[1]}" if prior else "none recorded",
    }


def _texts(review, message, base, left, right):
    observations = {
        side: TREES.get((review, ref, message))
        for side, ref in (("base", base), ("left", left), ("right", right))
    }
    return {
        side: text if text is not None else "no row"
        for side, text in observations.items()
    }


def _events(review, message):
    prior = JOURNALS.get((review, message))
    return {
        "prior": f"{prior[0]} previously stored ‘{prior[1]}’"
        if prior
        else "no earlier edit recorded"
    }


def _ancestor(review, message):
    _, base, _, _, _ = REVIEWS[review]
    text = TREES.get((review, base, message))
    return {"text": text if text is not None else "no row"}


def _steward(review, message):
    key, _, _, _, team = REVIEWS[review]
    return {"team": team if key == message else "unassigned"}


def _cases(rng, count, *, outcome="unchanged"):
    for review in rng.sample(POOLS[outcome], count):
        key, *_ = REVIEWS[review]
        prior = JOURNALS.get((review, key))
        side = prior[0] if prior else ""
        yield {
            "review": review,
            "message": key,
            "reverted_side": side,
            "changed_side": {"left": "right", "right": "left"}.get(side, ""),
        }


AUDIT = User(
    (
        "Reconstruct the provenance of {message} in review {review}. Don't merge it.",
        "In {review}, compare both heads and their common base for {message}; report what changed, read-only.",
        "What happened to {message} across the two branches in {review}? Leave the catalog untouched.",
    )
)
FINDINGS = {
    "left_only": "Left only: left changed the base row; right still matches the base.",
    "right_only": "Right only: right changed the base row; left still matches the base.",
    "identical": "Identical changes: both heads now have the same row, different from the base.",
    "reverted": "Reverted on {reverted_side}: an earlier edit is recorded, but both heads now match the base.",
    "reverted_and_edit": "{reverted_side} reverted to the base; only {changed_side} still differs from it.",
    "conflict": "Conflict: both heads changed the base and differ from each other. No resolution or merge.",
    "unchanged": "Both heads match the base, with no earlier edit recorded for this key.",
}


def _audit(outcome):
    return Task(
        outcome,
        (
            (
                AUDIT,
                Call(
                    "lineage", review="{review}", message="{message}", save_as="lineage"
                ),
                Call(
                    "texts",
                    review="{review}",
                    message="{message}",
                    base="{lineage.base}",
                    left="{lineage.left}",
                    right="{lineage.right}",
                ),
                Assistant((FINDINGS[outcome],)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply, outcome):
    return Task(
        tool,
        (
            (
                User(prompts),
                Call(tool, review="{review}", message="{message}"),
                Assistant((reply,)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


REVIEW = Parameter(("review", "review_ref"))
MESSAGE = Parameter(("message", "localized_key"))
SCHEMA = Schema(
    id="localization_catalog_merge_provenance",
    offer_all_tools=True,
    tools=(
        Tool(
            "lineage",
            ("message_lineage_refs", "read_compare_lineage"),
            (
                "Find the base, tip refs and prior edit for this key.",
                "Read comparison ancestry and journal evidence.",
            ),
            (REVIEW, MESSAGE),
        ),
        Tool(
            "texts",
            ("three_tree_rows", "read_revision_values"),
            (
                "Read actual rows at the supplied base and tip refs.",
                "Fetch a key's content from three pinned trees.",
            ),
            (
                REVIEW,
                MESSAGE,
                Parameter(("base", "base_ref")),
                Parameter(("left", "left_tip")),
                Parameter(("right", "right_tip")),
            ),
        ),
        Tool(
            "events",
            ("message_edit_journal", "read_change_event"),
            (
                "Read the recorded earlier branch edit for a key.",
                "Show past edit events without comparing heads.",
            ),
            (REVIEW, MESSAGE),
        ),
        Tool(
            "ancestor",
            ("common_base_row", "read_ancestor_message"),
            (
                "Read only the common ancestor's message row.",
                "Find the value before these branches diverged.",
            ),
            (REVIEW, MESSAGE),
        ),
        Tool(
            "steward",
            ("catalog_copy_steward", "find_message_owner"),
            (
                "Find the editorial owner without altering the review.",
                "Read assigned stewardship for a catalog key.",
            ),
            (REVIEW, MESSAGE),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in OUTCOMES),
        _lookup(
            "events",
            (
                "Show any earlier recorded edit of {message} in {review}, not the current heads.",
                "Read the change journal for {review} / {message}.",
                "Which earlier edit is on record for {message} in {review}?",
            ),
            "Journal: {result.prior}.",
            "reverted",
        ),
        _lookup(
            "ancestor",
            (
                "What did {message} say in the common base of {review}?",
                "Read only the common ancestor row for {review} / {message}.",
                "Get the pre-divergence value of {message} in {review}.",
            ),
            "Common base: {result.text}.",
            "identical",
        ),
        _lookup(
            "steward",
            (
                "Who is assigned to look at {message} in {review}? Don't resolve it.",
                "Find the copy owner for {review} / {message}.",
                "Which team owns {message} in {review}? Don't edit the catalog.",
            ),
            "Owner: {result.team}.",
            "conflict",
        ),
    ),
)

SIMULATIONS = {
    "lineage": (direct_case, _lineage),
    "texts": (direct_case, _texts),
    "events": (direct_case, _events),
    "ancestor": (direct_case, _ancestor),
    "steward": (direct_case, _steward),
}
