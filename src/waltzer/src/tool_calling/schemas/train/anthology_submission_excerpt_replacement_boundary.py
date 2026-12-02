"""Replace just the excerpt interior between verified anchors, preserving margin edits."""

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


EXCERPTS = (
    ("bell", "caught mist", "gathered fog", "dock"),
    ("hinge", "gave way", "strained", "porch"),
    ("shade", "held still", "lengthened", "hedge"),
    ("tracks", "curved west", "ended here", "ridge"),
)


def _base_excerpt(folio):
    return Random(f"anthology/base-excerpt/{folio}").choice(EXCERPTS)


def _proposal(folio):
    left, old, new, right = _base_excerpt(folio)
    return {"left": left, "right": right, "old": old, "new": new}


def _margins(folio):
    rng = Random(f"anthology/adjacent-copyedits/{folio}")
    return {
        "before": rng.choice(("Near dusk", "By daylight", "Under snow", "After rain")),
        "after": rng.choice(
            ("no one noticed", "the road emptied", "night came early", "we turned back")
        ),
    }


def _working_copy(folio):
    left, old, _, right = _base_excerpt(folio)
    margins = _margins(folio)
    rng = Random(f"anthology/current-excerpt/{folio}")
    span = (left, old, right)
    neighbor = ("path", "crossed mud", "field")
    mode = rng.randrange(6)
    if mode == 3:
        spans = (span, (left, "barely moved", right))
    elif mode == 4:
        spans = ((left, old, "gap"),)
    elif mode == 5:
        spans = ((left, "barely moved", right),)
    else:
        spans = (span, neighbor) if rng.randrange(2) else (neighbor, span)
    return margins["before"], spans, margins["after"]


def _text(before, spans, after):
    return f"{before} | " + " / ".join(" ".join(span) for span in spans) + f" | {after}"


def _live(folio):
    return {"text": _text(*_working_copy(folio))}


def _verify(folio, left, right, old):
    _, spans, _ = _working_copy(folio)
    matches = [
        (index, text)
        for index, (a, text, b) in enumerate(spans, 1)
        if (a, b) == (left, right)
    ]
    if not matches:
        return {"finding": "the working copy has no span with both anchors"}
    if len(matches) > 1:
        return {
            "finding": f"both anchors match {len(matches)} spans; the bounds are ambiguous"
        }
    index, text = matches[0]
    if text != old:
        return {
            "finding": f"the uniquely bounded interior now reads '{text}', not '{old}'"
        }
    return {
        "finding": f"span {index} matches both anchors and the old text",
        "span": str(index),
    }


def _replace(folio, span, replacement):
    proposal = _proposal(folio)
    check = _verify(folio, proposal["left"], proposal["right"], proposal["old"])
    if check.get("span") != span or replacement != proposal["new"]:
        return {
            "summary": "No replacement: the proposal does not match that working-copy span."
        }
    before, spans, after = _working_copy(folio)
    edited = list(spans)
    index = int(span) - 1
    left, _, right = edited[index]
    edited[index] = (left, replacement, right)
    return {"summary": f"Updated span {span}: {_text(before, edited, after)}"}


def _cases(rng, count, *, safe=None):
    while count:
        folio = f"F{rng.randrange(1000, 9999)}"
        p = _proposal(folio)
        if (
            safe is not None
            and ("span" in _verify(folio, p["left"], p["right"], p["old"])) != safe
        ):
            continue
        yield {"folio": folio}
        count -= 1


FOLIO = Parameter(("folio", "excerpt_folio"))
REQUEST = User(
    (
        "Read the contributor's bounded replacement request for {folio}, without applying it.",
        "For {folio}, give me the proposed before and after text and its two anchors.",
        "Show what the proposal on {folio} asks to change, not what is currently typeset.",
    )
)
LIVE = User(
    (
        "Read the working excerpt on {folio} as it stands.",
        "Show the live text of {folio}, including the margin edits.",
        "What is actually in the working copy of {folio} right now?",
    )
)
MARGINS = User(
    (
        "Read the separate copyedit notes for the text just outside the excerpt on {folio}.",
        "What wording did the margin desk record on each side of {folio}'s excerpt?",
        "For {folio}, report the adjacent copyedits, not the contributor's proposed replacement.",
    )
)
CHECK = User(
    (
        "Dry-run the replacement on {folio}: do both anchors bound one unchanged interior? Leave the text alone.",
        "Can {folio}'s proposal be placed exactly in the working copy? Check the bounds without editing.",
        "Compare the proposal and working text for {folio}. Report any anchor ambiguity or changed interior; no edits.",
    )
)
APPLY = User(
    (
        "Apply {folio}'s proposed replacement only if both anchors identify one span and its old text still matches. Keep adjacent edits.",
        "On {folio}, change only the proposed interior if its anchors and old text match uniquely; leave everything else intact.",
        "You may apply the excerpt request for {folio} after verifying both bounds and old text. If there's doubt, don't edit.",
    )
)

PROPOSAL = Call("proposal", save_as="proposal", folio="{folio}")
BOUNDS = Call(
    "bounds",
    save_as="bounds",
    folio="{folio}",
    left="{proposal.left}",
    right="{proposal.right}",
    old="{proposal.old}",
)

SCHEMA = Schema(
    id="anthology_submission_excerpt_replacement_boundary",
    tools=(
        Tool(
            "proposal",
            ("read_excerpt_proposal", "submitted_replacement"),
            (
                "Read the submitted anchors and old/new interior.",
                "Get the contributor's bounded replacement request.",
            ),
            (FOLIO,),
        ),
        Tool(
            "live",
            ("read_working_excerpt", "live_folio_excerpt"),
            (
                "Show current excerpt text and surrounding edits.",
                "Read the working text, including adjacent copyedits.",
            ),
            (FOLIO,),
        ),
        Tool(
            "margins",
            ("read_adjacent_edit_notes", "margin_copyedit_log"),
            (
                "Read the copyedit desk's adjacent wording.",
                "List recorded edits outside the requested interior.",
            ),
            (FOLIO,),
        ),
        Tool(
            "bounds",
            ("check_excerpt_bounds", "locate_unique_interior"),
            (
                "Compare both anchors and old interior with the live copy.",
                "Check for one matching live span and unchanged interior.",
            ),
            (
                FOLIO,
                Parameter(("left", "start_anchor")),
                Parameter(("right", "end_anchor")),
                Parameter(("old", "expected_interior")),
            ),
        ),
        Tool(
            "replace",
            ("replace_excerpt_interior", "apply_bounded_replacement"),
            (
                "Replace only the verified span's interior.",
                "Apply the proposed wording without changing adjacent edits.",
            ),
            (
                FOLIO,
                Parameter(("span", "verified_span")),
                Parameter(("replacement", "new_interior")),
            ),
        ),
    ),
    tasks=(
        Task(
            "submitted-request",
            (
                (
                    REQUEST,
                    PROPOSAL,
                    Assistant(
                        (
                            "Between '{proposal.left}' and '{proposal.right}', the proposal changes "
                            "'{proposal.old}' to '{proposal.new}'.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-working-copy",
            ((LIVE, Call("live", folio="{folio}"), Assistant(("{result.text}",))),),
            _cases,
        ),
        Task(
            "read-margin-notes",
            (
                (
                    MARGINS,
                    Call("margins", folio="{folio}"),
                    Assistant(
                        (
                            "Before the excerpt: '{result.before}'. After: '{result.after}'.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dry-run-boundary",
            (
                (
                    CHECK,
                    PROPOSAL,
                    BOUNDS,
                    Assistant(("{folio}: {bounds.finding}. No change made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "apply-bounded",
            (
                (
                    APPLY,
                    PROPOSAL,
                    BOUNDS,
                    Call(
                        "replace",
                        folio="{folio}",
                        span="{bounds.span}",
                        replacement="{proposal.new}",
                    ),
                    Assistant(("{result.summary}",)),
                ),
            ),
            partial(_cases, safe=True),
        ),
        Task(
            "withhold-replacement",
            (
                (
                    APPLY,
                    PROPOSAL,
                    BOUNDS,
                    Assistant(("No edit made: {bounds.finding}.",)),
                ),
            ),
            partial(_cases, safe=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "proposal": (direct_case, _proposal),
    "live": (direct_case, _live),
    "margins": (direct_case, _margins),
    "bounds": (direct_case, _verify),
    "replace": (direct_case, _replace),
}
