"""Locate repeated proof words using a marked overlay and an independent instruction slip."""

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


WORDS = (("quiet", "still"), ("amber", "gold"), ("drift", "float"), ("stone", "flint"))


def _page(page):
    rng = Random(f"anthology/proof-type/{page}")
    old, new = rng.choice(WORDS)
    lines = sorted(rng.sample(range(4, 32), 3))
    coords = [f"{line}.{rng.randrange(1, 9)}" for line in lines]
    return old, new, coords


def _occurrences(page, word):
    old, _, coords = _page(page)
    return {"coordinates": ",".join(coords) if word == old else "none"}


def _overlay(page, mark):
    old, new, coords = _page(page)
    rng = Random(f"anthology/proof-overlay/{page}/{mark}")
    candidates = sorted(rng.sample(coords, rng.choice((1, 2, 2, 3))))
    return {"candidates": ",".join(candidates), "old": old, "new": new}


def _instruction(page, mark):
    _, _, coords = _page(page)
    rng = Random(f"anthology/correction-slips/{page}/{mark}")
    return {"anchor": rng.choice([*coords, "unspecified"])}


def _check(page, mark, candidates):
    anchor = _instruction(page, mark)["anchor"]
    if anchor == "unspecified":
        return {"finding": "unresolved: the slip has no coordinate"}
    if anchor not in candidates.split(","):
        return {"finding": f"conflict: slip coordinate {anchor} is outside the overlay"}
    return {"finding": f"agreed anchor {anchor}", "anchor": anchor}


def _apply(page, mark, anchor):
    overlay = _overlay(page, mark)
    check = _check(page, mark, overlay["candidates"])
    if not anchor or check.get("anchor") != anchor:
        return {
            "summary": "No change: the overlay and slip do not support that coordinate."
        }
    return {
        "summary": f"Changed {overlay['old']} to {overlay['new']} at {anchor} only."
    }


def _cases(rng, count, *, supported=None):
    while count:
        page = f"P{rng.randrange(1000, 9999)}"
        mark = f"M{rng.randrange(100, 999)}"
        old, _, _ = _page(page)
        overlay = _overlay(page, mark)
        if (
            supported is not None
            and ("anchor" in _check(page, mark, overlay["candidates"])) != supported
        ):
            continue
        yield {"page": page, "mark": mark, "word": old}
        count -= 1


PAGE = Parameter(("page", "proof_page"))
MARK = Parameter(("mark", "mark_ref"))
WORDS_ONLY = User(
    (
        "Find every occurrence of '{word}' on {page}. Leave the proof alone.",
        "Where is '{word}' set on {page}? I only need line.word coordinates.",
        "On {page}, list all positions of the printed word '{word}'.",
    )
)
OVERLAY = User(
    (
        "Transcribe the overlay for {mark} on {page}; no corrections yet.",
        "What positions and substitution does the visible mark {mark} suggest on {page}?",
        "Read the graphical mark {mark} on {page}, not the editor's slip.",
    )
)
SLIP = User(
    (
        "On {page}, which coordinate did the editor record on the slip for {mark}?",
        "Find the instruction slip's target for {mark} on {page}, not the overlay.",
        "Does the slip for {page} mark {mark} name a specific position?",
    )
)
REVIEW = User(
    (
        "Compare the overlay with the slip for {page} mark {mark}. Don't edit.",
        "Resolve the anchor for {mark} on {page} against the editorial record, but make no change.",
        "Tell me whether both records support a position for {mark} on {page}; leave the text alone.",
    )
)
APPLY = User(
    (
        "Apply {mark} on {page} only if its overlay and editorial slip agree on one coordinate.",
        "For {page} mark {mark}, make the marked substitution only at an anchor verified by both records.",
        "You can correct {mark} on {page} if the slip picks a coordinate under the overlay; otherwise stop.",
    )
)

READ_MARK = Call("overlay", save_as="overlay", page="{page}", mark="{mark}")
CHECK = Call(
    "check",
    save_as="check",
    page="{page}",
    mark="{mark}",
    candidates="{overlay.candidates}",
)

SCHEMA = Schema(
    id="anthology_proof_correction_mark_anchor_ambiguity",
    tools=(
        Tool(
            "words",
            ("find_printed_word", "page_word_coordinates"),
            (
                "Locate exact printed words by line.word.",
                "List all positions of a word on a proof page.",
            ),
            (PAGE, Parameter(("word", "printed_word"))),
        ),
        Tool(
            "overlay",
            ("read_mark_overlay", "proof_mark_candidates"),
            (
                "Read a mark's scanned positions and substitution.",
                "Get candidate coordinates from the proof overlay.",
            ),
            (PAGE, MARK),
        ),
        Tool(
            "slip",
            ("read_editor_slip", "mark_instruction"),
            (
                "Read the separate editorial slip's coordinate.",
                "Get the editor's recorded mark anchor, if specified.",
            ),
            (PAGE, MARK),
        ),
        Tool(
            "check",
            ("check_mark_against_slip", "reconcile_mark_anchor"),
            (
                "Compare overlay candidates to the independent slip.",
                "Require a slip coordinate within the overlay.",
            ),
            (PAGE, MARK, Parameter(("candidates", "scanned_coordinates"))),
        ),
        Tool(
            "apply",
            ("apply_anchored_mark", "correct_at_coordinate"),
            (
                "Apply a mark at a corroborated coordinate only.",
                "Replace the marked word only at the verified anchor.",
            ),
            (PAGE, MARK, Parameter(("anchor", "verified_coordinate"))),
        ),
    ),
    tasks=(
        Task(
            "locate-word",
            (
                (
                    WORDS_ONLY,
                    Call("words", page="{page}", word="{word}"),
                    Assistant(("'{word}' is printed at {result.coordinates}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect-overlay",
            (
                (
                    OVERLAY,
                    READ_MARK,
                    Assistant(
                        (
                            "The overlay suggests {overlay.old} → {overlay.new} at {overlay.candidates}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect-slip",
            (
                (
                    SLIP,
                    Call("slip", page="{page}", mark="{mark}"),
                    Assistant(
                        ("The editor's slip lists the target as {result.anchor}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit-only",
            (
                (
                    REVIEW,
                    READ_MARK,
                    CHECK,
                    Assistant(("{mark}: {check.finding}. No edit made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "apply-agreement",
            (
                (
                    APPLY,
                    READ_MARK,
                    CHECK,
                    Call(
                        "apply", page="{page}", mark="{mark}", anchor="{check.anchor}"
                    ),
                    Assistant(("{result.summary}",)),
                ),
            ),
            partial(_cases, supported=True),
        ),
        Task(
            "withhold-unresolved",
            (
                (
                    APPLY,
                    READ_MARK,
                    CHECK,
                    Assistant(("No edit made: {check.finding}.",)),
                ),
            ),
            partial(_cases, supported=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "words": (direct_case, _occurrences),
    "overlay": (direct_case, _overlay),
    "slip": (direct_case, _instruction),
    "check": (direct_case, _check),
    "apply": (direct_case, _apply),
}
