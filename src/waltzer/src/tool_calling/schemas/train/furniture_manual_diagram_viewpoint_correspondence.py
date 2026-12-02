"""Identify parts across diagram viewpoints without assembly guidance."""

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


_MARKS = ("dot", "ring", "dash", "star", "bar", "cross", "triangle", "square")
_PARTS = ("rail", "panel", "brace", "divider", "trim", "shelf", "leg", "cap")


def _fixtures():
    """Build shuffled diagram keys and independent artwork transcriptions."""
    rng = Random(52183)
    design = list(
        product(
            _PARTS,
            _MARKS,
            ("left", "right"),
            ("front", "rear"),
            ("front", "rear"),
            (False, True),
            (False, True),
        )
    )
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(design) * 4))
    diagrams, proofs, captions, cases = {}, {}, {}, []
    for (
        component,
        mark,
        source_side,
        source_view,
        target_view,
        ambiguous,
        conflict,
    ) in design:
        origin, target, proof, caption = (f"{next(refs):06X}" for _ in range(4))
        # IDs are page-local; a matching numeral is not a correspondence rule.
        original, matching, competing, mirror, neighbor = map(
            str, rng.sample(range(11, 95), 5)
        )
        opposite = "right" if source_side == "left" else "left"
        target_side, mirror_side = (
            (source_side, opposite)
            if source_view == target_view
            else (opposite, source_side)
        )
        other_mark = rng.choice(tuple(item for item in _MARKS if item != mark))
        source_mark = "unmarked" if ambiguous else mark
        rows = [
            (matching, target_side, mark),
            (competing, target_side, other_mark),
            (mirror, mirror_side, mark),
        ]
        rng.shuffle(rows)
        source_rows = [
            (original, source_side, source_mark),
            (neighbor, opposite, other_mark),
        ]
        rng.shuffle(source_rows)
        diagrams[origin] = source_view, component, source_rows, None
        diagrams[target] = target_view, component, rows, proof
        proofs[proof] = (competing if conflict else matching), caption
        captions[caption] = (
            f"{component}, {rng.choice(('plain edge', 'banded edge', 'rounded corner', 'square corner'))}"
        )
        cases.append(
            (
                {"origin": origin, "target": target, "part": original},
                ambiguous,
                conflict,
            )
        )
    return diagrams, proofs, captions, cases


_DIAGRAMS, _PROOFS, _CAPTIONS, _FIXTURES = _fixtures()


def _key(diagram):
    """Return the viewpoint and printed callouts for one diagram."""
    view, component, rows, _ = _DIAGRAMS[diagram]
    return {
        "view": view,
        "kind": component,
        "key": "; ".join(f"{part}: {side}/{mark}" for part, side, mark in rows),
    }


def _rule(origin, target):
    """State the viewer-relative convention for the requested pair."""
    start, end = _DIAGRAMS[origin][0], _DIAGRAMS[target][0]
    side_rule = (
        "Keep viewer-left and viewer-right"
        if start == end
        else "Swap viewer-left and viewer-right"
    )
    return {"rule": f"{start} → {end}: {side_rule}; marks stay with the part"}


def _match(origin, target, part):
    """Find compatible IDs by relative side, kind and any documented mark."""
    start, kind, source_rows, _ = _DIAGRAMS[origin]
    end, target_kind, target_rows, proof = _DIAGRAMS[target]
    source_side, mark = next(
        (side, mark) for number, side, mark in source_rows if number == part
    )
    side = source_side
    if start != end:
        side = "left" if side == "right" else "right"
    candidates = sorted(
        number
        for number, placement, symbol in target_rows
        if placement == side
        and kind == target_kind
        and (mark == "unmarked" or mark == symbol)
    )
    result = {
        "source": f"{start} {kind}, {part}: {source_side}/{mark}",
        "target": f"{end} {kind}: " + _key(target)["key"],
        "candidates": ", ".join(candidates),
    }
    if len(candidates) == 1:
        if proof is not None:
            result["proof"] = proof
        else:
            result["artwork_evidence"] = (
                "No independent artwork transcription is available for the destination."
            )
    return result


def _proof(proof):
    """Return the part ID read independently from the target artwork."""
    number, caption = _PROOFS[proof]
    return {"part": number, "caption": caption}


def _caption(caption):
    """Read the part's descriptive caption, not any procedure."""
    return {"text": _CAPTIONS[caption]}


def _cases(rng, count, *, ambiguous=None, conflict=None):
    """Sample unique paired-view citations without replacement."""
    return rng.sample(
        [
            fields
            for fields, a, c in _FIXTURES
            if (ambiguous is None or a == ambiguous)
            and (conflict is None or c == conflict)
        ],
        count,
    )


def _task(task_id, prompt, reply, *calls, **criteria):
    """Bind an evidence path to its request and fixture subset."""
    return Task(
        task_id, ((prompt, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_ORIGIN = Parameter(("origin", "source_view"))
_TARGET = Parameter(("target", "destination_view"))
_MATCH = Call(
    "match", save_as="pair", origin="{origin}", target="{target}", part="{part}"
)
_PROOF = Call("proof", save_as="artwork", proof="{pair.proof}")
_PREVIEW = User(
    (
        "Preview the correspondence for part {part} from {origin} to {target} using diagram keys only. List candidates if unclear.",
        "Which callouts in {target} could be {origin}'s part {part}? Just compare the keys.",
        "Compare {origin} part {part} to {target}. Give the indexed candidate IDs, without checking artwork.",
    )
)
_READ_CAPTION = User(
    (
        "Read the caption for {origin} part {part} in {target} only if the keys give one match and the artwork confirms its ID.",
        "Map part {part} from {origin} to {target}, then open its caption only if the artwork confirms a unique match.",
        "For {origin} part {part}, show its {target} caption if the single keyed correspondence is confirmed on the artwork; otherwise explain.",
    )
)

SCHEMA = Schema(
    "furniture_manual_diagram_viewpoint_correspondence",
    (
        Tool(
            "key",
            ("read_diagram_key", "list_view_callouts"),
            (
                "Read one diagram's viewpoint and explicit part callouts.",
                "Get viewer-relative positions and marks for one view.",
            ),
            (Parameter(("diagram", "drawing_ref")),),
        ),
        Tool(
            "rule",
            ("lookup_view_rule", "read_orientation_convention"),
            (
                "Read how positions map between two views, without selecting a part.",
                "Get the viewer-side convention for paired drawings.",
            ),
            (_ORIGIN, _TARGET),
        ),
        Tool(
            "match",
            ("preview_part_correspondence", "find_cross_view_candidates"),
            (
                "Compare two diagram keys; a unique candidate includes an artwork reference only when available.",
                "Find candidate IDs using viewpoint and marks, and flag missing artwork evidence for a unique match.",
            ),
            (_ORIGIN, _TARGET, Parameter(("part", "source_id"))),
        ),
        Tool(
            "proof",
            ("read_artwork_callout", "lookup_independent_part_id"),
            (
                "Read the separately transcribed target artwork ID and its caption reference.",
                "Check the artwork callout by its reference from a keyed match.",
            ),
            (Parameter(("proof", "artwork_ref")),),
        ),
        Tool(
            "caption",
            ("read_part_caption", "open_identification_caption"),
            (
                "Read an identification caption by reference, never assembly steps.",
                "Open the descriptive label linked by the artwork.",
            ),
            (Parameter(("caption", "label_ref")),),
        ),
    ),
    (
        _task(
            "diagram_key",
            User(
                (
                    "List the part IDs and viewpoint on diagram {target}; don't try to map them.",
                    "Read the key printed for {target}, including the viewing direction.",
                    "Which callouts appear on {target}, and from what view?",
                )
            ),
            "{result.view} view ({result.kind}): {result.key}.",
            Call("key", diagram="{target}"),
        ),
        _task(
            "view_rule",
            User(
                (
                    "How do viewer-relative sides translate from {origin} to {target}? No part chosen.",
                    "Read the orientation rule for {origin} and {target}, not their part IDs.",
                    "What is the viewpoint convention between {origin} and {target}?",
                )
            ),
            "{result.rule}.",
            Call("rule", origin="{origin}", target="{target}"),
        ),
        _task(
            "preview_unique",
            _PREVIEW,
            "The keys give one candidate: {pair.candidates}. Artwork not checked.",
            _MATCH,
            ambiguous=False,
        ),
        _task(
            "preview_ambiguous",
            _PREVIEW,
            "Candidates: {pair.candidates}. The source has no distinguishing mark. Artwork not checked.",
            _MATCH,
            ambiguous=True,
        ),
        _task(
            "caption_confirmed",
            _READ_CAPTION,
            "Both sources identify {artwork.part}: {result.text}.",
            _MATCH,
            _PROOF,
            Call("caption", caption="{artwork.caption}"),
            ambiguous=False,
            conflict=False,
        ),
        _task(
            "caption_conflict",
            _READ_CAPTION,
            "The keys point to {pair.candidates}, but the artwork reads {artwork.part}. No caption opened.",
            _MATCH,
            _PROOF,
            ambiguous=False,
            conflict=True,
        ),
        _task(
            "caption_ambiguous",
            _READ_CAPTION,
            "Candidates: {pair.candidates}; the source mark is unspecified. No caption opened.",
            _MATCH,
            ambiguous=True,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("key", _key),
        ("rule", _rule),
        ("match", _match),
        ("proof", _proof),
        ("caption", _caption),
    )
}
