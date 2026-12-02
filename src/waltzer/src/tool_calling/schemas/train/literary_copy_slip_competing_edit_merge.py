"""Merge fictional proof replacements without deciding unresolved overlaps."""

from functools import partial
from random import Random
from typing import NamedTuple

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


class Edit(NamedTuple):
    start: int
    stop: int
    text: str


class Proof(NamedTuple):
    base: str
    edits: tuple[Edit, ...]


class Pair(NamedTuple):
    first: str
    second: str
    ids: tuple[str, ...]
    words: tuple[str, ...]
    a: Proof
    b: Proof
    mode: str
    expected: str
    observed: str


def _render(words, edits):
    pieces = []
    cursor = 0
    for start, stop, text in sorted(edits):
        pieces.extend(words[cursor:start])
        pieces.append(text)
        cursor = stop
    return " ".join((*pieces, *words[cursor:]))


def _merge(words, a, b, tail):
    """Resolve the two primary edits; the separate trailing edit never overlaps."""
    if a == b:
        return "duplicate", _render(words, (a, tail))
    if a.stop <= b.start or b.stop <= a.start:
        return "disjoint", _render(words, (a, b, tail))
    start, stop = min(a.start, b.start), max(a.stop, b.stop)
    a_text = _render(
        words[start:stop], (Edit(a.start - start, a.stop - start, a.text),)
    )
    b_text = _render(
        words[start:stop], (Edit(b.start - start, b.stop - start, b.text),)
    )
    return "conflict", _render(
        words, (Edit(start, stop, f"[{a_text} | {b_text}]"), tail)
    )


def _compositor_copy(rng, layout, words, left, right, tail):
    """Assemble an independent export, including one-sided and stale-tail copies."""
    output = rng.choice(("paired", "paired", "b_only", "stale_tail"))
    ending = words[-1] if output == "stale_tail" else tail.text
    if output == "b_only":
        return " ".join(
            (*words[: right.start], right.text, *words[right.stop : -1], ending)
        )
    match layout:
        case "same":
            middle = (left.text, *words[2:4])
        case "disjoint":
            middle = (left.text, right.text, words[3])
        case "partial":
            middle = (f"[{left.text} {words[2]} | {words[0]} {right.text}]", words[3])
        case _:
            middle = (f"[{left.text} | {right.text}]", *words[2:4])
    return " ".join((*middle, ending))


def _records():
    rng = Random(62557)
    refs = iter(map(str, rng.sample(range(1000, 9999), 720)))
    lines = (
        "pale light crossed the sill",
        "thin mist hid our path",
        "cold rain veiled the bay",
        "old ivy covered this wall",
    )
    for _ in range(180):
        base, first, second, older = (next(refs) for _ in range(4))
        words = tuple(rng.choice(lines).split())
        ids = tuple(map(str, rng.sample(range(11, 99), len(words))))
        left = Edit(0, 2, rng.choice(("dusk", "soft rain", "night")))
        layout = rng.choice(("same", "disjoint", "partial", "competing"))
        if layout == "same":
            right = left
        else:
            start, stop = {"disjoint": (2, 3), "partial": (1, 3), "competing": (0, 2)}[
                layout
            ]
            right = Edit(start, stop, rng.choice(("shadow", "fog", "fine snow")))
        tail = Edit(4, 5, rng.choice(("ridge", "gate", "shore")))
        a, b = (
            Proof(base, (left,)),
            Proof(rng.choice((base, base, base, older)), (right, tail)),
        )
        mode, expected = _merge(words, left, right, tail)
        observed = _compositor_copy(rng, layout, words, left, right, tail)
        yield (
            base,
            Pair(
                first,
                second,
                ids,
                words,
                a,
                b,
                mode if b.base == base else "foreign",
                expected,
                observed,
            ),
        )


_PAIRS = dict(_records())
_PROOFS = {
    ref: (proof, pair.ids)
    for pair in _PAIRS.values()
    for ref, proof in ((pair.first, pair.a), (pair.second, pair.b))
}


def _base(base):
    pair = _PAIRS[base]
    return {
        "tokens": " ".join(
            f"{token}:{word}" for token, word in zip(pair.ids, pair.words)
        )
    }


def _proof(proof):
    entry, ids = _PROOFS[proof]
    edits = []
    for start, stop, text in entry.edits:
        scope = ids[start] if stop == start + 1 else f"{ids[start]}..{ids[stop - 1]}"
        edits.append(f"{scope} → {text}")
    return {"base": entry.base, "edits": "; ".join(edits)}


def _index(base):
    pair = _PAIRS[base]
    return {"a": pair.first, "b": pair.second}


def _merge_draft(base, first, second, overlap):
    pair = _PAIRS[base]
    if (first, second) != (pair.first, pair.second) or pair.mode == "foreign":
        raise ValueError("both proofs must apply to the named base")
    if overlap != ("hold" if pair.mode == "conflict" else "none"):
        raise ValueError("divergent alternatives must be held, not chosen")
    return {"draft": pair.expected}


def _export(base):
    return {"draft": _PAIRS[base].observed}


def _cases(rng, count, *, mode=None, agrees=None):
    eligible = []
    for base, pair in _PAIRS.items():
        if mode is not None and mode != pair.mode:
            continue
        if agrees is not None and (
            pair.mode == "foreign" or agrees != (pair.expected == pair.observed)
        ):
            continue
        eligible.append(
            dict(
                base=base, first=pair.first, second=pair.second, expected=pair.expected
            )
        )
    for case in rng.choices(eligible, k=count):
        yield {**case, "proof": rng.choice((case["first"], case["second"]))}


BASE_ID = Parameter(("base", "base_proof"))
BASE = Call("base", base="{base}", save_as="source")
A = Call("proof", proof="{first}", save_as="a")
B = Call("proof", proof="{second}", save_as="b")
EXPORT = Call("export", base="{base}", save_as="observed")
MERGE = User(
    (
        "Make a local merge of A {first} and B {second} on base {base} only if both cite it. Keep safe edits and show exact divergent alternatives in A/B order.",
        "Draft A {first} plus B {second} on {base} if both match that base. Keep nonconflicting changes; hold overlaps with both exact readings, A then B.",
        "For base {base}, combine proof A {first} and B {second} locally if both apply. Keep safe changes and leave competing wording unresolved in A/B order.",
    )
)
VERIFY = User(
    (
        "Does archived draft {base} correctly combine proof A {first} and B {second}? Check safe changes and any exact alternatives in A/B order. Read only.",
        "Audit the merged export for base {base} against A {first} and B {second}. Expect safe edits and both unresolved readings, A then B; don't rewrite it.",
        "Compare base {base}'s export with the merge of A {first} and B {second}, keeping safe edits and exact alternatives in that order. No edits.",
    )
)


def _merge_trace(mode):
    steps = (MERGE, BASE, A, B)
    if mode == "foreign":
        return (
            *steps,
            Assistant(
                (
                    "No draft made: B cites {b.base}, not {base}. The edits need a common base.",
                )
            ),
        )
    messages = {
        "disjoint": "Staged the disjoint edits: {result.draft}",
        "duplicate": "Staged the shared replacement once and kept the separate edit: {result.draft}",
        "conflict": "Staged {result.draft}. Brackets retain the exact A and B alternatives; neither was selected.",
    }
    return (
        *steps,
        Call(
            "merge",
            base="{base}",
            first="{first}",
            second="{second}",
            overlap="hold" if mode == "conflict" else "none",
        ),
        Assistant((messages[mode],)),
    )


def _verify_trace(agrees):
    reply = (
        "The export agrees, including retained edits and any held alternatives: {observed.draft}"
        if agrees
        else "The export disagrees. Expected: {expected}. Observed: {observed.draft}. No edits made."
    )
    return (VERIFY, BASE, A, B, EXPORT, Assistant((reply,)))


SIMULATIONS = {
    "base": (direct_case, _base),
    "proof": (direct_case, _proof),
    "index": (direct_case, _index),
    "merge": (direct_case, _merge_draft),
    "export": (direct_case, _export),
}

SCHEMA = Schema(
    id="literary_copy_slip_competing_edit_merge",
    offer_all_tools=True,
    tools=(
        Tool(
            "base",
            ("read_merge_base", "base_tokens"),
            (
                "Read original token IDs and words in order.",
                "Get the unedited proof with stable IDs.",
            ),
            (BASE_ID,),
        ),
        Tool(
            "proof",
            ("read_proof_edits", "proof_replacements"),
            (
                "Read a proof's base and inclusive replacement spans.",
                "Get exact replacements and the revision they cite.",
            ),
            (Parameter(("proof", "marked_proof")),),
        ),
        Tool(
            "index",
            ("read_proof_pair", "linked_proof_refs"),
            (
                "Find the two paired proof refs for a base.",
                "List candidate A and B proof records.",
            ),
            (BASE_ID,),
        ),
        Tool(
            "merge",
            ("stage_merge", "draft_proof_merge"),
            (
                "Stage common-base edits; use hold for conflicts, none otherwise.",
                "Draft with overlap hold or none; hold keeps exact A/B alternatives.",
            ),
            (
                BASE_ID,
                Parameter(("first", "proof_a")),
                Parameter(("second", "proof_b")),
                Parameter(("overlap", "overlap_mode")),
            ),
        ),
        Tool(
            "export",
            ("read_merge_export", "archived_merge_text"),
            (
                "Read actual draft text from a separate export.",
                "Retrieve the archived merge output without recomputing it.",
            ),
            (BASE_ID,),
        ),
    ),
    tasks=(
        *(
            Task(mode, (_merge_trace(mode),), partial(_cases, mode=mode))
            for mode in ("disjoint", "duplicate", "conflict", "foreign")
        ),
        Task(
            "base_only",
            (
                (
                    User(
                        (
                            "Show the original words and token IDs for {base}; no proof edits.",
                            "Read the unedited base {base}, in token order.",
                            "What's on base {base} before applying either proof? Include stable IDs.",
                        )
                    ),
                    BASE,
                    Assistant(("Base tokens: {source.tokens}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "Transcribe the replacement spans and base reference from proof {proof}.",
                            "What does proof {proof} change, and on which base? Don't apply it.",
                            "Read the marked edits on {proof}, including the claimed base.",
                        )
                    ),
                    Call("proof", proof="{proof}"),
                    Assistant(("Base {result.base}; edits: {result.edits}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_only",
            (
                (
                    User(
                        (
                            "Which proofs are paired with base {base}? Just the two references.",
                            "Find A and B in the pairing index for {base}, without reading the edits.",
                            "List the linked proof IDs for unedited base {base}; no merge.",
                        )
                    ),
                    Call("index", base="{base}"),
                    Assistant(("Candidate A: {result.a}; candidate B: {result.b}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "export_only",
            (
                (
                    User(
                        (
                            "Read the archived merge draft for {base}. No comparison or recompute.",
                            "Show what was actually exported for base {base}, uncorrected.",
                            "What's in {base}'s merge export? Just the recorded text.",
                        )
                    ),
                    EXPORT,
                    Assistant(("Archived draft: {observed.draft}",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(task, (_verify_trace(agrees),), partial(_cases, agrees=agrees))
            for task, agrees in (
                ("export_matches", True),
                ("export_differs", False),
            )
        ),
    ),
)
