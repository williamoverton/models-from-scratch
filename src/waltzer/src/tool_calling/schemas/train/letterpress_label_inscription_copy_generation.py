"""Transcribe the paper, not the confidence of a copy descended from it."""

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


def _archive():
    rng = Random(628384)
    ids = iter(rng.sample(range(10000, 97000), 4500))
    originals, copies, witnesses, proofs = {}, {}, {}, {}
    words = (
        ("S", "LT", "AI"),
        ("B", "LL", "EA"),
        ("M", "ST", "AU"),
        ("T", "N", "IO"),
        ("R", "PE", "IA"),
        ("P", "ST", "AO"),
    )
    for i in range(900):
        record, leaf, neighbor, copy, witness = (f"{p}{next(ids)}" for p in "RLLCW")
        before, after, letters = rng.choice(words)
        mark = rng.choice(letters)
        originals[record] = {
            "leaf": leaf,
            "reading": f"{before}[?]{after}",
            "witness": witness,
            "copy": copy,
        }
        copies[copy] = {
            "parent": record,
            "text": f"{before}{rng.choice(letters)}{after}",
            "source": rng.choice(("typeset from draft", "recopied from index")),
        }
        proofs[copy] = {
            "set_text": copies[copy]["text"],
            "sheet": rng.choice(("galley", "page proof", "imposition proof")),
        }
        witnesses[witness] = {
            "leaf": neighbor if i % 3 == 1 else leaf,
            "glyph": "unreadable" if i % 3 == 2 else mark,
        }
    return originals, copies, witnesses, proofs


_ORIGINALS, _COPIES, _WITNESSES, _PROOFS = _archive()


def _original(record):
    return _ORIGINALS[record]


def _copy(copy):
    return _COPIES[copy]


def _proof(copy):
    return _PROOFS[copy]


def _witness(witness):
    return _WITNESSES[witness]


def _verdict(original, witness):
    if original["leaf"] != witness["leaf"]:
        return "different_paper"
    if witness["glyph"] == "unreadable":
        return "still_unclear"
    return "resolved"


def _publish(record, witness):
    original = _ORIGINALS[record]
    observation = _WITNESSES[witness]
    if witness != original["witness"] or _verdict(original, observation) != "resolved":
        return {"status": "refused"}
    return {"text": original["reading"].replace("[?]", observation["glyph"])}


def _cases(rng, count, *, outcome=None):
    eligible = []
    for record, original in _ORIGINALS.items():
        if outcome is None or outcome == _verdict(
            original, _WITNESSES[original["witness"]]
        ):
            eligible.append(
                {
                    "record": record,
                    "copy": original["copy"],
                    "witness": original["witness"],
                }
            )
    return rng.sample(eligible, count)


RECORD = Parameter(("record", "draft_id"))
COPY = Parameter(("copy", "edition"))
WITNESS = Parameter(("witness", "sighting_id"))
ORIGINAL = Call("original", record="{record}", save_as="paper")
COPY_READ = Call("copy", copy="{copy}", save_as="edition")
WITNESS_READ = Call("witness", witness="{witness}", save_as="observed")
REVIEW = User(
    (
        "For draft {record}, save a corrected reading only if the cited direct examination clearly reads the missing mark on the same paper. Otherwise keep the question mark and tell me why.",
        "Please check the independent witness for {record}. Publish a resolved reading only if that observer saw the unclear character on this very leaf. A clean copy isn't enough.",
        "Can the unclear glyph in {record} be settled? Compare the cited direct reading with the draft. Save the resolved transcription only on clear evidence from the same leaf.",
    )
)


def _review(outcome):
    steps = (
        REVIEW,
        ORIGINAL,
        Call("witness", witness="{paper.witness}", save_as="observed"),
    )
    if outcome == "resolved":
        return (
            *steps,
            Call("publish", record="{record}", witness="{paper.witness}"),
            Assistant(
                (
                    "Saved {result.text}: the direct examination of leaf {paper.leaf} read the glyph as {observed.glyph}.",
                )
            ),
        )
    return (
        *steps,
        Assistant(
            (
                {
                    "different_paper": "Kept {paper.reading}. The witness examined {observed.leaf}, not this draft's leaf {paper.leaf}.",
                    "still_unclear": "Kept {paper.reading}. The direct observer of {paper.leaf} couldn't read the glyph either.",
                }[outcome],
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("original", _original),
        ("copy", _copy),
        ("witness", _witness),
        ("publish", _publish),
        ("press", _proof),
    )
}

SCHEMA = Schema(
    id="letterpress_label_inscription_copy_generation",
    offer_all_tools=True,
    tools=(
        Tool(
            "original",
            ("read_paper_draft", "get_diplomatic_text"),
            (
                "Read a transcription draft with its paper ID and unresolved glyph.",
                "Read the original draft and its direct witness citation.",
            ),
            (RECORD,),
        ),
        Tool(
            "copy",
            ("read_label_edition", "trace_inscription_copy"),
            (
                "Read derivative text and how it was copied.",
                "Retrieve a later copy and its parent draft; not a fresh inspection.",
            ),
            (COPY,),
        ),
        Tool(
            "witness",
            ("read_direct_observer", "get_glyph_sighting"),
            (
                "Read an independent examination of the disputed glyph and the leaf examined.",
                "Look up a witness's paper ID and whether they could read the mark.",
            ),
            (WITNESS,),
        ),
        Tool(
            "publish",
            ("save_resolved_inscription", "publish_witness_reading"),
            (
                "Save the reading resolved by the cited, clear witness on the same paper.",
                "Replace a draft's unresolved glyph using verified direct evidence.",
            ),
            (RECORD, WITNESS),
        ),
        Tool(
            "press",
            ("read_print_proof", "get_compositor_slip"),
            (
                "Read the production proof of a derivative edition.",
                "Show what the compositor set from the edition, not the paper reading.",
            ),
            (COPY,),
        ),
    ),
    tasks=(
        *(
            Task(outcome, (_review(outcome),), partial(_cases, outcome=outcome))
            for outcome in ("resolved", "different_paper", "still_unclear")
        ),
        Task(
            "keep_diplomatic_marks",
            (
                (
                    User(
                        (
                            "Transcribe draft {record} verbatim, including the uncertain mark; don't save any edits.",
                            "Give me the first-pass paper reading on {record}, leaving the unknown glyph visible.",
                            "Read the literal draft for {record}, not a normalized copy; preserve any uncertainty.",
                        )
                    ),
                    ORIGINAL,
                    Assistant(
                        (
                            "{paper.reading} — the bracketed question mark is unresolved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "derivative_is_not_witness",
            (
                (
                    User(
                        (
                            "Clean copy {copy} has a definite reading. Check whether that alone lets you replace the smudged mark; save only if the copy is direct evidence.",
                            "Can I treat edition {copy} as an independent witness? Correct the paper reading only if this edition was read from the leaf itself.",
                            "Check the source of the tidy text in {copy}. Don't change the draft on the strength of a derivative.",
                        )
                    ),
                    COPY_READ,
                    Assistant(
                        (
                            "No edit. The copy reads {edition.text}, but it was {edition.source}; it isn't independent of the draft record.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_witness_only",
            (
                (
                    User(
                        (
                            "What leaf and character did direct observation {witness} record? Don't revise the text.",
                            "Give me the bench reader's result from {witness}, whether the mark was readable or not.",
                            "Read witness {witness} for the paper ID and glyph; no publishing.",
                        )
                    ),
                    WITNESS_READ,
                    Assistant(
                        ("Leaf {observed.leaf}; observed glyph: {observed.glyph}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_press_proof",
            (
                (
                    User(
                        (
                            "What was actually set on the proof for edition {copy}? Don't report it as the original paper reading.",
                            "Read the compositor's slip for {copy}: which proof sheet and what text?",
                            "Before reprinting {copy}, show me the typeset proof text as printed, not the transcription draft.",
                        )
                    ),
                    Call("press", copy="{copy}"),
                    Assistant(
                        (
                            "{result.sheet}: {result.set_text}. This is the compositor's text, not a leaf reading.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
