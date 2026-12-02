"""Resolve one uncertain label glyph only when independent archive witnesses agree."""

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

_RULE = "Same-label, separate originals must agree on a glyph the image allows; otherwise keep ?."


def _fixtures():
    rng = Random(318605)
    ids = iter(rng.sample(range(10000, 100000), 4 * 280))
    for _ in range(280):
        label, copy_ref, image_ref, neighbor = (f"T-{next(ids)}" for _ in range(4))
        prefix = rng.choice(("B", "D", "H", "K", "M", "R", "W"))
        suffix = rng.randint(10, 99)
        first, other = rng.choice(("O0", "I1", "S5", "Z2", "B8"))
        if rng.randrange(2):
            first, other = other, first
        state = rng.choice(
            (
                "agree",
                "agree",
                "copy_conflict",
                "image_conflict",
                "derivative",
                "neighbor",
                "unreadable",
            )
        )
        yield (
            label,
            {
                "mask": f"{prefix}?{suffix}",
                "copies": copy_ref,
                "image": image_ref,
                "ledger": first,
                "register": other if state == "copy_conflict" else first,
                "register_label": neighbor if state == "neighbor" else label,
                "register_origin": "ledger copy"
                if state == "derivative"
                else "separate original",
                "glyphs": ""
                if state == "unreadable"
                else other
                if state == "image_conflict"
                else "".join(sorted(first + other)),
            },
        )


_LABELS = dict(_fixtures())
_COPIES = {row["copies"]: label for label, row in _LABELS.items()}
_IMAGES = {row["image"]: label for label, row in _LABELS.items()}


def _manifest(label):
    row = _LABELS[label]
    return {
        "pattern": row["mask"],
        "copies": row["copies"],
        "image": row["image"],
        "rule": _RULE,
    }


def _rule(label):
    _LABELS[label]  # The archive applies the same policy throughout this collection.
    return {"rule": _RULE}


def _copies(packet):
    label = _COPIES[packet]
    row = _LABELS[label]
    return {
        "ledger": row["ledger"],
        "register": row["register"],
        "register_label": row["register_label"],
        "register_origin": row["register_origin"],
    }


def _image(frame):
    return {"possible": _LABELS[_IMAGES[frame]]["glyphs"] or "unreadable"}


def _compare(label, packet, frame):
    if _COPIES[packet] != label or _IMAGES[frame] != label:
        return {
            "text": _LABELS[label]["mask"],
            "note": "Evidence bundle points to a different label.",
        }
    row = _LABELS[label]
    ledger, register, glyphs = row["ledger"], row["register"], row["glyphs"]
    if row["register_label"] != label:
        note = f"Register reads {register} but belongs to {row['register_label']}, not this label."
    elif row["register_origin"] == "ledger copy":
        note = (
            f"Both copies read {ledger}, but the register was copied from the ledger."
        )
    elif ledger != register:
        note = f"Ledger reads {ledger}, register {register}; image allows {glyphs or 'no readable glyph'}."
    elif ledger not in glyphs:
        note = f"Both originals read {ledger}; image reads {glyphs or 'unreadable'}."
    else:
        return {
            "text": row["mask"].replace("?", ledger),
            "note": f"Both originals read {ledger}; image allows {glyphs}.",
        }
    return {"text": row["mask"], "note": note}


def _cases(rng, count):
    for label in rng.sample(tuple(_LABELS), count):
        row = _LABELS[label]
        yield {"label": label, "packet": row["copies"], "frame": row["image"]}


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


_LABEL = Parameter(("label", "label_ref"))
_PACKET = Parameter(("packet", "copy_bundle"))
_FRAME = Parameter(("frame", "image_ref"))
_MANIFEST = Call("manifest", label="{label}", save_as="manifest")

SCHEMA = Schema(
    "municipal_tree_label_archive_transcription_conflict",
    (
        Tool(
            "manifest",
            ("label_evidence_index", "find_label_witnesses"),
            (
                "Find the label pattern and its archival evidence references.",
                "Read the label's witness index and glyph policy.",
            ),
            (_LABEL,),
        ),
        Tool(
            "rule",
            ("read_glyph_policy", "label_reading_rule"),
            (
                "Read the archive rule for replacing an uncertain character.",
                "Look up the label transcription standard.",
            ),
            (_LABEL,),
        ),
        Tool(
            "copies",
            ("read_label_copies", "copy_glyph_sources"),
            (
                "Read archival glyphs, copy origins and label links.",
                "Fetch the ledger and register character evidence.",
            ),
            (_PACKET,),
        ),
        Tool(
            "image",
            ("read_image_glyphs", "image_glyph_options"),
            (
                "Read the recorded image transcription candidates.",
                "Get the possible glyphs reported from the label image.",
            ),
            (_FRAME,),
        ),
        Tool(
            "compare",
            ("compare_label_witnesses", "reconcile_label_glyph"),
            (
                "Apply the archive rule to the linked copy packet and image.",
                "Check whether the label's originals and image support a glyph.",
            ),
            (_LABEL, _PACKET, _FRAME),
        ),
    ),
    (
        _task(
            "locate_witnesses",
            (
                "Which copy packet and image are indexed for label {label}? Don't reconcile them yet.",
                "Get me the witness references for {label}, not a new reading.",
                "Where should I look for the evidence on {label}? Just the index, please.",
            ),
            _MANIFEST,
            Assistant(
                (
                    "Pattern {manifest.pattern}; copy packet {manifest.copies}; image {manifest.image}.",
                )
            ),
        ),
        _task(
            "policy_only",
            (
                "Remind me what glyph rule covers {label}; I haven't asked you to change the reading.",
                "For {label}, what evidence is required to fill an uncertain character? Rule only.",
                "Before I review {label}, pull the transcription policy, not a suggested correction.",
            ),
            Call("rule", label="{label}"),
            Assistant(("{result.rule} No metadata changed.",)),
        ),
        _task(
            "copies_only",
            (
                "Quote the two copy readings and provenance in {packet}, without choosing a winner.",
                "What glyphs do the ledger and register give in copy packet {packet}? Include the register link and origin.",
                "Read {packet}; I need what each copy says and whether the register was copied.",
            ),
            Call("copies", packet="{packet}"),
            Assistant(
                (
                    "Ledger: {result.ledger}. Register: {result.register}, linked to {result.register_label} ({result.register_origin}).",
                )
            ),
        ),
        _task(
            "image_only",
            (
                "What characters did the image reader allow for frame {frame}? No other sources.",
                "Tell me what's visible according to the image transcription for {frame}.",
                "Just read the uncertain glyph options in the archived image record {frame}.",
            ),
            Call("image", frame="{frame}"),
            Assistant(("Recorded image reading: {result.possible}.",)),
        ),
        _task(
            "compare_witnesses",
            (
                "Check the uncertain glyph on {label} against the copies and image under the archive rule. Report only.",
                "What reading does the evidence support for {label}? Keep any dispute visible and don't edit.",
                "Use the archive policy to compare the two copies with the image for {label}; leave the catalog unchanged.",
            ),
            _MANIFEST,
            Call("copies", packet="{manifest.copies}", save_as="copies"),
            Call("image", frame="{manifest.image}", save_as="image"),
            Call(
                "compare",
                label="{label}",
                packet="{manifest.copies}",
                frame="{manifest.image}",
            ),
            Assistant(("Reading: {result.text}. {result.note} No catalog edit.",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("manifest", _manifest),
        ("rule", _rule),
        ("copies", _copies),
        ("image", _image),
        ("compare", _compare),
    )
}
