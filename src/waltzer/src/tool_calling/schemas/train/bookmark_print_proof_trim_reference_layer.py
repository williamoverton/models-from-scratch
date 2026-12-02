"""Cross-check a bookmark border measurement's reference against the layer map."""

import random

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


_ROLES = ("trim", "bleed", "ornamental artwork edge")
_GLOSSARY = {
    "trim": "Finished outline layer, distinct from the artwork border.",
    "bleed": "Artwork extension boundary beyond the finished outline.",
    "ornamental artwork edge": "Decorative border in the artwork, not the finished outline.",
}


def _records():
    rng = random.Random(82013)
    for note_no, proof_no in zip(
        rng.sample(range(10000, 99999), 640), rng.sample(range(10000, 99999), 640)
    ):
        note, proof = f"M{note_no}", f"P{proof_no}"
        tags = [f"L{n}" for n in rng.sample(range(10, 99), 3)]
        layers = dict(zip(tags, rng.sample(_ROLES, len(_ROLES))))
        live = rng.randint(3, 15)
        edit = rng.choice(
            (
                "relabeled decorative layer",
                "replaced layer index",
                "renamed artwork groups",
            )
        )
        tag = rng.choice(tags)
        observed_rev = live + rng.choice((-1, 0, 0, 0))
        marked = rng.choice((layers[tag], layers[tag], *_ROLES))
        if rng.randrange(6) == 0:
            tag = f"L{rng.choice(sorted(set(range(10, 99)) - {int(t[1:]) for t in tags}))}"
        amount = f"{rng.randint(10, 90) / 10:.1f} mm"
        yield note, (proof, live, layers, edit, observed_rev, tag, marked, amount)


_NOTES = dict(_records())
_PROOFS = {record[0]: note for note, record in _NOTES.items()}


def _measurement(note):
    proof, _, _, _, revision, tag, marked, amount = _NOTES[note]
    return {
        "proof": proof,
        "rev": revision,
        "tag": tag,
        "marked": marked,
        "value": amount,
    }


def _layer_map(proof):
    _, revision, layers, *_ = _NOTES[_PROOFS[proof]]
    return {
        "rev": revision,
        "layers": "; ".join(f"{tag}: {role}" for tag, role in layers.items()),
    }


def _verify(proof, note):
    memo = _measurement(note)
    _, current, layers, *_ = _NOTES[_PROOFS[proof]]
    role = layers.get(memo["tag"])
    if memo["proof"] != proof:
        finding = "Unverified: the memo names another proof."
    elif memo["rev"] != current:
        finding = f"Unverified: the memo is for rev {memo['rev']}, but the layer map is rev {current}."
    elif role is None:
        finding = f"Unverified: layer tag {memo['tag']} is absent from the current map."
    elif role != memo["marked"]:
        finding = f"Conflict: the map calls {memo['tag']} {role}; the memo calls it {memo['marked']}."
    else:
        finding = (
            f"Verified: {memo['value']} references the {role} layer ({memo['tag']})."
        )
    return {"finding": finding}


def _change(proof):
    _, revision, _, edit, *_ = _NOTES[_PROOFS[proof]]
    return {"rev": revision, "edit": edit}


def _definition(term):
    return {"meaning": _GLOSSARY[term]}


def _cases(rng, count):
    for note in rng.sample(tuple(_NOTES), count):
        yield {"note": note, "proof": _NOTES[note][0], "term": rng.choice(_ROLES)}


NOTE = Parameter(("note", "measurement_memo"))
PROOF = Parameter(("proof", "proof_id"))
TERM = Parameter(("term", "layer_role"))
MEASURE = Call("measurement", note="{note}", save_as="memo")

SIMULATIONS = {
    "measurement": (direct_case, _measurement),
    "layer_map": (direct_case, _layer_map),
    "verify": (direct_case, _verify),
    "change": (direct_case, _change),
    "definition": (direct_case, _definition),
}

SCHEMA = Schema(
    id="bookmark_print_proof_trim_reference_layer",
    offer_all_tools=True,
    tools=(
        Tool(
            "measurement",
            ("read_border_memo", "measurement_annotation"),
            (
                "Read the value, marked reference, tag and proof revision from a memo.",
                "Retrieve the border measurement as recorded, without verifying it.",
            ),
            (NOTE,),
        ),
        Tool(
            "layer_map",
            ("current_artwork_layers", "proof_layer_key"),
            (
                "Read current revision and layer tag definitions for a proof.",
                "List the proof's trim, bleed and decorative layer tags.",
            ),
            (PROOF,),
        ),
        Tool(
            "verify",
            ("verify_measurement_layer", "crosscheck_reference_tag"),
            (
                "Compare a measurement memo's revision, tag and role with its proof's layer map.",
                "Confirm or dispute the memo's edge classification against the independent layer index.",
            ),
            (PROOF, NOTE),
        ),
        Tool(
            "change",
            ("latest_layer_edit", "artwork_map_history"),
            (
                "Read the latest layer-map edit note and revision.",
                "Look up what changed in the proof's latest map revision.",
            ),
            (PROOF,),
        ),
        Tool(
            "definition",
            ("define_edge_role", "artwork_legend_glossary"),
            (
                "Explain a layer role without reading a proof or measurement.",
                "Read the glossary entry for an artwork edge term.",
            ),
            (TERM,),
        ),
    ),
    tasks=(
        Task(
            "identify_reference",
            (
                (
                    User(
                        (
                            "Check whether border memo {note} measured trim, bleed, or the decorative edge. Verify against its proof's layer map.",
                            "Which reference layer does {note} actually measure? Cross-check the map and tell me if they don't agree.",
                            "Resolve the edge type for {note} using both its annotation and the current artwork layers.",
                        )
                    ),
                    MEASURE,
                    Call("verify", proof="{memo.proof}", note="{note}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "memo_only",
            (
                (
                    User(
                        (
                            "Read {note} as written. What value and edge were noted? Don't validate it yet.",
                            "I only have memo {note}. What does it claim? Leave the reference unconfirmed.",
                            "Transcribe the measurement and its marked reference from {note}, not the proof map.",
                        )
                    ),
                    MEASURE,
                    Assistant(
                        (
                            "The memo records {memo.value} at {memo.tag} ({memo.marked}), proof {memo.proof} rev {memo.rev}. That is not a verified reference.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "map_only",
            (
                (
                    User(
                        (
                            "List the current layer tags on {proof} and what they mean.",
                            "What's the current layer key for bookmark proof {proof}?",
                            "On {proof}, which tags are trim, bleed and ornamental artwork? Use the layer map only.",
                        )
                    ),
                    Call("layer_map", proof="{proof}"),
                    Assistant(("Map rev {result.rev}: {result.layers}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "last_edit",
            (
                (
                    User(
                        (
                            "What changed in the latest layer-map revision for {proof}?",
                            "Read the most recent map edit note for {proof}.",
                            "What's the current map revision of {proof}, and what edit is logged for it?",
                        )
                    ),
                    Call("change", proof="{proof}"),
                    Assistant(("Rev {result.rev}: {result.edit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "terminology",
            (
                (
                    User(
                        (
                            "What does '{term}' mean in the bookmark artwork legend?",
                            "Give me the glossary definition of {term}, not a measurement.",
                            "How should I read the layer role '{term}'? Define the term only.",
                        )
                    ),
                    Call("definition", term="{term}"),
                    Assistant(("{result.meaning}",)),
                ),
            ),
            _cases,
        ),
    ),
)
