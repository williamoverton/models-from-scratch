"""Link clerical count notes only when both local source sheets identify the same line."""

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


def _fixtures():
    rng = Random(39044)
    fixtures, pools = {}, {}
    states = ["confirmed", "no_anchor", "no_index", "disputed"] * 200
    rng.shuffle(states)
    for note, state in zip(
        map(str, rng.sample(range(1000, 9999), len(states))), states
    ):
        order = f"O{rng.randrange(10000, 99999)}"
        anchor, other_anchor = rng.sample(
            ("bay-A", "bay-B", "grid-C", "grid-D", "rack-E", "rack-F"), 2
        )
        part, other_part = rng.sample(
            ("end pin", "strap", "valve cap", "bridge pad", "peg sleeve", "case foot"),
            2,
        )
        line, other_line = rng.sample(tuple("ABCDEFGH"), 2)
        quantity = rng.randint(1, 12)
        observed_anchor = None if state == "no_anchor" else anchor
        near_anchor = anchor + "2"
        index = {near_anchor: other_line}
        if state != "no_index":
            index[anchor] = line
        signed_anchor, signed_part = anchor, part
        if state == "disputed":
            mismatch = rng.choice(("anchor", "part", "both"))
            if mismatch in ("anchor", "both"):
                signed_anchor = other_anchor
            if mismatch in ("part", "both"):
                signed_part = other_part
        entry = {
            "order": order,
            "anchor": observed_anchor or "absent",
            "part": part,
            "quantity": quantity,
            "index": index,
            "near_anchor": near_anchor,
            "manifest": {
                line: (signed_anchor, signed_part),
                other_line: (near_anchor, part),
            },
            "previous": rng.choice(
                ("no link", f"{order} line {line}", f"{order} line {other_line}")
            ),
            "receipt": f"J{rng.randrange(10000, 99999)}",
        }
        fixtures[note] = entry
        pools.setdefault(state, []).append(note)
    return fixtures, pools


NOTES, POOLS = _fixtures()


def _entry(note, order):
    entry = NOTES[note]
    return entry if entry["order"] == order else None


def _scan(note):
    entry = NOTES[note]
    return {key: entry[key] for key in ("order", "anchor", "part", "quantity")}


def _index(note, order, anchor):
    entry = _entry(note, order)
    if not entry or anchor == "absent":
        return {"line": "none"}
    if anchor in entry["index"]:
        return {"line": entry["index"][anchor]}
    near = entry["near_anchor"]
    if near.startswith(anchor):
        return {"line": "none", "near": f"{near} → {entry['index'][near]}"}
    return {"line": "none"}


def _manifest(note, order, line):
    entry = _entry(note, order)
    if not entry or line not in entry["manifest"]:
        return {"status": "no signed line"}
    anchor, part = entry["manifest"][line]
    return {"anchor": anchor, "part": part}


def _link(note, order, line):
    scan = _scan(note)
    signed = _manifest(note, order, line)
    if (
        scan["order"] != order
        or scan["anchor"] == "absent"
        or _index(note, order, scan["anchor"])["line"] != line
        or signed != {"anchor": scan["anchor"], "part": scan["part"]}
    ):
        return {"status": "refused: exact sources do not agree"}
    return {"receipt": NOTES[note]["receipt"]}


def _register(note):
    return {"record": NOTES[note]["previous"]}


def _cases(rng, count, *, state=None):
    for note in rng.sample(list(NOTES) if state is None else POOLS[state], count):
        entry = NOTES[note]
        yield {
            "note": note,
            "order": entry["order"],
            "anchor": entry["anchor"],
            "line": rng.choice(tuple(entry["manifest"])),
        }


NOTE = Parameter(("note", "annotation_id"))
ORDER = Parameter(("order", "packing_order"))
ANCHOR = Parameter(("anchor", "exact_marker"))
LINE = Parameter(("line", "order_line"))
SCAN = Call("scan", save_as="slip", note="{note}")
INDEX = Call(
    "index",
    save_as="index",
    note="{note}",
    order="{slip.order}",
    anchor="{slip.anchor}",
)
SIGNED = Call(
    "manifest",
    save_as="signed",
    note="{note}",
    order="{slip.order}",
    line="{index.line}",
)
LINK_WHEN_EXACT = User(
    (
        "Link quantity note {note} to its packing line only if the exact anchor and signed line agree.",
        "File the count note {note} on the correct order line if both sources confirm it. No guesswork.",
        "Please attach annotation {note} when you can prove an exact target from the slip and signed sheet.",
    )
)


def _conditional(state, calls, reply):
    return Task(
        f"link_{state}",
        ((LINK_WHEN_EXACT, SCAN, *calls, Assistant((reply,))),),
        partial(_cases, state=state),
    )


def _read(name, prompts, call, reply, *, state=None):
    return Task(
        name,
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, state=state),
    )


SCHEMA = Schema(
    "instrument_order_packing_annotation_target_resolution",
    tools=(
        Tool(
            "scan",
            ("read_quantity_slip", "scan_annotation_fields"),
            (
                "Read the slip's order, literal anchor, part and written count.",
                "Get the original note transcription, including missing anchors.",
            ),
            (NOTE,),
        ),
        Tool(
            "index",
            ("lookup_exact_packing_anchor", "anchor_line_index"),
            (
                "Look up the exact anchor in the note packet's order index.",
                "Find the indexed line by literal marker; near hits are only hints.",
            ),
            (NOTE, ORDER, ANCHOR),
        ),
        Tool(
            "manifest",
            ("read_signed_packing_line", "signed_line_identity"),
            (
                "Read the independent signed line's anchor and part.",
                "Check an order line's signed identity, not the index pointer.",
            ),
            (NOTE, ORDER, LINE),
        ),
        Tool(
            "link",
            ("link_count_annotation", "attach_quantity_note"),
            (
                "Attach a note to a verified line in the local draft; leave quantities as written.",
                "File the clerical note link after exact source agreement.",
            ),
            (NOTE, ORDER, LINE),
        ),
        Tool(
            "register",
            ("read_annotation_register", "count_note_link_history"),
            (
                "Read the prior draft link recorded for a note.",
                "Show historical filing, not evidence for the exact line.",
            ),
            (NOTE,),
        ),
    ),
    tasks=(
        _conditional(
            "confirmed",
            (
                INDEX,
                SIGNED,
                Call("link", note="{note}", order="{slip.order}", line="{index.line}"),
            ),
            "The index and signed line agree on {slip.anchor}, {slip.part}. Linked note {note} to line {index.line} on {slip.order} ({result.receipt}); no quantities changed.",
        ),
        _conditional(
            "no_anchor",
            (),
            "I didn't link note {note}: the slip has no exact anchor for its {slip.part} count. Please supply the missing marker.",
        ),
        _conditional(
            "no_index",
            (INDEX,),
            "I didn't link note {note}: there is no exact index entry for {slip.anchor}. The near hit ({index.near}) is not proof.",
        ),
        _conditional(
            "disputed",
            (INDEX, SIGNED),
            "I didn't link it. The slip says {slip.anchor} / {slip.part}; indexed line {index.line} is signed {signed.anchor} / {signed.part}.",
        ),
        _read(
            "scan_only",
            (
                "Read count note {note} exactly as written; don't attach it.",
                "What order, marker, part and quantity are on slip {note}?",
                "Transcribe annotation {note}; I haven't approved filing it.",
            ),
            SCAN,
            "Slip {note}: order {slip.order}, anchor {slip.anchor}, {slip.part} × {slip.quantity}. No link made.",
        ),
        _read(
            "exact_pointer",
            (
                "For note packet {note} and order {order}, what line does the index point to for {anchor}?",
                "Read just the index pointer for exact marker {anchor} in {order}, packet {note}.",
                "Look up {anchor} in the {order} packing index from packet {note}; don't file anything.",
            ),
            Call("index", note="{note}", order="{order}", anchor="{anchor}"),
            "The exact index entry points to line {result.line}. This alone doesn't confirm a link.",
            state="confirmed",
        ),
        _read(
            "signed_line",
            (
                "What anchor and part are signed for line {line}, order {order}, in note packet {note}?",
                "Read the signed identity of {order} line {line} from packet {note}, not the index.",
                "Pull the signed manifest for order {order}, line {line}, from packet {note}.",
            ),
            Call("manifest", note="{note}", order="{order}", line="{line}"),
            "The signed line says {result.anchor} / {result.part}.",
        ),
        _read(
            "history",
            (
                "Was note {note} already linked in the draft? Read the existing register only.",
                "Check the recorded attachment history for {note}, without making a new link.",
                "What does the existing filing register say for annotation {note}?",
            ),
            Call("register", note="{note}"),
            "Prior register entry: {result.record}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "scan": (direct_case, _scan),
    "index": (direct_case, _index),
    "manifest": (direct_case, _manifest),
    "link": (direct_case, _link),
    "register": (direct_case, _register),
}
