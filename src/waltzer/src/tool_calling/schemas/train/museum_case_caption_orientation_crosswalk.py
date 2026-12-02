"""Translate historical viewer sides and corroborate them with the installation register."""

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


SIDES = ("left", "right")
FACES = ("front", "back")


def _side(side, old_face, new_face):
    return side if old_face == new_face else SIDES[1 - SIDES.index(side)]


def _records():
    rng = Random(36519)
    records, register = {}, {}
    for index, key in enumerate(rng.sample(range(1000, 9999), 800)):
        face, visitor_face = rng.choices(FACES, k=2)
        side = rng.choice(SIDES)
        expected = _side(side, face, visitor_face)
        branch = ("agree", "conflict", "no_view", "no_placement")[index % 4]
        accession, neighbor = (f"A{n}" for n in rng.sample(range(100, 999), 2))
        ref = f"V{key}"
        records[ref] = (
            accession,
            side,
            "unknown" if branch == "no_view" else face,
            visitor_face,
            rng.choice(
                ("brass scale", "glass float", "walnut tray", "map tube", "ink bottle")
            ),
        )
        register[ref] = {neighbor: rng.choice(SIDES)}
        if branch != "no_placement":
            register[ref][accession] = {
                "agree": expected,
                "conflict": _side(expected, "front", "back"),
                "no_view": rng.choice(SIDES),
            }[branch]
    return records, register


RECORDS, REGISTER = _records()


def _source(ref):
    accession, side, face, _, _ = RECORDS[ref]
    return {"accession": accession, "side": side, "observer_face": face}


def _entrance(ref):
    return {"visitor_face": RECORDS[ref][3]}


def _convert(side, from_face, to_face):
    if side not in SIDES or from_face not in FACES or to_face not in FACES:
        return {"side": "undetermined"}
    return {"side": _side(side, from_face, to_face)}


def _placement(ref, accession):
    return {"visitor_side": REGISTER[ref].get(accession, "unrecorded")}


def _caption(ref):
    _, side, _, _, item = RECORDS[ref]
    return {"wording": f"{item.capitalize()} on the {side}"}


def _branch(ref):
    accession, side, face, visitor_face, _ = RECORDS[ref]
    observed = _placement(ref, accession)["visitor_side"]
    if face == "unknown":
        return "no_view"
    if observed == "unrecorded":
        return "no_placement"
    return "agree" if _side(side, face, visitor_face) == observed else "conflict"


def _cases(rng, count, *, branch=None):
    pool = [ref for ref in RECORDS if branch is None or _branch(ref) == branch]
    yield from (
        {"ref": ref, "accession": RECORDS[ref][0]} for ref in rng.sample(pool, count)
    )


RECONCILE = User(
    (
        "For {ref}, translate the old caption's side to today's visitor view and verify the accession in the installation register; report any uncertainty.",
        "Check whether the historical left/right in {ref} maps to the object's current position. Use the documented view and register; don't edit.",
        "Reconcile {ref}'s old side with where visitors see that accession now. Keep the result uncertain if orientation or placement isn't corroborated.",
    )
)


def _reconcile(branch, answer):
    trace = (RECONCILE, Call("source", ref="{ref}", save_as="source"))
    if branch != "no_view":
        trace += (
            Call("entrance", ref="{ref}", save_as="entrance"),
            Call(
                "convert",
                side="{source.side}",
                from_face="{source.observer_face}",
                to_face="{entrance.visitor_face}",
                save_as="mapped",
            ),
        )
    trace += (
        Call(
            "placement", ref="{ref}", accession="{source.accession}", save_as="placed"
        ),
        Assistant((answer,)),
    )
    return Task(branch, (trace,), partial(_cases, branch=branch))


def _read(id, call, prompts, answer):
    return Task(id, ((User(prompts), call, Assistant((answer,))),), _cases)


REF = Parameter(("ref", "case_id"))
ACCESSION = Parameter(("accession", "object_id"))
SCHEMA = Schema(
    "museum_case_caption_orientation_crosswalk",
    (
        Tool(
            "source",
            ("read_view_note", "archival_sides"),
            (
                "Read the old side, viewer face and object ID.",
                "Look up historical viewing evidence.",
            ),
            (REF,),
        ),
        Tool(
            "entrance",
            ("read_visitor_face", "current_case_view"),
            ("Find the public viewing face.", "Read the current entrance plan."),
            (REF,),
        ),
        Tool(
            "convert",
            ("map_view_side", "translate_case_side"),
            (
                "Mirror left/right only for opposite faces.",
                "Translate a side between front and back views.",
            ),
            (
                Parameter(("side", "old_side")),
                Parameter(("from_face", "historical_face")),
                Parameter(("to_face", "visitor_face")),
            ),
        ),
        Tool(
            "placement",
            ("read_install_position", "registered_side"),
            (
                "Read an accession's visitor side from the install register.",
                "Look up physical placement by accession.",
            ),
            (REF, ACCESSION),
        ),
        Tool(
            "caption",
            ("read_original_caption", "transcribed_label"),
            ("Read the archived wording verbatim.", "Get the historical label text."),
            (REF,),
        ),
    ),
    (
        _reconcile(
            "agree",
            "The old {source.side} maps to visitor {mapped.side}, confirmed by the install register for {source.accession}.",
        ),
        _reconcile(
            "conflict",
            "The old view maps to visitor {mapped.side}, but the register has {source.accession} on visitor {placed.visitor_side}. The references disagree.",
        ),
        _reconcile(
            "no_view",
            "The original viewer face is undocumented. The register says visitor {placed.visitor_side}, but that doesn't tell us how to translate the old {source.side}.",
        ),
        _reconcile(
            "no_placement",
            "The documented views give visitor {mapped.side}. The register has no placement for {source.accession}, so that side isn't corroborated.",
        ),
        _read(
            "wording",
            Call("caption", ref="{ref}"),
            (
                "Quote the original label for {ref}, without translating sides.",
                "I just need the historical wording for {ref}.",
                "Read the old caption for {ref} verbatim.",
            ),
            "“{result.wording}”",
        ),
        _read(
            "entrance",
            Call("entrance", ref="{ref}"),
            (
                "Which face do visitors approach in {ref}?",
                "Read the current visitor plan for {ref}; what side of the case do we look from?",
                "Is the public viewpoint for {ref} front or back?",
            ),
            "Visitors view the case from the {result.visitor_face}.",
        ),
        _read(
            "physical",
            Call("placement", ref="{ref}", accession="{accession}"),
            (
                "Consult only the install register for {accession} in {ref}.",
                "What visitor-side entry does the register have for {accession} in {ref}?",
                "Read the recorded physical placement for {ref}, accession {accession}, without using the caption.",
            ),
            "The register entry for {accession} is {result.visitor_side}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("source", _source),
        ("entrance", _entrance),
        ("convert", _convert),
        ("placement", _placement),
        ("caption", _caption),
    )
}
