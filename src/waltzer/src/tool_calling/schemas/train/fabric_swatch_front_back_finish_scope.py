"""Attribute finish statements to swatch faces without inferring from appearance."""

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


def _records():
    rng = Random(60291)
    rows = {}
    for code in rng.sample(range(0x10000, 0xFFFFF), 640):
        first, second = rng.sample(("dot", "ring", "bar", "star", "cross", "arc"), 2)
        front, back = rng.choice(((first, second), (second, first)))
        source = rng.choice((front, front, front, "unrecorded", "triangle"))
        visible = rng.choice(
            ((first, second), (first, second), (first, first), (first, "illegible"))
        )
        compare = rng.choice((front, front, front, back, "unrecorded"))
        f1, f2, f3 = rng.sample(
            ("brushed", "calendered", "sanded", "glazed", "uncoated", "waxed"), 3
        )
        reports = [(first, f1), (second, rng.choice((f1, f2)))]
        if rng.randrange(3) == 0:
            reports.append((rng.choice((first, second)), f3))
        if rng.randrange(4) == 0:
            reports.append(("unmarked", "softened"))
        a1 = rng.choice(("matte", "glossy", "mottled", "smooth"))
        a2 = rng.choice((a1, "matte", "glossy", "napped"))
        rows[f"S{code:x}"] = (visible, source, compare, tuple(reports), (a1, a2))
    return rows


_ROWS = _records()


def _marks(swatch):
    left, right = _ROWS[swatch][0]
    return f"Image A: {left}; image B: {right}."


def _supplier(swatch):
    mark = _ROWS[swatch][1]
    return (
        f"Supplier calls the {mark} mark front."
        if mark != "unrecorded"
        else "Supplier's front mark is unrecorded."
    )


def _looks(swatch):
    left, right = _ROWS[swatch][4]
    return f"Image A looks {left}; image B looks {right}. Appearance does not establish finish or orientation."


def _scope(swatch):
    marks, source, _, reports, _ = _ROWS[swatch]
    resolved = marks.count(source) == 1
    other = (
        next((mark for mark in marks if mark != source and mark != "illegible"), None)
        if resolved
        else None
    )
    statements = []
    for i, (mark, finish) in enumerate(reports, 1):
        face = (
            "front"
            if resolved and mark == source
            else "back"
            if mark == other
            else "unassigned"
        )
        statements.append(f"{i}: {mark} {finish} ({face})")
    conflicts = [
        mark
        for mark in dict.fromkeys(mark for mark, _ in reports)
        if mark != "unmarked"
        and len({finish for m, finish in reports if m == mark}) > 1
    ]
    return {
        "front": source if resolved else "unresolved",
        "statements": "; ".join(statements),
        "basis": f"Images {'/'.join(marks)}; supplier front {source}.",
        "conflict": f"Conflicting finish reports for {', '.join(conflicts)}."
        if conflicts
        else "No contradictory marked finish reports.",
    }


def _verify(swatch, front):
    observed = _ROWS[swatch][2]
    if observed == "unrecorded":
        return "No front mark in the receiving inspector's independent check."
    if front == "unresolved":
        return f"Receiving inspector saw {observed} at the front, but the source attribution was unresolved."
    if observed != front:
        return f"Orientation conflict: source points to {front}, receiving inspector observed {observed}. Treat the face labels as disputed."
    return f"Receiving inspector independently observed {observed} at the front; orientation agrees."


def _cases(rng, count):
    for swatch in rng.sample(tuple(_ROWS), count):
        yield {"swatch": swatch}


SWATCH = Parameter(("swatch", "sample_ref"))
FRONT = Parameter(("front", "expected_front_mark"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("marks", _marks),
        ("supplier", _supplier),
        ("looks", _looks),
        ("scope", _scope),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "fabric_swatch_front_back_finish_scope",
    (
        Tool(
            "marks",
            ("read_face_marks", "inspect_photo_tags"),
            (
                "Read the two photo marks.",
                "Return image face tags, not their orientation.",
            ),
            (SWATCH,),
        ),
        Tool(
            "supplier",
            ("read_supplier_orientation", "lookup_front_designation"),
            (
                "Read the supplier's front mark.",
                "Fetch the supplier's face designation.",
            ),
            (SWATCH,),
        ),
        Tool(
            "looks",
            ("read_surface_looks", "list_visual_face_notes"),
            (
                "Read appearance observations only.",
                "List recorded visual traits by image.",
            ),
            (SWATCH,),
        ),
        Tool(
            "scope",
            ("attribute_finish_reports", "resolve_finish_faces"),
            (
                "Assign finish reports using marks and supplier orientation.",
                "Map statements to faces without merging contradictions.",
            ),
            (SWATCH,),
        ),
        Tool(
            "verify",
            ("compare_receiving_orientation", "check_front_mark_readback"),
            (
                "Compare a proposed front mark with the receiving inspection.",
                "Check orientation against independent receiving evidence.",
            ),
            (SWATCH, FRONT),
        ),
    ),
    (
        Task(
            "marks",
            (
                (
                    User(
                        (
                            "Read the visible tags on both images for {swatch}.",
                            "Which marks are legible in the photos of {swatch}?",
                            "Show the two photographed labels on {swatch}, without assigning a front.",
                        )
                    ),
                    Call("marks", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "supplier_orientation",
            (
                (
                    User(
                        (
                            "What mark does the supplier call the front of {swatch}?",
                            "Read the supplier's orientation entry for {swatch}, not the photos.",
                            "For {swatch}, look up the vendor's front-face designation only.",
                        )
                    ),
                    Call("supplier", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "appearance",
            (
                (
                    User(
                        (
                            "Describe the recorded look of each image of {swatch}; no finish inference.",
                            "For {swatch}, tell me what the faces look like, not how they were finished.",
                            "Show only the visual observations for the two images of {swatch}.",
                        )
                    ),
                    Call("looks", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "attribution",
            (
                (
                    User(
                        (
                            "Attribute each finish statement for {swatch} to a face when the marks and supplier support it.",
                            "Which finish notes for {swatch} belong to front or back? Keep contradictions separate.",
                            "Sort the {swatch} finish reports using the face tags and the supplier's orientation; leave unknowns unassigned.",
                        )
                    ),
                    Call("scope", swatch="{swatch}"),
                    Assistant(
                        ("{result.basis} {result.statements}. {result.conflict}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_attribution",
            (
                (
                    User(
                        (
                            "Attribute the finish reports for {swatch}, then check the orientation against receiving inspection. Leave the catalog unchanged.",
                            "For {swatch}, compare the front mark used for finish attribution with what receiving saw. Keep the separate reports.",
                            "Work out the source finish assignments for {swatch} and cross-check the front designation with the receiving inspector; don't edit anything.",
                        )
                    ),
                    Call("scope", swatch="{swatch}", save_as="source"),
                    Call("verify", swatch="{swatch}", front="{source.front}"),
                    Assistant(
                        ("Source: {source.statements}. {source.conflict} {result}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "appearance_is_not_attribution",
            (
                (
                    User(
                        (
                            "I'm tempted to copy one finish across both sides of {swatch} just from the photos. Read the recorded appearance first.",
                            "Do the surface looks of {swatch} alone justify giving both faces one finish? Tell me what the photos show.",
                            "Before anyone changes {swatch}, tell me whether the appearance notes alone prove a shared finish.",
                        )
                    ),
                    Call("looks", swatch="{swatch}"),
                    Assistant(
                        (
                            "{result} I wouldn't copy a finish on that evidence; nothing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
