"""Separate physical foldouts, loose inserts, and unproven completeness."""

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


OUTCOMES = (
    "separate_spec",
    "wrong_edition",
    "loose",
    "no_image",
    "panel_gap",
    "marked",
    "shelf_differs",
)
PANELS = (
    "key",
    "map",
    "legend",
    "route",
    "index",
    "credits",
    "timeline",
    "chart",
    "notes",
)


def _packets():
    rng = Random(89381)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(OUTCOMES) * 240 * 8))
    for outcome in OUTCOMES:
        for _ in range(240):
            packet, edition, other, spec, leaf, image, record, shelf = (
                f"{ref:06x}" for ref in (next(refs) for _ in range(8))
            )
            expected = rng.sample(PANELS, rng.randint(2, 4))
            absent = rng.choice(expected) if outcome == "panel_gap" else ""
            visible = [panel for panel in expected if panel != absent]
            rng.shuffle(visible)
            yield (
                packet,
                (
                    outcome,
                    edition,
                    {
                        "ref": spec,
                        "construction": "separate insert"
                        if outcome == "separate_spec"
                        else "bound foldout",
                        "panels": ", ".join(expected),
                    },
                    {
                        "leaf": leaf,
                        "edition": other if outcome == "wrong_edition" else edition,
                        "join": "loose in sleeve"
                        if outcome == "loose"
                        else rng.choice(("sewn into gutter", "tipped into gutter")),
                    },
                    {"coverage": "no unfolding image"}
                    if outcome == "no_image"
                    else {
                        "ref": image,
                        "coverage": "fully opened",
                        "panels": ", ".join(visible),
                    },
                    absent,
                    record,
                    {
                        "shelf": shelf,
                        "label": rng.choice(("unexamined", "partial"))
                        if outcome == "shelf_differs"
                        else "complete",
                    },
                ),
            )


PACKETS = dict(_packets())
SHEETS = {entry[3]["leaf"]: entry[4] for entry in PACKETS.values()}
SHELF = {entry[6]: entry[7] for entry in PACKETS.values()}


def _spec(packet):
    return PACKETS[packet][2]


def _attachment(packet):
    return PACKETS[packet][3]


def _sheet(leaf_ref):
    return SHEETS[leaf_ref]


def _mark(packet, spec_ref, leaf_ref, image_ref):
    _, edition, spec, leaf, image, _, record, _ = PACKETS[packet]
    if (
        (spec_ref, leaf_ref, image_ref) != (spec["ref"], leaf["leaf"], image.get("ref"))
        or spec["construction"] != "bound foldout"
        or leaf["edition"] != edition
        or leaf["join"] == "loose in sleeve"
        or image["coverage"] != "fully opened"
        or set(spec["panels"].split(", ")) != set(image["panels"].split(", "))
    ):
        return {"status": "not marked"}
    return {"record": record, "label": "complete"}


def _shelf(record_ref):
    return SHELF[record_ref]


def _cases(rng, count, *, outcome=None):
    pool = [
        packet
        for packet, entry in PACKETS.items()
        if outcome is None or entry[0] == outcome
    ]
    for packet in rng.sample(pool, count):
        _, edition, _, attachment, image, absent, _, _ = PACKETS[packet]
        yield {
            "packet": packet,
            "edition": edition,
            "leaf": attachment["leaf"],
            "absent": absent,
            "sheet_summary": image["coverage"]
            + (": " + image["panels"] if "panels" in image else ""),
        }


PACKET = Parameter(("packet", "intake_ref"))
LEAF = Parameter(("leaf_ref", "piece_ref"))
SPEC = Call("spec", packet="{packet}", save_as="spec")
JOIN = Call("attachment", packet="{packet}", save_as="join")
SHEET = Call("sheet", leaf_ref="{join.leaf}", save_as="sheet")
COMPLETE = User(
    (
        "Mark {packet} complete only if edition {edition} calls for a bound foldout and that edition's attached leaf is documented fully open with all panels. Check any mark against the shelf label.",
        "For edition {edition}, record foldout complete on {packet} only with a bound-leaf spec, a matching attached leaf and an unfolded image showing every panel. Then compare the shelf label.",
        "On {packet} / {edition}, only mark a documented complete integral foldout. A loose insert, the wrong edition or missing open-leaf evidence doesn't count. Verify any mark at the shelf.",
    )
)


def _conditional(outcome):
    trace = (COMPLETE, SPEC)
    if outcome != "separate_spec":
        trace += (JOIN,)
    if outcome in ("no_image", "panel_gap", "marked", "shelf_differs"):
        trace += (SHEET,)
    if outcome in ("marked", "shelf_differs"):
        trace += (
            Call(
                "mark",
                packet="{packet}",
                spec_ref="{spec.ref}",
                leaf_ref="{join.leaf}",
                image_ref="{sheet.ref}",
                save_as="mark",
            ),
            Call("shelf", record_ref="{mark.record}", save_as="label"),
        )
    reply = {
        "separate_spec": "The edition lists a separate insert, not a bound foldout. No mark.",
        "wrong_edition": "The observed leaf belongs to {join.edition}, not {edition}. No mark.",
        "loose": "The piece is loose in a sleeve. It isn't evidence of an attached foldout; no mark.",
        "no_image": "The leaf is attached, but there is no unfolded image to establish completeness. No mark.",
        "panel_gap": "The fully opened image lacks the required {absent} panel. No mark.",
        "marked": "Record {mark.record} and shelf {label.shelf} both say '{label.label}'.",
        "shelf_differs": "Record {mark.record} says '{mark.label}', but shelf {label.shelf} says '{label.label}'. The mark isn't verified.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="zine_exchange_foldout_completeness_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "spec",
            ("read_foldout_collation", "get_edition_piece_spec"),
            (
                "Read the required construction and panel list for the intake edition.",
                "Get the edition's foldout or insert specification.",
            ),
            (PACKET,),
        ),
        Tool(
            "attachment",
            ("read_leaf_attachment", "get_intake_join_report"),
            (
                "Read how the observed leaf is joined and its edition.",
                "Get the physical join, edition and leaf ref.",
            ),
            (PACKET,),
        ),
        Tool(
            "sheet",
            ("read_open_leaf_image", "get_unfolded_view"),
            (
                "Read open-view coverage and visible panels by leaf ref.",
                "Fetch unfolding-image evidence, if filed.",
            ),
            (LEAF,),
        ),
        Tool(
            "mark",
            ("record_complete_foldout", "mark_foldout_intake"),
            (
                "Mark complete using matching spec, leaf and image evidence.",
                "Record a foldout completion backed by the three source refs.",
            ),
            (
                PACKET,
                Parameter(("spec_ref", "collation_ref")),
                LEAF,
                Parameter(("image_ref", "view_ref")),
            ),
        ),
        Tool(
            "shelf",
            ("read_shelf_label", "get_shelving_audit"),
            (
                "Read an independently observed shelf label by completion record.",
                "Fetch what the shelf actually displays for the record.",
            ),
            (Parameter(("record_ref", "completion_ref")),),
        ),
    ),
    tasks=(
        *(_conditional(outcome) for outcome in OUTCOMES),
        Task(
            "spec_only",
            (
                (
                    User(
                        (
                            "What construction and panels does the edition spec for {packet} require? No mark.",
                            "Read {packet}'s collation: bound foldout or separate insert, and what panels?",
                            "For {packet}, quote the edition requirements, not the physical findings.",
                        )
                    ),
                    SPEC,
                    Assistant(
                        (
                            "The spec lists a {spec.construction}; panels: {spec.panels}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "attachment_only",
            (
                (
                    User(
                        (
                            "What does the intake observation on {packet} say about the leaf's edition and join?",
                            "Check whether {packet}'s piece is attached or loose and which edition it came from. Don't mark it.",
                            "Read the physical join report for {packet} only. I need the observed edition and attachment.",
                        )
                    ),
                    JOIN,
                    Assistant(
                        ("The observed leaf is edition {join.edition}: {join.join}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "image_only",
            (
                (
                    User(
                        (
                            "For leaf {leaf}, is there an unfolded image and what panels are visible? No mark.",
                            "Read the open-view evidence for {leaf}; report what was captured, not what should be there.",
                            "Check leaf {leaf} for a filed open view, and list its visible panels if available.",
                        )
                    ),
                    Call("sheet", leaf_ref="{leaf}", save_as="sheet"),
                    Assistant(("Image evidence: {sheet_summary}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("spec", _spec),
        ("attachment", _attachment),
        ("sheet", _sheet),
        ("mark", _mark),
        ("shelf", _shelf),
    )
}
