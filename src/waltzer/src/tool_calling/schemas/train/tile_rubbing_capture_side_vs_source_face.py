"""Keep the orientation of a rubbing image separate from its source tile face."""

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


SIDES = ("top", "right", "bottom", "left")
MARKS = ("half rosette", "forked leaf", "pearl cluster", "double chevron", "split bud")


def _records():
    rng = Random(60173)
    keys = iter(rng.sample(range(1000, 10000), 3 * 224))
    records = {}
    for condition in ("missing", "conflict", "agrees"):
        for _ in range(224):
            capture_side, face_side = rng.choices(SIDES, k=2)
            mark = rng.choice(MARKS)
            observed_side = (
                rng.choice([s for s in SIDES if s != face_side])
                if condition == "conflict"
                else face_side
            )
            records[f"RB-{next(keys)}"] = {
                "capture": {"side": capture_side, "mark": mark},
                "crosswalk": (
                    {"status": "not documented"}
                    if condition == "missing"
                    else {
                        "status": "signed",
                        "capture_side": capture_side,
                        "face_side": face_side,
                        "mark": mark,
                    }
                ),
                "survey": {"mark": mark, "face_side": observed_side},
            }
    return records


RECORDS = _records()


def _capture(ref):
    return RECORDS[ref]["capture"]


def _crosswalk(ref):
    return RECORDS[ref]["crosswalk"]


def _survey(ref):
    return RECORDS[ref]["survey"]


def _landmark(ref, mark):
    row = _survey(ref)
    return (
        {"observed_side": row["face_side"]}
        if row["mark"] == mark
        else {"status": "unseen"}
    )


def _branch(ref):
    crosswalk = _crosswalk(ref)
    if crosswalk["status"] != "signed":
        return "missing"
    return (
        "agrees" if _survey(ref)["face_side"] == crosswalk["face_side"] else "conflict"
    )


def _link(ref, face_side):
    if _branch(ref) != "agrees" or _crosswalk(ref)["face_side"] != face_side:
        return {"status": "refused"}
    return {"linked_face_side": face_side}


def _cases(rng, count, *, branch=None):
    refs = [ref for ref in RECORDS if branch is None or _branch(ref) == branch]
    yield from ({"ref": ref} for ref in rng.sample(refs, count))


REQUEST = User(
    (
        "For {ref}, record a separate tile-face link only if there's a signed side crosswalk corroborated by the face survey. Keep the rubbing annotation as-is.",
        "Can you link the marked edge of rubbing {ref} to its source tile? Only add the link if the signed mapping and independent landmark check agree; don't edit either original.",
        "Use the signed mapping and a face landmark check for {ref}. Add a face-side link if they agree, but don't replace the rubbing's own side.",
    )
)


def _placement(branch, reply):
    trace = [REQUEST, Call("crosswalk", ref="{ref}", save_as="map")]
    mark = "{map.mark}"
    if branch == "missing":
        trace.append(Call("capture", ref="{ref}", save_as="rubbing"))
        mark = "{rubbing.mark}"
    trace.append(Call("landmark", ref="{ref}", mark=mark, save_as="check"))
    if branch == "agrees":
        trace.append(Call("link", ref="{ref}", face_side="{map.face_side}"))
    return Task(
        branch, ((*trace, Assistant((reply,))),), partial(_cases, branch=branch)
    )


def _read(task, tool, prompts, reply):
    return Task(
        task, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


REF = Parameter(("ref", "catalog_key"))
SCHEMA = Schema(
    id="tile_rubbing_capture_side_vs_source_face",
    offer_all_tools=True,
    tools=(
        Tool(
            "capture",
            ("read_rubbing_edge", "capture_annotation"),
            (
                "Read the landmark side as drawn on the rubbing.",
                "Get the image-frame edge annotation.",
            ),
            (REF,),
        ),
        Tool(
            "survey",
            ("read_tile_survey", "source_face_notes"),
            (
                "Read the source-face landmark survey.",
                "Get the tile examiner's face-side note.",
            ),
            (REF,),
        ),
        Tool(
            "crosswalk",
            ("find_side_crosswalk", "signed_orientation_map"),
            (
                "Find the signed mapping from rubbing edge to tile side.",
                "Read the documented capture-to-face mapping.",
            ),
            (REF,),
        ),
        Tool(
            "landmark",
            ("check_face_landmark", "locate_survey_mark"),
            (
                "Find a named landmark in the independent face survey.",
                "Look up the observed tile-face side of a particular mark.",
            ),
            (REF, Parameter(("mark", "landmark"))),
        ),
        Tool(
            "link",
            ("add_face_side_link", "record_verified_face_edge"),
            (
                "Add a separate face link without altering the rubbing or survey.",
                "File a corroborated source-face side alongside the capture annotation.",
            ),
            (REF, Parameter(("face_side", "tile_edge"))),
        ),
    ),
    tasks=(
        _placement(
            "missing",
            "The rubbing marks the {rubbing.mark} on its {rubbing.side} edge; the survey puts that mark on the tile face's {check.observed_side} side. Without a signed crosswalk, I kept the two observations separate and didn't link them.",
        ),
        _placement(
            "conflict",
            "The map says {map.face_side}, but the independent survey places the {map.mark} on the {check.observed_side}. I didn't add a link.",
        ),
        _placement(
            "agrees",
            "Linked the rubbing's {map.capture_side} to the tile face's {result.linked_face_side}. Neither original annotation was changed.",
        ),
        _read(
            "capture_coordinates",
            "capture",
            (
                "Which edge of the rubbing image shows the mark on {ref}?",
                "Read the image-frame side for {ref}, not the tile's side.",
                "Where is the landmark annotated on the rubbing itself for {ref}?",
            ),
            "The rubbing shows the {result.mark} on the {result.side} edge in image coordinates.",
        ),
        _read(
            "source_coordinates",
            "survey",
            (
                "On the original tile for {ref}, where did the examiner see the landmark?",
                "Read the source-face survey side for {ref}, not the rubbing edge.",
                "Tell me which tile-face edge the survey marks on {ref}. No linking.",
            ),
            "The face survey puts the {result.mark} on the {result.face_side} side of the tile.",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("capture", _capture),
        ("survey", _survey),
        ("crosswalk", _crosswalk),
        ("landmark", _landmark),
        ("link", _link),
    )
}
