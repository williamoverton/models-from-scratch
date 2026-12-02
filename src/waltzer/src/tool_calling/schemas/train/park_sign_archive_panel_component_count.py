"""Bound the count of catalogued panels with one-to-one front/reverse associations."""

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


def _fixtures():
    rng = Random(215589)
    ids = iter(rng.sample(range(1000, 10000), 4 * 280))
    for _ in range(280):
        file, front, back, grid = (f"C{next(ids)}" for _ in range(4))
        faces = tuple(f"F{i}" for i in range(1, rng.randint(2, 3) + 1))
        backs = tuple(f"R{i}" for i in range(1, rng.randint(2, 3) + 1))
        f, g = rng.sample(faces, 2)
        r, s = rng.sample(backs, 2)
        choices = {
            reverse: (*rng.sample(faces, rng.randrange(len(faces) + 1)), None)
            for reverse in backs
        }
        kind = rng.randrange(7)
        face_links, reverse_links = {}, {}
        if kind == 0:
            choices[r] = f, g, None
        elif kind == 1:
            choices[r] = f, g, None
            face_links[r] = reverse_links[r] = f
        elif kind == 2:
            choices[r] = f, g, None
            face_links[r], reverse_links[r] = f, g
        elif kind == 3:
            choices[r] = choices[s] = f, None
        elif kind == 4:
            choices[r] = choices[s] = (f,)
        elif kind == 5:
            choices[r] = f, g
            choices[s] = f, None
        else:
            choices[r] = (None,)
            reverse_links[r] = f
        yield (
            file,
            (
                {"front": front, "back": back, "grid": grid},
                faces,
                backs,
                face_links,
                reverse_links,
                choices,
            ),
        )


_FILES = dict(_fixtures())
_FRONTS = {row[0]["front"]: file for file, row in _FILES.items()}
_BACKS = {row[0]["back"]: file for file, row in _FILES.items()}
_GRIDS = {row[0]["grid"]: file for file, row in _FILES.items()}


def _links(links):
    return ", ".join(f"{reverse}={face}" for reverse, face in links.items()) or "none"


def _options(choices):
    return "; ".join(
        f"{reverse}: {'/'.join(face or 'separate' for face in faces)}"
        for reverse, faces in choices.items()
    )


def _index(file):
    return _FILES[file][0]


def _faces(front):
    _, faces, _, links, _, _ = _FILES[_FRONTS[front]]
    return {"views": ", ".join(faces), "assertions": _links(links)}


def _reverses(back):
    _, _, backs, _, links, _ = _FILES[_BACKS[back]]
    return {"views": ", ".join(backs), "assertions": _links(links)}


def _candidates(grid):
    return {"choices": _options(_FILES[_GRIDS[grid]][5])}


def _bound(front, back, grid):
    file = _GRIDS[grid]
    if _FRONTS[front] != file or _BACKS[back] != file:
        return {"basis": "References come from different files.", "count": "No bound."}
    _, faces, reverses, face_links, reverse_links, choices = _FILES[file]
    total = len(faces) + len(reverses)
    fallback = (
        f" Side counts alone allow {max(len(faces), len(reverses))}–{total} panels."
    )
    basis = (
        f"{len(faces)} faces, {len(reverses)} reverses; face claims {_links(face_links)}; "
        f"reverse claims {_links(reverse_links)}; grid {_options(choices)}."
    )
    if any(
        reverse in face_links and face_links[reverse] != face
        for reverse, face in reverse_links.items()
    ):
        return {"basis": basis, "count": "Face and reverse claims disagree." + fallback}
    fixed = face_links | reverse_links
    overlaps = []
    for assignment in product(*(choices[reverse] for reverse in reverses)):
        matched = [face for face in assignment if face is not None]
        if len(set(matched)) != len(matched):
            continue
        if any(
            reverse in fixed and fixed[reverse] != face
            for reverse, face in zip(reverses, assignment)
        ):
            continue
        overlaps.append(len(matched))
    if not overlaps:
        return {
            "basis": basis,
            "count": "Claims and grid have no consistent one-to-one assignment."
            + fallback,
        }
    lower, upper = total - max(overlaps), total - min(overlaps)
    count = (
        f"{lower} represented panels"
        if lower == upper
        else f"{lower}–{upper} represented panels"
    )
    return {"basis": basis, "count": f"{count} under the recorded one-to-one links."}


def _cases(rng, count):
    for file in rng.sample(tuple(_FILES), count):
        yield {"file": file, **_FILES[file][0]}


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


_FRONT = Parameter(("front", "face_cards"))
_BACK = Parameter(("back", "reverse_cards"))
_GRID = Parameter(("grid", "pair_grid"))
_INDEX = Call("index", file="{file}", save_as="refs")

SCHEMA = Schema(
    "park_sign_archive_panel_component_count",
    (
        Tool(
            "index",
            ("panel_archive_index", "find_panel_sheets"),
            (
                "Find face, reverse and candidate grid references.",
                "Read the panel archive's three source pointers.",
            ),
            (Parameter(("file", "dossier")),),
        ),
        Tool(
            "faces",
            ("read_panel_faces", "front_view_claims"),
            (
                "Read distinct face views and their asserted matches.",
                "Get face-side observations, not candidate pairs.",
            ),
            (_FRONT,),
        ),
        Tool(
            "reverses",
            ("read_panel_backs", "reverse_view_claims"),
            (
                "Read distinct reverse views and their asserted matches.",
                "Get the separate reverse-side linkage observations.",
            ),
            (_BACK,),
        ),
        Tool(
            "grid",
            ("read_panel_candidates", "possible_view_pairs"),
            (
                "Read candidate mates and separate-panel possibilities.",
                "Get admissible face choices for each reverse.",
            ),
            (_GRID,),
        ),
        Tool(
            "bound",
            ("bound_distinct_panels", "compare_panel_associations"),
            (
                "Check independent side claims and bound panels by one-to-one matches.",
                "Compute count bounds or report contradictions from face, reverse and grid records.",
            ),
            (_FRONT, _BACK, _GRID),
        ),
    ),
    (
        _task(
            "record_pointers",
            (
                "Which face, reverse and candidate grid records are filed under {file}? No need to count yet.",
                "Pull the three document references for panel file {file}, not their contents.",
                "Locate the view sheets and pairing grid for {file}; just list the references.",
            ),
            _INDEX,
            Assistant(
                (
                    "Face sheet {refs.front}; reverse sheet {refs.back}; candidate grid {refs.grid}.",
                )
            ),
        ),
        _task(
            "face_observations",
            (
                "List the distinct faces and claimed mates on sheet {front}; don't check the reverses yet.",
                "What did the face-side archivist report on {front}, including direct links?",
                "Read the face cards {front}, not the grid or a model of how many panels there were.",
            ),
            Call("faces", front="{front}"),
            Assistant(
                ("Faces: {result.views}. Face-side panel links: {result.assertions}.",)
            ),
        ),
        _task(
            "reverse_observations",
            (
                "What distinct reverse views and links are asserted on {back}?",
                "Read only the back observations for card set {back}.",
                "Quote the views and verified-by-that-source links on reverse sheet {back}.",
            ),
            Call("reverses", back="{back}"),
            Assistant(
                (
                    "Reverse views: {result.views}. Reverse-side panel links: {result.assertions}.",
                )
            ),
        ),
        _task(
            "competing_links",
            (
                "Show the candidate associations in {grid}, including any reverse-only possibilities. No edits.",
                "Before we settle the panel inventory, what options did the pairing grid {grid} leave open?",
                "Read the possible mates from {grid}. I haven't approved promoting any of these to confirmed links.",
            ),
            Call("grid", grid="{grid}"),
            Assistant(
                ("Grid options: {result.choices}. These are not confirmed matches.",)
            ),
        ),
        _task(
            "supported_count",
            (
                "Within archive file {file}, bound the physical panel count represented by the views. Flag contradictions.",
                "How many panels could the records in {file} represent? Compare both sides and respect competing pairings.",
                "For {file}, check the archives for a defensible panel range, not a site census or a catalog edit.",
            ),
            _INDEX,
            Call("bound", front="{refs.front}", back="{refs.back}", grid="{refs.grid}"),
            Assistant(("{result.count} Evidence: {result.basis}",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("index", _index),
        ("faces", _faces),
        ("reverses", _reverses),
        ("grid", _candidates),
        ("bound", _bound),
    )
}
