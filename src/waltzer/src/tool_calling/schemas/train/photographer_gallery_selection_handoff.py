"""Stage selected gallery proofs only after checking the package and proof index."""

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


def _records():
    rng = Random(7834)
    galleries = rng.sample(range(10000, 99000), 112)
    selection_refs = rng.sample(range(10000, 99000), len(galleries))
    for tag, ref in zip(galleries, selection_refs, strict=True):
        proofs = tuple(f"P{proof}" for proof in rng.sample(range(10, 99), 5))
        count = rng.choice((0, 2, 2, 3, 4))
        selected = tuple(sorted(proofs[:count]))
        alternates = tuple(sorted(proofs[count : count + rng.randint(1, 2)]))
        indexed = tuple(sorted(rng.sample(proofs, rng.choice((4, 5, 5)))))
        yield (
            f"G{tag}",
            (f"S{ref}", selected, alternates, rng.choice((2, 3, 4)), indexed),
        )


_RECORDS = dict(_records())
_SELECTIONS = {row[0]: gallery for gallery, row in _RECORDS.items()}


def _selected(gallery):
    ref, selected, _, _, _ = _RECORDS[gallery]
    return {"ref": ref, "ids": ",".join(selected) or "none", "count": len(selected)}


def _alternates(gallery):
    return {"ids": ",".join(_RECORDS[gallery][2])}


def _package(gallery):
    return {"max_edits": _RECORDS[gallery][3]}


def _proof_index(gallery):
    return {"ids": ",".join(_RECORDS[gallery][4])}


def _stage_edit_list(selection_ref, proof_ids):
    gallery = _SELECTIONS[selection_ref]
    _, selected, _, limit, indexed = _RECORDS[gallery]
    if (
        not selected
        or len(selected) > limit
        or not set(selected).issubset(indexed)
        or proof_ids != ",".join(selected)
    ):
        return {"status": "not staged"}
    return {"status": "staged", "draft": f"edits-{selection_ref}"}


def _branch(row):
    _, selected, _, limit, indexed = row
    if not selected:
        return "none_selected"
    if len(selected) > limit:
        return "over_package"
    if not set(selected).issubset(indexed):
        return "proof_missing"
    return "ready"


def _cases(rng, count, *, branch=None):
    galleries = [
        gallery
        for gallery, row in _RECORDS.items()
        if branch is None or _branch(row) == branch
    ]
    for _ in range(count):
        gallery = rng.choice(galleries)
        _, selected, _, _, indexed = _RECORDS[gallery]
        yield {
            "gallery": gallery,
            "missing": ",".join(sorted(set(selected).difference(indexed))),
        }


GALLERY = Parameter(("gallery", "gallery_ref"))
SELECTED = Call("selected", gallery="{gallery}", save_as="selected")
PACKAGE = Call("package", gallery="{gallery}", save_as="package")
INDEX = Call("index", gallery="{gallery}", save_as="index")
HANDOFF = User(
    (
        "For {gallery}, stage an edit list for selected proofs only if they fit the package and are in the proof index. Don't send anything.",
        "Prep the local edit list for {gallery} if the selected IDs are available and within the limit. No alternates or delivery.",
        "Check the selected proofs for {gallery} against the edit cap and proof index. Stage only those selections if both checks pass.",
    )
)


def _handoff_trace(branch):
    if branch == "none_selected":
        return (
            HANDOFF,
            SELECTED,
            Assistant(
                (
                    "No proofs are selected. Which should go on the list? I haven't staged anything or substituted alternates.",
                )
            ),
        )
    if branch == "over_package":
        return (
            HANDOFF,
            SELECTED,
            PACKAGE,
            Assistant(
                (
                    "There are {selected.count} selections and the package allows {package.max_edits}. Which IDs should stay? I didn't stage a list.",
                )
            ),
        )
    evidence = (HANDOFF, SELECTED, PACKAGE, INDEX)
    if branch == "proof_missing":
        return (
            *evidence,
            Assistant(
                (
                    "Selected proof {missing} is missing from the proof index. I didn't stage a list or substitute an alternate.",
                )
            ),
        )
    return (
        *evidence,
        Call("stage", selection_ref="{selected.ref}", proof_ids="{selected.ids}"),
        Assistant(
            (
                "Staged {result.draft} for {selected.ids} only. No alternates were added and nothing was sent.",
            )
        ),
    )


SIMULATIONS = {
    "selected": (direct_case, _selected),
    "alternates": (direct_case, _alternates),
    "package": (direct_case, _package),
    "index": (direct_case, _proof_index),
    "stage": (direct_case, _stage_edit_list),
}

SCHEMA = Schema(
    id="photographer_gallery_selection_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "selected",
            ("read_selections", "client_picks"),
            (
                "Read selected proof IDs and selection ref.",
                "Get the client's confirmed picks, not alternates.",
            ),
            (GALLERY,),
        ),
        Tool(
            "alternates",
            ("read_alternates", "backup_picks"),
            (
                "Read alternate proof IDs only.",
                "List fallback picks, not confirmed selections.",
            ),
            (GALLERY,),
        ),
        Tool(
            "package",
            ("read_edit_limit", "gallery_package"),
            (
                "Read the package edit cap.",
                "Get how many edits the gallery package allows.",
            ),
            (GALLERY,),
        ),
        Tool(
            "index",
            ("list_indexed_proofs", "proof_index"),
            (
                "Read IDs in the available proof index.",
                "List proofs present in the editing workspace.",
            ),
            (GALLERY,),
        ),
        Tool(
            "stage",
            ("stage_edit_list", "draft_proof_edits"),
            (
                "Stage an edit list from a selection ref and comma-separated IDs.",
                "Save only a local edit list for the referenced picks.",
            ),
            (
                Parameter(("selection_ref", "pick_ref")),
                Parameter(("proof_ids", "selected_ids")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_handoff_trace(branch),), partial(_cases, branch=branch))
            for branch in ("none_selected", "over_package", "proof_missing", "ready")
        ),
        Task(
            "read_picks",
            (
                (
                    User(
                        (
                            "Which proofs did the client actually select in {gallery}? No alternates.",
                            "Read the confirmed picks for {gallery}; don't stage an edit list.",
                            "I need the selection IDs for {gallery}, not backup choices.",
                        )
                    ),
                    SELECTED,
                    Assistant(("Confirmed picks: {selected.ids}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_backups",
            (
                (
                    User(
                        (
                            "Which shots did they mark as alternates in {gallery}?",
                            "Read the backup picks for {gallery}, not their confirmed selections.",
                            "List the alternate proof IDs for {gallery}, no edits needed.",
                        )
                    ),
                    Call("alternates", gallery="{gallery}"),
                    Assistant(("Alternates only: {result.ids}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_package",
            (
                (
                    User(
                        (
                            "How many edits does the package for {gallery} include?",
                            "Check the edit limit for {gallery}, regardless of how many they picked.",
                            "What's the maximum number of edit slots on {gallery}'s package?",
                        )
                    ),
                    PACKAGE,
                    Assistant(("The package allows up to {package.max_edits} edits.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_working_proofs",
            (
                (
                    User(
                        (
                            "Which proof IDs are actually available in {gallery}'s editing workspace?",
                            "Read the current proof index for {gallery}, not the selection list.",
                            "List the indexed proofs for {gallery} without staging anything.",
                        )
                    ),
                    INDEX,
                    Assistant(("Indexed proof IDs: {index.ids}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
