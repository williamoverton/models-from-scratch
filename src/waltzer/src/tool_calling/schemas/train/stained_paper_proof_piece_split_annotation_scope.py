"""Transfer a split-piece annotation only to explicitly corroborated children."""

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


def _scope(targets):
    return ", ".join(sorted(targets)) if targets else "unspecified"


def _records():
    rng = Random(31891)
    states = [
        state
        for state in ("one", "both", "vague", "conflict", "wrong_parent", "absent")
        for _ in range(180)
    ]
    rng.shuffle(states)
    ids = iter(rng.sample(range(1000, 9999), 8 * len(states)))
    for state in states:
        proof, parent, first, second, note, edition, sibling, neighbor = (
            str(next(ids)) for _ in range(8)
        )
        annotation = rng.choice(
            ("scored edge", "tissue backing", "matte face", "fold mark", "trim guide")
        )
        children = frozenset((first, second))
        chosen = rng.choice((first, second))
        other = second if chosen == first else first
        author = (
            children
            if state == "both"
            else frozenset()
            if state == "vague"
            else frozenset((chosen,))
        )
        observed = (
            children
            if state == "both"
            else frozenset((other,))
            if state == "conflict"
            else frozenset()
            if state == "absent"
            else frozenset((chosen,))
        )
        saved = rng.choice(("parent only", "not assigned", _scope((other,))))
        yield (
            proof,
            (
                state,
                parent,
                children,
                note,
                edition,
                sibling,
                annotation,
                neighbor if state == "wrong_parent" else parent,
                author,
                observed,
                saved,
                other,
            ),
        )


_PROOFS = dict(_records())
_NOTES = {row[3]: row for row in _PROOFS.values()}
_EDITIONS = {
    ref: (row[1], row[6], targets)
    for row in _PROOFS.values()
    for ref, targets in ((row[4], row[9]), (row[5], frozenset((row[11],))))
}


def _split(proof, parent):
    _, recorded, children, note, *_ = _PROOFS[proof]
    if parent != recorded:
        return {"status": "no split for that parent"}
    return {"children": _scope(children), "note": note}


def _author(note, annotation):
    row = _NOTES[note]
    if annotation != row[6]:
        return {"status": "annotation not found"}
    return {"parent_named": row[7], "targets": _scope(row[8])}


def _edition(edition, annotation):
    parent, exact, targets = _EDITIONS[edition]
    if annotation != exact:
        return {"status": "annotation not found"}
    return {"parent": parent, "placement": _scope(targets)}


def _metadata(proof, annotation):
    row = _PROOFS[proof]
    return (
        {"saved": row[10]}
        if annotation == row[6]
        else {"status": "annotation not found"}
    )


def _save(proof, edition, note, annotation, targets):
    row = _PROOFS[proof]
    if (note, annotation) != (row[3], row[6]) or edition not in row[4:6]:
        return {"status": "rejected"}
    parent, _, observed = _EDITIONS[edition]
    author = row[8]
    if (
        row[1] != parent
        or row[7] != parent
        or not author
        or not author <= row[2]
        or observed != author
    ):
        return {"status": "rejected"}
    return {"status": "scope saved" if targets == _scope(author) else "rejected"}


def _cases(rng, count, *, state=None):
    keys = [proof for proof, row in _PROOFS.items() if state is None or row[0] == state]
    for proof in rng.sample(keys, count):
        _, parent, _, note, edition, sibling, annotation, *_ = _PROOFS[proof]
        if state is None:
            edition = rng.choice((edition, sibling))
        yield {
            "proof": proof,
            "parent": parent,
            "note": note,
            "edition": edition,
            "annotation": annotation,
        }


PROOF = Parameter(("proof", "sheet"))
PARENT = Parameter(("parent", "source_piece"))
NOTE = Parameter(("note", "author_ref"))
EDITION = Parameter(("edition", "issue_ref"))
ANNOTATION = Parameter(("annotation", "exact_mark"))
SPLIT = Call("split", proof="{proof}", parent="{parent}", save_as="mapping")
AUTHOR = Call(
    "author", note="{mapping.note}", annotation="{annotation}", save_as="reference"
)
EDITION_CHECK = Call(
    "edition", edition="{edition}", annotation="{annotation}", save_as="observed"
)
SAVE = Call(
    "save",
    proof="{proof}",
    edition="{edition}",
    note="{mapping.note}",
    annotation="{annotation}",
    targets="{reference.targets}",
)
TRANSFER = User(
    (
        'For proof {proof}, transfer "{annotation}" from parent {parent} only to children named by the author and confirmed in edition {edition}. Leave it alone if scope is unresolved.',
        'Save the child scope of "{annotation}" on {proof} only if the exact author reference for split {parent} and edition {edition} agree.',
        'On {proof}, apply "{annotation}" from split parent {parent} to the supported children. Check the exact author note against edition {edition}; no edit without agreement.',
    )
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("split", _split),
        ("author", _author),
        ("edition", _edition),
        ("metadata", _metadata),
        ("save", _save),
    )
}
SCHEMA = Schema(
    "stained_paper_proof_piece_split_annotation_scope",
    (
        Tool(
            "split",
            ("get_piece_split", "read_child_map"),
            (
                "Read a parent's exact children and indexed author-note reference.",
                "Look up the split map by proof and source piece.",
            ),
            (PROOF, PARENT),
        ),
        Tool(
            "author",
            ("read_author_scope", "get_markup_instruction"),
            (
                "Read the author note's exact parent and named child scope.",
                "Retrieve what the author explicitly said about this annotation.",
            ),
            (NOTE, ANNOTATION),
        ),
        Tool(
            "edition",
            ("inspect_edition_mark", "read_print_placement"),
            (
                "Observe annotation placement on an exact edition independently of author notes.",
                "Read which children visibly carry the mark in the issued proof.",
            ),
            (EDITION, ANNOTATION),
        ),
        Tool(
            "metadata",
            ("read_saved_annotation", "current_mark_scope"),
            (
                "Read the scope currently stored on a proof.",
                "Show existing annotation metadata without checking placement.",
            ),
            (PROOF, ANNOTATION),
        ),
        Tool(
            "save",
            ("save_split_scope", "set_child_annotation_targets"),
            (
                "Save child targets jointly supported by an author note and edition.",
                "Assign the annotation to corroborated children only.",
            ),
            (PROOF, EDITION, NOTE, ANNOTATION, Parameter(("targets", "child_scope"))),
        ),
    ),
    tuple(
        Task(
            f"transfer_{state}",
            ((TRANSFER, SPLIT, AUTHOR, EDITION_CHECK, *calls, Assistant((answer,))),),
            partial(_cases, state=state),
        )
        for state, calls, answer in (
            (
                "one",
                (SAVE,),
                "Saved the annotation for child {reference.targets} only. The author note and edition agree.",
            ),
            (
                "both",
                (SAVE,),
                "Saved it for both children ({reference.targets}); the exact author note and edition agree.",
            ),
            (
                "vague",
                (),
                "Edition {edition} shows the mark at {observed.placement}, but the author note names no child. I left the scope unresolved and unchanged.",
            ),
            (
                "conflict",
                (),
                "The author names {reference.targets}, but edition {edition} places it at {observed.placement}. I didn't transfer it.",
            ),
            (
                "wrong_parent",
                (),
                "The note names parent {reference.parent_named}, not {parent}. Matching placement isn't enough; I made no change.",
            ),
            (
                "absent",
                (),
                "The author names {reference.targets}, but edition {edition} identifies no placement. I kept the existing scope.",
            ),
        )
    )
    + (
        Task(
            "author_only",
            (
                (
                    User(
                        (
                            'What parent and children does author note {note} explicitly name for "{annotation}"?',
                            'Read "{annotation}" in note {note}; I need the author\'s scope, not the printed placement.',
                            'Look up the author reference {note} for "{annotation}". No edits or edition check.',
                        )
                    ),
                    Call("author", note="{note}", annotation="{annotation}"),
                    Assistant(
                        (
                            "Parent named: {result.parent_named}. Child scope: {result.targets}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_only",
            (
                (
                    User(
                        (
                            'Where does edition {edition} actually show "{annotation}"?',
                            'Inspect the printed placement of "{annotation}" on edition {edition}, without consulting the author note.',
                            'On issue {edition}, which children visibly carry "{annotation}"? Read the edition only.',
                        )
                    ),
                    EDITION_CHECK,
                    Assistant(
                        (
                            "Observed placement for parent {observed.parent}: {observed.placement}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "saved_scope",
            (
                (
                    User(
                        (
                            'What scope is saved for "{annotation}" on proof {proof}?',
                            'Read back the existing "{annotation}" targets for {proof}; no revalidation.',
                            'Show {proof}\'s current metadata for "{annotation}" without checking another record.',
                        )
                    ),
                    Call("metadata", proof="{proof}", annotation="{annotation}"),
                    Assistant(("Saved scope: {result.saved}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
