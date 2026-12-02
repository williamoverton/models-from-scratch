"""Bind a toy-puzzle caption clue only to corroborated markers in its edition."""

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


def _archive():
    rng = Random(5194)
    editions, sheets, proofs, markers = {}, {}, {}, {}
    clues = (
        "small striped flag",
        "round window",
        "dotted umbrella",
        "bent twig",
        "two-tone kite",
    )
    edition_ids = iter(rng.sample(range(100, 999), 192))
    sheet_ids = iter(rng.sample(range(100, 999), 192))
    for issue in rng.sample(range(10, 199), 96):
        clue = rng.choice(clues)
        for _ in range(2):
            edition, sheet = f"E{next(edition_ids)}", f"S{next(sheet_ids)}"
            ids = rng.sample(tuple("ABCDEFGHJKLMNP"), 4)
            called = rng.sample(ids, rng.choice((1, 2, 3)))
            observed = rng.sample(ids, rng.choice((0, 1, 2, 3)))
            editions[edition] = (issue, clue, sheet, called)
            sheets[sheet] = {
                marker: clue
                if marker in observed
                else rng.choice(tuple(x for x in clues if x != clue))
                for marker in ids
            }
            proofs[edition] = rng.choice(
                ("press proof", "digital proof", "reprint proof")
            )
            markers[edition] = rng.choice(ids)
    return editions, sheets, proofs, markers


EDITIONS, SHEETS, PROOFS, MARKERS = _archive()
_format_rng = Random(9487)
SEPARATORS = {
    ref: _format_rng.choice((",", ", ", ",  ")) for ref in (*EDITIONS, *SHEETS)
}


def _marks(values, source):
    return SEPARATORS[source].join(sorted(values)) or "none"


def _callouts(edition, clue):
    _, registered, sheet, called = EDITIONS[edition]
    return {
        "image_sheet": sheet,
        "markers": _marks(called if clue == registered else (), edition),
    }


def _image(sheet, clue):
    matched = (marker for marker, caption in SHEETS[sheet].items() if caption == clue)
    return {"markers": _marks(matched, sheet)}


def _marker_set(value):
    return {marker.strip() for marker in value.split(",")} - {"", "none"}


def _binding(callouts, elements):
    matches = sorted(_marker_set(callouts) & _marker_set(elements))
    if len(matches) == 1:
        finding = f"Both sources support marker {matches[0]} as the only referent."
    elif matches:
        finding = f"The sources support competing markers {', '.join(matches)}; no unique binding."
    else:
        finding = "No marker is supported by both sources; the clue stays unbound."
    return {"finding": finding}


def _edition(edition):
    return {"issue": EDITIONS[edition][0], "proof": PROOFS[edition]}


def _element(sheet, marker):
    return {"description": SHEETS[sheet][marker]}


def _cases(rng, count):
    for edition in rng.sample(tuple(EDITIONS), count):
        issue, clue, sheet, _ = EDITIONS[edition]
        yield {
            "edition": edition,
            "issue": issue,
            "clue": clue,
            "sheet": sheet,
            "marker": MARKERS[edition],
        }


EDITION = Parameter(("edition", "edition_id"))
CLUE = Parameter(("clue", "clue_phrase"))
SHEET = Parameter(("sheet", "image_sheet"))
CALLOUTS = Call("callouts", edition="{edition}", clue="{clue}", save_as="notes")

SCHEMA = Schema(
    id="puzzle_magazine_caption_clue_reference_binding",
    offer_all_tools=True,
    tools=(
        Tool(
            "callouts",
            ("read_edition_callouts", "lookup_clue_notes"),
            (
                "Get the candidate callout markers and linked image sheet for an exact edition and phrase.",
                "Read editorial marker candidates for the clue in one edition.",
            ),
            (EDITION, CLUE),
        ),
        Tool(
            "image",
            ("find_described_elements", "search_image_markers"),
            (
                "Find markers with the requested description on a specific image sheet.",
                "Look for image elements whose recorded descriptions match the phrase.",
            ),
            (SHEET, CLUE),
        ),
        Tool(
            "binding",
            ("compare_clue_candidates", "check_marker_agreement"),
            (
                "Intersect comma-separated callout and image marker lists; 'none' means empty.",
                "Find what both candidate lists support, without editing any binding.",
            ),
            (
                Parameter(("callouts", "editor_markers")),
                Parameter(("elements", "image_markers")),
            ),
        ),
        Tool(
            "edition",
            ("read_edition_record", "lookup_issue_proof"),
            (
                "Find the issue number and proof type of an exact edition.",
                "Read edition provenance before opening a correction.",
            ),
            (EDITION,),
        ),
        Tool(
            "element",
            ("read_image_marker", "lookup_marker_description"),
            (
                "Read one marker's description from the image sheet.",
                "Inspect the description of a single image marker.",
            ),
            (SHEET, Parameter(("marker", "marker_id"))),
        ),
    ),
    tasks=(
        Task(
            "resolve-reference",
            (
                (
                    User(
                        (
                            "In issue {issue}, edition {edition}, what does ‘{clue}’ refer to? Use both callouts and image metadata; don't guess or change it.",
                            "Resolve the caption phrase ‘{clue}’ in edition {edition}. Only name a unique referent if both sources agree.",
                            "Check which, if any, marker ‘{clue}’ points to on {edition}. Report ambiguity instead of editing the caption.",
                        )
                    ),
                    CALLOUTS,
                    Call(
                        "image",
                        sheet="{notes.image_sheet}",
                        clue="{clue}",
                        save_as="art",
                    ),
                    Call(
                        "binding", callouts="{notes.markers}", elements="{art.markers}"
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "callout-candidates",
            (
                (
                    User(
                        (
                            "For edition {edition}, what does the callout ledger list for ‘{clue}’? I only want the note, not identification.",
                            "Read the recorded callouts for ‘{clue}’ in {edition}; do not check the image yet.",
                            "What candidate markers are in {edition}'s editor notes for ‘{clue}’?",
                        )
                    ),
                    CALLOUTS,
                    Assistant(("Editor callout candidates: {notes.markers}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "image-candidates",
            (
                (
                    User(
                        (
                            "Which elements on image sheet {sheet} are described as ‘{clue}’? Ignore the callout notes.",
                            "Look for ‘{clue}’ in the image metadata for {sheet}, not the editorial index.",
                            "List the matching image markers for ‘{clue}’ on sheet {sheet}.",
                        )
                    ),
                    Call("image", sheet="{sheet}", clue="{clue}"),
                    Assistant(("Image metadata matches: {result.markers}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify-edition-before-correction",
            (
                (
                    User(
                        (
                            "I may correct a caption in {edition}. First confirm its issue and proof type; do not start an edit.",
                            "Before I pick a correction target, tell me which issue and proof type {edition} is.",
                            "What issue and proof kind does the archive list for {edition}? Leave it as it is.",
                        )
                    ),
                    Call("edition", edition="{edition}"),
                    Assistant(
                        (
                            "Edition {edition} is issue {result.issue}, {result.proof}. No correction opened.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-one-marker",
            (
                (
                    User(
                        (
                            "What is marker {marker}'s description on sheet {sheet}? Don't infer what the caption means.",
                            "Read the image annotation for {marker} on {sheet}, not its editorial callout.",
                            "I just want the description of element {marker} in the image record for {sheet}.",
                        )
                    ),
                    Call("element", sheet="{sheet}", marker="{marker}"),
                    Assistant(("Marker {marker}: {result.description}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "callouts": (direct_case, _callouts),
    "image": (direct_case, _image),
    "binding": (direct_case, _binding),
    "edition": (direct_case, _edition),
    "element": (direct_case, _element),
}
