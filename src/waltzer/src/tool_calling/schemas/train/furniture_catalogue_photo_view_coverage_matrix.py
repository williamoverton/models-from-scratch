"""Track exact-item photo coverage without mistaking frame repeats for views."""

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


_VIEWS = {
    "front": "Straight on, with the front face centered.",
    "profile": "Side-on, not a three-quarter view.",
    "underside": "The bottom face, rather than a low front angle.",
}


def _fixtures():
    rng = Random(586)
    refs = iter(rng.sample(range(10000, 99999), 920))
    for _ in range(460):
        item, proof = (str(next(refs)) for _ in range(2))
        codes = iter(rng.sample(tuple("ABCDEFGHJKLMNPQRSTUVWX"), 12))
        photos, originals = {}, {}
        for view in _VIEWS:
            rows, original = [], []
            complete = rng.choice((True, True, True, False))
            for _ in range(rng.randint(1, 3)):
                code = next(codes)
                # The upload's album placement and a contact-sheet tag are
                # distinct evidence about which item the frame depicts.
                depicted = rng.choice(("item", "item", "neighbor"))
                other = "neighbor" if depicted == "item" else "item"
                album = rng.choice(
                    (depicted, depicted, depicted, "shared", "shared", other)
                )
                copies = rng.choice((1, 1, 2, 3))
                rows.append((code, album, copies))
                if depicted == "item" and (complete or rng.random() < 0.6):
                    original.append(code)
            photos[view] = tuple(rows)
            originals[view] = frozenset(original), complete
        yield item, (proof, photos), originals


_ITEMS, _ORIGINALS = {}, {}
for _item, _record, _originals in _fixtures():
    _ITEMS[_item] = _record
    _ORIGINALS[_record[0]] = _originals


def _coverage(item, views):
    proof, photos = _ITEMS[item]
    matrix, confirmed = [], []
    for view in views.split(", "):
        rows = photos[view]
        bound = [code for code, owner, _ in rows if owner == "item"]
        shared = sum(owner == "shared" for _, owner, _ in rows)
        repeats = sum(copies - 1 for _, owner, copies in rows if owner != "neighbor")
        matrix.append(
            f"{view}: {len(bound)} confirmed, {shared} shared, {repeats} repeats"
        )
        confirmed.append(f"{view}={''.join(sorted(bound)) or '-'}")
    return {
        "matrix": "; ".join(matrix),
        "confirmed": ";".join(confirmed),
        "proof": proof,
    }


def _links(item, view):
    _, photos = _ITEMS[item]
    labels = {
        "item": "this item",
        "neighbor": "other item",
        "shared": "shared, item unresolved",
    }
    return "; ".join(f"{code}: {labels[owner]}" for code, owner, _ in photos[view])


def _copies(item, view):
    _, photos = _ITEMS[item]
    rows = photos[view]
    counts = ", ".join(f"{code} x{copies}" for code, _, copies in rows)
    return f"{sum(copies for _, _, copies in rows)} appearances, {len(rows)} frames ({counts})"


def _guide(view):
    return _VIEWS[view]


def _verify(proof, confirmed):
    observations = _ORIGINALS[proof]
    findings = []
    for entry in confirmed.split(";"):
        view, _, codes = entry.partition("=")
        bound = frozenset(codes) if codes != "-" else frozenset()
        original, complete = observations[view]
        extra, missing = original - bound, bound - original

        def tags(values):
            return "/".join(sorted(values))

        if extra or (complete and missing):
            notes = []
            if extra:
                notes.append(f"adds {tags(extra)}")
            if complete and missing:
                notes.append(f"lacks {tags(missing)}")
            findings.append(f"{view} " + ", ".join(notes))
        else:
            findings.append(f"{view} {'agrees' if complete else 'not fully checked'}")
    return "; ".join(findings)


def _cases(rng, count):
    for item in rng.sample(tuple(_ITEMS), count):
        yield {
            "item": item,
            "view": rng.choice(tuple(_VIEWS)),
            "views": ", ".join(rng.sample(tuple(_VIEWS), rng.choice((2, 3)))),
        }


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


_ITEM = Parameter(("item", "catalogue_item"))
_VIEW = Parameter(("view", "camera_angle"))
_MATRIX = Call("coverage", item="{item}", views="{views}", save_as="coverage")
_SUMMARY = (
    "Catalogue: {coverage.matrix}. Shared links don't count as confirmed coverage."
)

SCHEMA = Schema(
    "furniture_catalogue_photo_view_coverage_matrix",
    (
        Tool(
            "coverage",
            ("map_photo_coverage", "item_view_matrix"),
            (
                "For requested views, count exact-item frames separately from shared links and repeats.",
                "Build a view matrix without counting duplicate or uncertain frames as coverage.",
            ),
            (_ITEM, Parameter(("views", "requested_angles"))),
        ),
        Tool(
            "links",
            ("inspect_photo_links", "read_frame_item_bindings"),
            (
                "Show exact and unresolved item bindings of the album's frames for one view.",
                "Read frame-to-item links without assuming a shared photo depicts this item.",
            ),
            (_ITEM, _VIEW),
        ),
        Tool(
            "copies",
            ("count_frame_copies", "read_upload_reuse"),
            (
                "Count repeated uploads of the same frame in the view folder.",
                "List appearances per distinct frame, including other items in this folder.",
            ),
            (_ITEM, _VIEW),
        ),
        Tool(
            "guide",
            ("define_photo_view", "catalogue_view_glossary"),
            (
                "Read the framing definition for a catalogue view.",
                "Explain a view label, not what any photo shows.",
            ),
            (_VIEW,),
        ),
        Tool(
            "verify",
            ("verify_view_bindings", "compare_contact_sheet"),
            (
                "Compare confirmed frame keys with independently tagged originals using the returned proof ref.",
                "Check exact-item view bindings against a separate contact sheet; report discrepancies.",
            ),
            (
                Parameter(("proof", "contact_sheet_ref")),
                Parameter(("confirmed", "confirmed_frame_keys")),
            ),
        ),
    ),
    (
        _task(
            "report_item_view_matrix",
            (
                "For item {item}, report coverage of {views}. Don't count repeated frames or unresolved shared links as coverage.",
                "Which of {views} are documented for {item}? Separate confirmed frames, uncertain shared shots and duplicates by view.",
                "Make a photo coverage matrix for {item} across {views}. Exact-item frames only for coverage; show shared links and repeats apart.",
            ),
            (_MATRIX,),
            _SUMMARY,
        ),
        _task(
            "verify_item_view_matrix",
            (
                "Map {views} for item {item}, then check the confirmed frame IDs against the independent contact sheet.",
                "For {item}, give the {views} coverage and flag any disagreement with the separately tagged originals.",
                "I need exact-item photo coverage for {item}: {views}. Compare confirmed bindings with the independent sheet afterward.",
            ),
            (
                _MATRIX,
                Call(
                    "verify", proof="{coverage.proof}", confirmed="{coverage.confirmed}"
                ),
            ),
            _SUMMARY + " Contact-sheet check: {result}.",
        ),
        _task(
            "inspect_before_binding",
            (
                "I haven't approved linking any shared {view} photos to {item}. Show me the current frame bindings.",
                "Review the {view} photo links for {item}; distinguish this item, other items and unresolved links. No edits.",
                "Before any relinking, tell me exactly which {view} frames are tied to {item} and which are not proven.",
            ),
            (Call("links", item="{item}", view="{view}"),),
            "Bindings only: {result}. Nothing relinked.",
        ),
        _task(
            "show_upload_reuse",
            (
                "How many {view} image uploads in {item}'s folder are copies of each frame? Not a coverage count.",
                "In the {view} folder for {item}, count each frame's appearances regardless of the piece pictured.",
                "Give me the upload reuse numbers for {item}'s {view} folder, with distinct frames apart from copies.",
            ),
            (Call("copies", item="{item}", view="{view}"),),
            "Upload reuse: {result}.",
        ),
        _task(
            "identify_view_definition",
            (
                "Before I sort photos for {item}, what does the catalogue mean by '{view}'? Just the framing rule.",
                "For my {item} notes, define the '{view}' camera angle; don't assess any of the actual images.",
                "Which framing counts as {view} for catalogue item {item}? I only need the glossary definition.",
            ),
            (Call("guide", view="{view}"),),
            "{view}: {result}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolver)
    for tool, resolver in (
        ("coverage", _coverage),
        ("links", _links),
        ("copies", _copies),
        ("guide", _guide),
        ("verify", _verify),
    )
}
