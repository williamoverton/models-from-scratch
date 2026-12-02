"""Distinguish a model photograph from a site view using caption and mount evidence."""

from datetime import date, timedelta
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


_STATES = ("model", "site", "disagree", "ambiguous", "locked")
_KINDS = ("model", "site")
_MARKS = ("dot", "ring", "dash", "star", "slash", "triangle", "square")
_PLACES = (
    "Hawthorn Court",
    "Coach Square",
    "Juniper Walk",
    "Ferry Steps",
    "Brick Yard",
    "Opera Green",
)
_TEXT = {
    "model": (
        "clay model for {place}",
        "study model of the {place} fountain",
        "plaster miniature for {place}",
    ),
    "site": (
        "fountain photographed in place at {place}",
        "full basin at {place} on site",
        "view of the installed fountain at {place}",
    ),
    "unclear": (
        "fountain for {place}",
        "view of {place} fountain",
        "fountain study: {place}",
    ),
}


def _keybooks():
    rng = Random(516245)
    keys = rng.sample(range(1 << 44), 12)
    return {f"{key:011x}": dict(zip(rng.sample(_MARKS, 2), _KINDS)) for key in keys}


_KEYS = _keybooks()


def _fixtures():
    rng = Random(273191)
    states = list(_STATES) * 256
    rng.shuffle(states)
    caption_days = rng.sample(range(22000), len(states))
    mount_days = rng.sample(range(24000), len(states))
    catalog_days = rng.sample(range(20000), len(states))
    for state, caption_day, mount_day, catalog_day in zip(
        states, caption_days, mount_days, catalog_days
    ):
        image, mount, receipt = (
            f"{value:011x}" for value in rng.sample(range(1 << 44), 3)
        )
        kind = state if state in _KINDS else rng.choice(_KINDS)
        other = "site" if kind == "model" else "model"
        caption_kind = (
            "unclear"
            if state == "ambiguous"
            else other
            if state == "disagree"
            else kind
        )
        place = rng.choice(_PLACES)
        book = rng.choice(tuple(_KEYS))
        mark = next(
            symbol for symbol, subject in _KEYS[book].items() if subject == kind
        )
        current = {
            "tag": rng.choice((*_KINDS, "unclassified")),
            "locked": state == "locked",
            "reviewed": (date(1961, 1, 1) + timedelta(days=catalog_day)).isoformat(),
        }
        yield (
            image,
            (
                state,
                {
                    "caption": rng.choice(_TEXT[caption_kind]).format(place=place),
                    "mount": mount,
                    "dated": (
                        date(1895, 1, 1) + timedelta(days=caption_day)
                    ).isoformat(),
                },
                {
                    "mark": mark,
                    "key": book,
                    "stamped": (
                        date(1901, 1, 1) + timedelta(days=mount_day)
                    ).isoformat(),
                },
                current,
                caption_kind,
                receipt,
            ),
        )


_IMAGES = dict(_fixtures())
_MOUNTS = {caption["mount"]: mark for _, caption, mark, *_ in _IMAGES.values()}


def _caption(image):
    return _IMAGES[image][1]


def _mount(mount):
    return _MOUNTS[mount]


def _decode(book, mark):
    legend = _KEYS[book]
    return {"subject": legend.get(mark, "unlisted")}


def _catalog(image):
    return _IMAGES[image][3]


def _file(image, subject):
    _, _, mount, current, caption_kind, receipt = _IMAGES[image]
    if (
        current["locked"]
        or subject != _KEYS[mount["key"]][mount["mark"]]
        or subject != caption_kind
    ):
        return {"status": "not saved"}
    return {"receipt": receipt}


def _cases(rng, count, *, state=None):
    pool = [key for key, row in _IMAGES.items() if state is None or row[0] == state]
    for key in rng.sample(pool, count):
        yield {"image": key, "mount": _IMAGES[key][1]["mount"]}


_REVIEW = User(
    (
        "Classify image {image} as a model or site photo from its caption and decoded mount mark. File a tag only if both agree and the catalog isn't locked.",
        "Is {image} of a model, or of the installed fountain? Check the caption against the mount's own key; save the tag only with agreement and an unlocked entry.",
        "Review {image}'s subject using the caption and reverse mark. If both identify the same subject, file that tag unless the entry is locked. Otherwise leave it alone.",
    )
)
_CAPTION = Call("caption", image="{image}", save_as="caption")
_CATALOG = Call("catalog", image="{image}", save_as="entry")


def _review(state):
    steps = (
        _CAPTION,
        Call("mount", mount="{caption.mount}", save_as="reverse"),
        Call("decode", book="{reverse.key}", mark="{reverse.mark}", save_as="decoded"),
    )
    if state in (*_KINDS, "locked"):
        steps += (_CATALOG,)
    if state in _KINDS:
        steps += (
            Call("file", image="{image}", subject="{decoded.subject}", save_as="filed"),
        )
        reply = "The caption (“{caption.caption}”) and the {reverse.mark} mark agree: {decoded.subject} photo. Filed: {filed.receipt}."
    elif state == "locked":
        reply = "Both sources identify a {decoded.subject} photo, but the catalog entry is locked. Its {entry.tag} tag was not changed."
    elif state == "disagree":
        reply = "The caption says “{caption.caption}”, but the mount key identifies a {decoded.subject} photo. No tag filed."
    else:
        reply = "The key identifies a {decoded.subject} photo, but “{caption.caption}” doesn't establish what was photographed. No tag filed."
    return Task(
        state, ((_REVIEW, *steps, Assistant((reply,))),), partial(_cases, state=state)
    )


def _read(task_id, prompts, call, reply):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), _cases)


_IMAGE = Parameter(("image", "photo_ref"))
_MOUNT = Parameter(("mount", "reverse_ref"))
SCHEMA = Schema(
    "fountain_archive_model_vs_site_image",
    (
        Tool(
            "caption",
            ("read_archive_caption", "open_photo_caption"),
            (
                "Read the caption wording, date and reverse mount key.",
                "Find an image's sourced caption and mount cross-reference.",
            ),
            (_IMAGE,),
        ),
        Tool(
            "mount",
            ("read_mount_mark", "open_reverse_transcript"),
            (
                "Read the actual mount symbol, stamp date and keybook reference.",
                "Find the mark transcribed from the back of the print.",
            ),
            (_MOUNT,),
        ),
        Tool(
            "decode",
            ("decode_mount_symbol", "read_mark_key"),
            (
                "Look up the mark's photographic meaning in its specific keybook.",
                "Resolve an archive symbol under the mount's own key.",
            ),
            (Parameter(("book", "key_ref")), Parameter(("mark", "symbol"))),
        ),
        Tool(
            "catalog",
            ("read_photo_classification", "open_image_entry"),
            (
                "Read the current catalog tag, review date and lock.",
                "Check the catalog's recorded classification and edit lock.",
            ),
            (_IMAGE,),
        ),
        Tool(
            "file",
            ("file_photo_subject", "save_image_classification"),
            (
                "Save the corroborated subject tag on an unlocked image entry.",
                "Record model or site classification and return a receipt.",
            ),
            (_IMAGE, Parameter(("subject", "classification"))),
        ),
    ),
    (
        *(_review(state) for state in _STATES),
        _read(
            "caption_text",
            (
                "Read the caption and its date for {image}.",
                "What does the original caption on {image} say?",
                "Give me the sourced caption on {image}, without reclassifying it.",
            ),
            _CAPTION,
            "The caption dated {caption.dated} says “{caption.caption}”.",
        ),
        _read(
            "mount_mark",
            (
                "What was actually marked on the back of mount {mount}?",
                "Read the stamp and symbol on {mount}, not their decoded meaning.",
                "Give me the reverse transcript and keybook reference for mount {mount}.",
            ),
            Call("mount", mount="{mount}"),
            "The reverse has a {result.mark}, stamped {result.stamped}. Keybook: {result.key}.",
        ),
        _read(
            "catalog_record",
            (
                "What subject is currently filed for {image}? Include the lock status.",
                "Read the existing catalog entry for {image}, not the caption.",
                "For {image}, give me the filed tag, review date and whether it's locked.",
            ),
            _CATALOG,
            "Tag: {entry.tag}. Reviewed {entry.reviewed}. Locked: {entry.locked}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("caption", _caption),
        ("mount", _mount),
        ("decode", _decode),
        ("catalog", _catalog),
        ("file", _file),
    )
}
