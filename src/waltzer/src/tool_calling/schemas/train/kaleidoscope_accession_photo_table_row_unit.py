"""Audit photo-register rows against rows for individual object appearances."""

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
    rng = Random(84087)
    packets = {}
    for key in rng.sample(range(1100, 9999), 144):
        images = [f"I{n}" for n in rng.sample(range(100, 999), 3)]
        objects = [f"O{n}" for n in rng.sample(range(100, 999), 4)]
        a, b, c, d = (f"R{n}" for n in rng.sample(range(100, 999), 4))
        x, y, z = (f"R{n}" for n in rng.sample(range(100, 999), 3))
        seen_image = rng.choice(images[:2])
        seen_object = rng.choice((objects[0], objects[2]))
        appearances = {
            a: (seen_image, seen_object, x),
            b: (images[0], objects[1], x),
            c: (images[1], objects[2], y),
        }
        photos = {
            x: (images[0], (objects[0], objects[1])),
            y: (images[1], (objects[2],)),
        }
        if rng.choice((True, False)):
            photos[z] = (images[2], (objects[3],))
            appearances[d] = (images[2], objects[3], z)
        packets[f"PK{key}"] = (appearances, photos, a)
    return packets


PACKETS = _records()


def _unit(packet, table):
    appearances, photos, _ = PACKETS[packet]
    if table == "appearance index":
        return {"unit": "one object appearance", "rows": len(appearances)}
    if table == "photo register":
        return {"unit": "one photo", "rows": len(photos)}
    return {"unit": "unknown table", "rows": 0}


def _appearance(packet, appearance_row):
    image, obj, target = PACKETS[packet][0][appearance_row]
    return {"image": image, "object": obj, "photo_row": target}


def _photo(packet, photo_row):
    image, objects = PACKETS[packet][1][photo_row]
    return {"image": image, "objects": ", ".join(objects)}


def _by_image(packet, image):
    appearances = PACKETS[packet][0]
    rows = sorted(
        row for row, (candidate, _, _) in appearances.items() if candidate == image
    )
    return {"appearance_rows": ", ".join(rows) or "none", "count": len(rows)}


def _matches(packet, appearance_row, photo_row):
    image, obj, target = PACKETS[packet][0][appearance_row]
    other_image, objects = PACKETS[packet][1][photo_row]
    return photo_row == target and image == other_image, obj in objects


def _record(packet, appearance_row, photo_row):
    if _matches(packet, appearance_row, photo_row) != (True, True):
        return {"status": "refused"}
    return {"status": "concordance recorded"}


def _cases(rng, count, *, match=None):
    pool = [
        packet
        for packet, (rows, _, selected) in PACKETS.items()
        if match is None or _matches(packet, selected, rows[selected][2]) == match
    ]
    for packet in rng.choices(pool, k=count):
        rows, _, selected = PACKETS[packet]
        image, _, photo_row = rows[selected]
        yield {
            "packet": packet,
            "appearance_row": selected,
            "photo_row": photo_row,
            "image": image,
            "table": rng.choice(("appearance index", "photo register")),
        }


AUDIT = User(
    (
        "In {packet}, record concordance for appearance row {appearance_row} and its cited register row only if the image IDs agree and the register lists that object.",
        "Check {packet} appearance row {appearance_row} against the photo row it cites. File a match only if both image and object links check out.",
        "For {packet}, mark appearance row {appearance_row} as reconciled with its cited photo only after confirming the same image and the object in that photo's subject list.",
    )
)


def _audit(name, match, answer):
    steps = (
        AUDIT,
        Call(
            "appearance",
            packet="{packet}",
            appearance_row="{appearance_row}",
            save_as="entry",
        ),
        Call(
            "photo", packet="{packet}", photo_row="{entry.photo_row}", save_as="source"
        ),
    )
    if match == (True, True):
        steps += (
            Call(
                "record",
                packet="{packet}",
                appearance_row="{appearance_row}",
                photo_row="{entry.photo_row}",
            ),
        )
    return Task(name, ((*steps, Assistant((answer,))),), partial(_cases, match=match))


def _read(name, prompts, call, answer):
    return Task(name, ((User(prompts), call, Assistant((answer,))),), _cases)


PACKET = Parameter(("packet", "batch"))
APPEARANCE_ROW = Parameter(("appearance_row", "index_row"))
PHOTO_ROW = Parameter(("photo_row", "register_row"))

SCHEMA = Schema(
    id="kaleidoscope_accession_photo_table_row_unit",
    tools=(
        Tool(
            "unit",
            ("table_grain", "row_unit"),
            (
                "Read a table's row unit and count.",
                "Say what one row represents and count rows.",
            ),
            (PACKET, Parameter(("table", "sheet"))),
        ),
        Tool(
            "appearance",
            ("read_appearance", "object_index_row"),
            (
                "Read an appearance row's image, object and photo-row pointer.",
                "Show the links in one object-appearance row.",
            ),
            (PACKET, APPEARANCE_ROW),
        ),
        Tool(
            "photo",
            ("read_photo_row", "photo_register_entry"),
            (
                "Read one register row's image and listed objects.",
                "Look up a photo row in the independent register.",
            ),
            (PACKET, PHOTO_ROW),
        ),
        Tool(
            "by_image",
            ("appearances_for_image", "find_image_mentions"),
            (
                "Count and list appearance rows using an image ID.",
                "Find all object-index rows for an image, not unique photos.",
            ),
            (PACKET, Parameter(("image", "image_id"))),
        ),
        Tool(
            "record",
            ("record_row_match", "file_concordance"),
            (
                "Mark agreeing appearance and photo rows reconciled.",
                "Log a row match after checking image and subject links.",
            ),
            (PACKET, APPEARANCE_ROW, PHOTO_ROW),
        ),
    ),
    tasks=(
        _read(
            "row_grain",
            (
                "For {packet}, what does a row in the {table} represent, and how many are there?",
                "Open {packet}'s {table} header. Give me the count and its unit.",
                "Before I cite a count for {packet}, tell me how rows in the {table} are counted.",
            ),
            Call("unit", packet="{packet}", table="{table}"),
            "{result.rows} rows; each represents {result.unit}.",
        ),
        _read(
            "inspect_appearance",
            (
                "What's listed on appearance row {appearance_row} in {packet}? Don't reconcile it yet.",
                "Show {packet}'s object-index row {appearance_row}, including its photo pointer. Read only.",
                "For {packet}, pull the source appearance entry {appearance_row}. No concordance entry.",
            ),
            Call("appearance", packet="{packet}", appearance_row="{appearance_row}"),
            "Image {result.image}, object {result.object}, cited photo row {result.photo_row}. Nothing recorded.",
        ),
        _read(
            "inspect_photo",
            (
                "Which image and subjects does photo register row {photo_row} in {packet} list?",
                "Read {packet}'s register entry {photo_row}, not the appearance index.",
                "Give the photo ID and object list from {packet}'s photo row {photo_row}.",
            ),
            Call("photo", packet="{packet}", photo_row="{photo_row}"),
            "Image {result.image}; objects: {result.objects}.",
        ),
        _read(
            "count_appearances",
            (
                "How many appearance rows cite image {image} in {packet}, and which ones?",
                "List and count {packet}'s object-index mentions of image {image}.",
                "For image {image} in {packet}, count and identify the appearance entries, not photos.",
            ),
            Call("by_image", packet="{packet}", image="{image}"),
            "{result.count} appearance rows: {result.appearance_rows}. This is not a photo count.",
        ),
        _audit(
            "agree",
            (True, True),
            "Recorded concordance: both rows cite {source.image} and the register lists {entry.object}.",
        ),
        _audit(
            "image_conflict",
            (False, True),
            "No match recorded. The appearance cites {entry.image}, but the register has {source.image}; the object is listed.",
        ),
        _audit(
            "object_conflict",
            (True, False),
            "No match recorded. Both cite {source.image}, but {entry.object} isn't listed in the register row.",
        ),
        _audit(
            "both_conflict",
            (False, False),
            "No match recorded. {entry.image} differs from {source.image}, and {entry.object} isn't listed in the register row.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("unit", _unit),
        ("appearance", _appearance),
        ("photo", _photo),
        ("by_image", _by_image),
        ("record", _record),
    )
}
