"""Resolve offline destination corrections without treating room aliases as IDs."""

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

PREFIXES = (
    "Apricot",
    "Ash",
    "Blue",
    "Cedar",
    "Clay",
    "Fern",
    "Gray",
    "Ivy",
    "Mint",
    "Oak",
    "Pine",
    "Reed",
    "Sand",
    "Sky",
    "Teal",
    "White",
)
SUFFIXES = (
    "Alcove",
    "Annex",
    "Bay",
    "Cabin",
    "Corner",
    "Den",
    "Gallery",
    "Hall",
    "Landing",
    "Loft",
    "Nook",
    "Office",
    "Pantry",
    "Parlor",
    "Room",
    "Studio",
)


def _fixtures():
    rng = Random(7351)
    modes = [mode for mode in ("agree", "tie", "alias", "conflict") for _ in range(512)]
    rng.shuffle(modes)
    box_ids = rng.sample(range(10000, 99999), len(modes))
    amendment_ids = rng.sample(range(10000, 99999), len(modes))
    rooms = iter(rng.sample(range(10000, 99999), 4 * len(modes)))
    histories, amendments, aliases = {}, {}, {}
    room_wording = tuple(f"{a} {b}" for a in PREFIXES for b in SUFFIXES)
    for mode, number, amendment_number in zip(
        modes, box_ids, amendment_ids, strict=True
    ):
        box, amendment = f"B{number}", f"C{amendment_number}"
        # Aliases are archive-scoped; the displayed room wording can recur across boxes.
        original, older, newest = rng.sample(room_wording, 3)
        first, second, third = sorted(rng.sample(range(1, 20), 3))
        older_revision = third if mode == "tie" else second
        rows = [(first, original), (older_revision, older), (third, newest)]
        display = [f"{revision}: {alias}" for revision, alias in rows]
        order = "; ".join(display)
        rng.shuffle(display)
        primary, other = (f"R{next(rooms)}" for _ in range(2))
        candidates = [primary, other] if mode == "alias" else [primary]
        rng.shuffle(candidates)
        aliases[box, newest] = candidates
        aliases[box, original] = [f"R{next(rooms)}"]
        aliases[box, older] = [f"R{next(rooms)}"]
        # The independently filed room posting can differ from the alias registry.
        posting = other if mode == "conflict" else primary
        histories[box] = (
            mode,
            display,
            order,
            (original, older, newest),
            amendment,
            posting,
            third,
            rng.choice(("inventory binder", "scan archive", "intake folder")),
        )
        amendments[amendment] = rng.choice(
            (
                "legibility correction",
                "duplicate name clarified",
                "label transcription fixed",
                "room index updated",
            )
        )
    return histories, amendments, aliases


HISTORIES, AMENDMENTS, ALIASES = _fixtures()


def _history(box):
    return {"rows": HISTORIES[box][1]}


def _room_alias(box, alias):
    matches = ALIASES.get((box, alias), ())
    return {"room": matches[0]} if len(matches) == 1 else {"candidates": list(matches)}


def _posting(box):
    return {"room": HISTORIES[box][5]}


def _reason(amendment):
    return {"reason": AMENDMENTS[amendment]}


def _archive(box):
    return {"location": HISTORIES[box][-1]}


def _cases(rng, count, mode=None):
    pool = [box for box, row in HISTORIES.items() if mode is None or row[0] == mode]
    for box in rng.sample(pool, count):
        kind, _, order, wording, amendment, _, revision, _ = HISTORIES[box]
        alias = wording[-1]
        lookup_wording = rng.choice(wording)
        yield {
            "box": box,
            "alias": alias,
            "amendment": amendment,
            "order": order,
            "revision": revision,
            "history_note": " The highest revision is tied." if kind == "tie" else "",
            "lookup_wording": lookup_wording,
            "lookup_rooms": " or ".join(ALIASES[box, lookup_wording]),
            "alias_report": " or ".join(ALIASES[box, alias]),
        }


BOX = Parameter(("box", "box_ref"))
HISTORY = Call("history", box="{box}", save_as="revisions")
ALIAS = Call("alias", box="{box}", alias="{alias}", save_as="registry")
POSTING = Call("posting", box="{box}", save_as="posted")
DESTINATION = User(
    (
        "For {box}, use revision order, not listing order. Resolve the latest room alias only if the revision is unique, then check the posting if the alias names one room.",
        "What's the supported recorded room for {box}? If one correction is latest, resolve its alias; if that yields one room, compare the separate room posting.",
        "Read {box}'s correction history. Use the highest revision only if untied, then check the posting only after the alias resolves uniquely.",
    )
)

SCHEMA = Schema(
    "moving_box_destination_change_history",
    (
        Tool(
            "history",
            ("destination_revisions", "read_room_corrections"),
            (
                "Read destination revision numbers and aliases in filing order.",
                "Read original and corrected room wording by box.",
            ),
            (BOX,),
        ),
        Tool(
            "alias",
            ("destination_alias_index", "resolve_room_wording"),
            (
                "Read candidate room IDs for an alias in a box's archive.",
                "Look up room keys for the exact scoped room wording.",
            ),
            (BOX, Parameter(("alias", "room_wording"))),
        ),
        Tool(
            "posting",
            ("room_posting_record", "read_registered_room"),
            (
                "Read the independently filed room ID for a box.",
                "Get the box's separate room posting, not the correction entries.",
            ),
            (BOX,),
        ),
        Tool(
            "reason",
            ("room_amendment_reason", "read_correction_reason"),
            (
                "Read the filed reason by amendment ID.",
                "Get the reason recorded on one room amendment.",
            ),
            (Parameter(("amendment", "correction_key")),),
        ),
        Tool(
            "archive",
            ("destination_archive_location", "box_filing_location"),
            (
                "Read where a box's destination record was filed.",
                "Identify the destination archive folder, not a room.",
            ),
            (BOX,),
        ),
    ),
    (
        Task(
            "read_history",
            (
                (
                    User(
                        (
                            "Put the room corrections for {box} in revision order.",
                            "Show the destination history of {box}, sorted by revision number.",
                            "Read the original and corrected room wording for {box} in revision order.",
                        )
                    ),
                    HISTORY,
                    Assistant(("{order}.{history_note}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_alias",
            (
                (
                    User(
                        (
                            "Which room IDs match '{lookup_wording}' in the archive for {box}?",
                            "Read the indexed room keys for '{lookup_wording}' on {box}.",
                            "For {box}, check the alias index for '{lookup_wording}' only.",
                        )
                    ),
                    Call("alias", box="{box}", alias="{lookup_wording}"),
                    Assistant(("The room index lists {lookup_rooms}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_posting",
            (
                (
                    User(
                        (
                            "What room ID is posted for {box}?",
                            "Read the independent room posting for {box}, without resolving corrections.",
                            "Look up the filed room ID for box {box}.",
                        )
                    ),
                    POSTING,
                    Assistant(("The separate posting lists room {posted.room}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_reason",
            (
                (
                    User(
                        (
                            "Why was amendment {amendment} filed?",
                            "Read the reason on {amendment}.",
                            "Show the correction reason for {amendment}, not the room.",
                        )
                    ),
                    Call("reason", amendment="{amendment}"),
                    Assistant(("The filed reason is '{result.reason}'.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_archive",
            (
                (
                    User(
                        (
                            "Where is the destination paperwork for {box} filed?",
                            "Which archive holds the destination record for {box}?",
                            "Give me {box}'s filing location, not its room.",
                        )
                    ),
                    Call("archive", box="{box}"),
                    Assistant(("The destination record is in the {result.location}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "resolve_agreement",
            (
                (
                    DESTINATION,
                    HISTORY,
                    ALIAS,
                    POSTING,
                    Assistant(
                        (
                            "Revision {revision} records '{alias}', indexed as {registry.room}. The independent posting agrees.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="agree"),
        ),
        Task(
            "resolve_tied_revision",
            (
                (
                    DESTINATION,
                    HISTORY,
                    Assistant(
                        (
                            "The highest revision, {revision}, has two different room labels. I didn't choose an alias or confirm a room.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="tie"),
        ),
        Task(
            "resolve_ambiguous_alias",
            (
                (
                    DESTINATION,
                    HISTORY,
                    ALIAS,
                    Assistant(
                        (
                            "The latest revision records '{alias}', which can mean {alias_report}. I didn't pick one or check a posting.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="alias"),
        ),
        Task(
            "resolve_posting_conflict",
            (
                (
                    DESTINATION,
                    HISTORY,
                    ALIAS,
                    POSTING,
                    Assistant(
                        (
                            "The latest correction '{alias}' resolves to {registry.room}, but the independent posting says {posted.room}. The room is not corroborated.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="conflict"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "history": (direct_case, _history),
    "alias": (direct_case, _room_alias),
    "posting": (direct_case, _posting),
    "reason": (direct_case, _reason),
    "archive": (direct_case, _archive),
}
