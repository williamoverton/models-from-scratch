"""Preview ordered virtual inserts without editing album inventory."""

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


_POSITIONS = ("A", "B", "C", "D", "E")
_EMPTY = "empty"


def _records():
    rng = Random(919809)
    spreads, revisions = (rng.sample(range(1000, 9999), 640) for _ in range(2))
    for spread, revision in zip(spreads, revisions, strict=True):
        labels = iter(rng.sample(tuple("FGHJKLMNPQRSTUVXYZ"), 7))
        original = {
            slot: next(labels) if rng.random() < 0.78 else _EMPTY for slot in _POSITIONS
        }
        incoming, other = next(labels), next(labels)
        pins = frozenset(rng.sample(_POSITIONS, rng.randint(1, 2)))
        rule = rng.choice(("skip", "stop"))
        destination = rng.choice(("overflow tray", "unplaced list"))
        # Layout labels and the independent index can each have transcription drift.
        layout, indexed = original.copy(), original.copy()
        if rng.random() < 0.4:
            layout[rng.choice(_POSITIONS)] = _EMPTY
        if rng.random() < 0.5:
            indexed[rng.choice(_POSITIONS)] = other
        yield (
            f"A{spread}",
            (f"R{revision}", layout, pins, rule, destination, indexed, incoming),
        )


_ALBUMS = dict(_records())
_REVISIONS = {row[0]: row for row in _ALBUMS.values()}


def _layout(album):
    rev, layout, *_ = _ALBUMS[album]
    return {
        "revision": rev,
        "slots": ", ".join(f"{slot}={card}" for slot, card in layout.items()),
    }


def _fixed(album):
    _, _, pins, rule, *_ = _ALBUMS[album]
    return {
        "slots": ", ".join(sorted(pins)),
        "rule": "bypass fixed positions"
        if rule == "skip"
        else "stop at a fixed position",
    }


def _overflow(album):
    return {"destination": _ALBUMS[album][4]}


def _preview(revision, card, start):
    _, layout, pins, rule, destination, *_ = _REVISIONS[revision]
    carry = card
    changed = []
    for slot in _POSITIONS[_POSITIONS.index(start) :]:
        if slot in pins:
            if rule == "stop":
                break
            continue
        changed.append(f"{slot}={carry}")
        carry = layout[slot]
        if carry == _EMPTY:
            break
    return {
        "writes": ", ".join(changed) or "none",
        "overflow": "none" if carry == _EMPTY else f"{carry} to {destination}",
    }


def _verify(revision, slot):
    _, layout, _, _, _, indexed, _ = _REVISIONS[revision]
    listed, counted = layout[slot], indexed[slot]
    return {
        "layout": listed,
        "index": counted,
        "status": "agree" if listed == counted else "disagree",
    }


def _cases(rng, count):
    for album in rng.sample(tuple(_ALBUMS), count):
        _, layout, pins, _, _, indexed, card = _ALBUMS[album]
        different = [slot for slot in _POSITIONS if layout[slot] != indexed[slot]]
        yield {
            "album": album,
            "card": card,
            "start": rng.choice(rng.choice((_POSITIONS, tuple(sorted(pins))))),
            "spot": rng.choice(rng.choice((_POSITIONS, different or _POSITIONS))),
        }


ALBUM = Parameter(("album", "album_ref"))
REVISION = Parameter(("revision", "layout_rev"))
LAYOUT = Call("layout", album="{album}", save_as="layout")
SIMULATIONS = {
    "layout": (direct_case, _layout),
    "fixed": (direct_case, _fixed),
    "overflow": (direct_case, _overflow),
    "preview": (direct_case, _preview),
    "verify": (direct_case, _verify),
}
SCHEMA = Schema(
    id="postcard_collection_album_insert_displacement",
    offer_all_tools=True,
    tools=(
        Tool(
            "layout",
            ("current_pocket_order", "read_album_layout"),
            (
                "Read ordered slots and the layout revision.",
                "Find the album pocket list and snapshot ID.",
            ),
            (ALBUM,),
        ),
        Tool(
            "fixed",
            ("read_fixed_pockets", "pocket_barriers"),
            (
                "Read fixed slots and their shift rule.",
                "Find pins and whether an insert stops or skips.",
            ),
            (ALBUM,),
        ),
        Tool(
            "overflow",
            ("read_overflow_rule", "album_spill_policy"),
            (
                "Read the virtual overflow destination.",
                "Find where displaced cards go when blocked or full.",
            ),
            (ALBUM,),
        ),
        Tool(
            "preview",
            ("preview_album_insert", "simulate_pocket_shift"),
            (
                "Project ordered insertion from the start pocket, respecting pins.",
                "Preview displacement and spill by revision; never edits inventory.",
            ),
            (
                REVISION,
                Parameter(("card", "incoming_label")),
                Parameter(("start", "start_pocket")),
            ),
        ),
        Tool(
            "verify",
            ("compare_pocket_index", "verify_slot_label"),
            (
                "Compare one slot's layout label and separate card index.",
                "Cross-check a revision slot against independent indexing.",
            ),
            (REVISION, Parameter(("slot", "pocket_label"))),
        ),
    ),
    tasks=(
        Task(
            "layout_without_target",
            (
                (
                    User(
                        (
                            "I'm planning an insert in {album}, but haven't picked a pocket. Show the current order only.",
                            "Read the ordered pockets for {album}; I'll pick a start slot later.",
                            "Where are the cards and empty pockets in {album}? Don't simulate an insert yet.",
                        )
                    ),
                    LAYOUT,
                    Assistant(
                        ("Current order: {layout.slots}. No insert preview yet.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "fixed_slot_rule",
            (
                (
                    User(
                        (
                            "Which pockets in {album} are fixed, and do inserts skip or stop there?",
                            "Read the fixed-pocket settings for {album}, not the card order.",
                            "Check {album}'s pins and what they mean for shifting; don't simulate anything.",
                        )
                    ),
                    Call("fixed", album="{album}"),
                    Assistant(("Fixed: {result.slots}; rule: {result.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "overflow_policy_only",
            (
                (
                    User(
                        (
                            "If a virtual insert runs out of room in {album}, what's its spill destination?",
                            "Read the overflow setting for {album}; no insert preview.",
                            "Where does the plan for {album} put overflow when a slot is blocked or the leaf is full?",
                        )
                    ),
                    Call("overflow", album="{album}"),
                    Assistant(("Virtual overflow destination: {result.destination}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ordered_insert_preview",
            (
                (
                    User(
                        (
                            "Preview inserting {card} at pocket {start} in {album}, shifting forward under its fixed-slot rule. Don't edit inventory.",
                            "Simulate {card} from starting slot {start} in {album}; show changes and spill, with no edits.",
                            "For {album}, what would move if {card} were inserted starting at {start}? Virtual preview only.",
                        )
                    ),
                    LAYOUT,
                    Call(
                        "preview",
                        revision="{layout.revision}",
                        card="{card}",
                        start="{start}",
                    ),
                    Assistant(
                        (
                            "Proposed pocket assignments: {result.writes}. Overflow: {result.overflow}. Nothing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_slot_index",
            (
                (
                    User(
                        (
                            "Cross-check pocket {spot} in {album} against the separate card index before I plan an insert.",
                            "Do the layout and card index agree about {album} pocket {spot}? Check without editing.",
                            "Compare the independent index with the current layout for pocket {spot} in {album}.",
                        )
                    ),
                    LAYOUT,
                    Call("verify", revision="{layout.revision}", slot="{spot}"),
                    Assistant(
                        (
                            "Pocket {spot}: layout says {result.layout}; index says {result.index}. They {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
