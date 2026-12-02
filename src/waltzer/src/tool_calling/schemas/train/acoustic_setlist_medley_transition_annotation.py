"""Interpret one shared set-list glyph using edition and pair evidence."""

import random
from functools import partial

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

_SONGS = (
    "Spring Line",
    "Small Hours",
    "Half Tide",
    "Blue Tern",
    "Cut Glass",
    "South Bank",
    "Wild Mint",
)
_RELATIONS = ("segue", "alternative")
_OPPOSITE = {"segue": "alternative", "alternative": "segue"}


def _records():
    rng = random.Random(85234)
    refs = iter(rng.sample(range(10000, 99000), 6000))
    for index in range(1200):
        block, edition, other, witness, page = (
            f"{prefix}{next(refs)}" for prefix in "BEENP"
        )
        first, second, third = rng.sample(_SONGS, 3)
        left = rng.randint(1, 14)
        right = left + rng.choice((1, 2))
        slots = f"{left}/{right}"
        branch = index % 4
        relation = _RELATIONS[branch] if branch < 2 else rng.choice(_RELATIONS)
        yield {
            "block": block,
            "edition": edition,
            "other": other,
            "witness": witness,
            "page": page,
            "slots": slots,
            "songs": f"{first} / {second}",
            "following": third,
            "relation": relation,
            "heard": _OPPOSITE[relation] if branch == 2 else relation,
            "witness_edition": other if branch == 3 and index % 8 == 3 else edition,
            "witness_slots": f"{right}/{left}"
            if branch == 3 and index % 8 == 7
            else slots,
        }


_BLOCKS = {row["block"]: row for row in _records()}
_PAGES = {row["page"]: row for row in _BLOCKS.values()}
_NOTES = {row["witness"]: row for row in _BLOCKS.values()}
_LEGENDS = {
    row[key]: relation
    for row in _BLOCKS.values()
    for key, relation in (
        ("edition", row["relation"]),
        ("other", _OPPOSITE[row["relation"]]),
    )
}


def _mark(block):
    row = _BLOCKS[block]
    return {
        "glyph": ">",
        **{key: row[key] for key in ("edition", "witness", "songs", "slots")},
    }


def _legend(edition):
    return {"glyph": ">", "means": _LEGENDS[edition]}


def _witness(note):
    row = _NOTES[note]
    return {
        "edition": row["witness_edition"],
        "slots": row["witness_slots"],
        "observed": row["heard"],
    }


def _copies(page):
    row = _PAGES[page]
    return {"copies": f"{row['edition']}, {row['other']}"}


def _runsheet(block):
    return {"next_song": _BLOCKS[block]["following"]}


def _verdict(row):
    if (row["edition"], row["slots"]) != (row["witness_edition"], row["witness_slots"]):
        return "mismatch"
    if row["relation"] != row["heard"]:
        return "disagree"
    return row["relation"]


def _cases(rng, count, *, verdict=None):
    return rng.sample(
        [
            row
            for row in _BLOCKS.values()
            if verdict is None or _verdict(row) == verdict
        ],
        count,
    )


BLOCK = Parameter(("block", "mark_ref"))
EDITION = Parameter(("edition", "copy_id"))
NOTE = Parameter(("note", "witness_ref"))
PAGE = Parameter(("page", "page_ref"))
MARK = Call("mark", block="{block}", save_as="printed")
INTERPRET = User(
    (
        "What does the pair mark at {block} mean? Confirm it with that copy's legend and the witness for that exact pair.",
        "Is {block} a segue or a choice between songs? Check both the edition key and the pair observation.",
        "Interpret {block} only if its copy's key and the witness for the listed pair agree.",
    )
)
_SUMMARIES = {
    "segue": "Both sources support a segue for {printed.songs} in that order.",
    "alternative": "Both sources say the songs are alternatives: choose one, not a segue from one into the other.",
    "disagree": "The key says {key.means}, but the witness says {seen.observed}. Leave the annotation unresolved.",
    "mismatch": "The key says {key.means}, but the witness covers {seen.edition} slots {seen.slots}. That is not this ordered pair on this copy.",
}


def _interpret(verdict):
    return Task(
        verdict,
        (
            (
                INTERPRET,
                MARK,
                Call("legend", edition="{printed.edition}", save_as="key"),
                Call("witness", note="{printed.witness}", save_as="seen"),
                Assistant(
                    (
                        "{printed.edition}, slots {printed.slots}: "
                        + _SUMMARIES[verdict],
                    )
                ),
            ),
        ),
        partial(_cases, verdict=verdict),
    )


SIMULATIONS = {
    "mark": (direct_case, _mark),
    "legend": (direct_case, _legend),
    "witness": (direct_case, _witness),
    "copies": (direct_case, _copies),
    "runsheet": (direct_case, _runsheet),
}
SCHEMA = Schema(
    id="acoustic_setlist_medley_transition_annotation",
    tools=(
        Tool(
            "mark",
            ("read_pair_mark", "printed_pair"),
            ("Read a printed pair and glyph.", "Get marked slots and source refs."),
            (BLOCK,),
        ),
        Tool(
            "legend",
            ("edition_legend", "notation_key"),
            ("Read the legend for one edition.", "Look up a copy's glyph meaning."),
            (EDITION,),
        ),
        Tool(
            "witness",
            ("pair_witness", "rehearsal_note"),
            (
                "Read the witnessed pair treatment.",
                "Get a witness note's scope and observation.",
            ),
            (NOTE,),
        ),
        Tool(
            "copies",
            ("list_page_copies", "page_editions"),
            ("List editions sharing a page reference.", "Find copy IDs for a page."),
            (PAGE,),
        ),
        Tool(
            "runsheet",
            ("following_song", "after_block"),
            (
                "Read the scheduled song after a block.",
                "Find the next run-sheet entry.",
            ),
            (BLOCK,),
        ),
    ),
    tasks=(
        *(_interpret(verdict) for verdict in _SUMMARIES),
        Task(
            "print_only",
            (
                (
                    User(
                        (
                            "Transcribe the mark and pair at {block}; don't interpret them.",
                            "What songs, slots and symbol are printed at {block}?",
                            "Read {block} as written, without consulting the key.",
                        )
                    ),
                    MARK,
                    Assistant(
                        ("{printed.slots}: {printed.songs}; glyph '{printed.glyph}'.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "key_only",
            (
                (
                    User(
                        (
                            "What does > mean in the legend for {edition}?",
                            "Read the meaning of > in copy {edition}; I don't need a pair checked.",
                            "For edition {edition}, tell me just what its > key says.",
                        )
                    ),
                    Call("legend", edition="{edition}"),
                    Assistant(("In {edition}, > means {result.means}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "observe_only",
            (
                (
                    User(
                        (
                            "Read witness note {witness} and give its scope.",
                            "Which edition and pair does {witness} describe, and what was witnessed?",
                            "Just report the observation from {witness}; no interpretation of the printed mark.",
                        )
                    ),
                    Call("witness", note="{witness}"),
                    Assistant(
                        ("{result.edition}, slots {result.slots}: {result.observed}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "choose_copy",
            (
                (
                    User(
                        (
                            "I found > on page {page} but don't know the copy. List the possible editions first.",
                            "Which editions could page {page} be from? Don't interpret the arrow until I confirm.",
                            "Find the copy options for {page} before deciding what its > means.",
                        )
                    ),
                    Call("copies", page="{page}"),
                    Assistant(
                        ("Possible copies: {result.copies}. Which one do you have?",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "after_block",
            (
                (
                    User(
                        (
                            "Which song is scheduled after all of {block}?",
                            "Get the next run-sheet entry after block {block}, not the second song inside it.",
                            "What title comes immediately after {block} on the run sheet?",
                        )
                    ),
                    Call("runsheet", block="{block}"),
                    Assistant(("{result.next_song} follows the block.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
