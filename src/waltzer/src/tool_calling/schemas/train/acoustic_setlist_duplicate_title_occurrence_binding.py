"""Bind duplicate titles only where a cue witness distinguishes a logged occurrence."""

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
    "Low Bridge",
    "Overture",
    "Elm Road",
    "Glass Lake",
    "Fog Bell",
    "Yellow Kite",
    "Last Train",
    "Breakwater",
)


def _records():
    rng = random.Random(42755)
    refs = iter(rng.sample(range(10000, 99000), 7200))
    for index in range(1200):
        sheet, note, other, cue, first, second = (
            f"{prefix}{next(refs)}" for prefix in "SNNCII"
        )
        title, before, after, different = rng.sample(_SONGS, 4)
        ordinal = rng.randint(1, 3)
        neighbors = f"{before} / {after}"
        swapped = (
            f"{before} / {different}"
            if rng.getrandbits(1)
            else f"{different} / {after}"
        )
        offset = ordinal + 1 if ordinal < 3 else ordinal - 1
        earlier, later = rng.sample(range(1, 8), 2)
        branch = index % 4
        a = (ordinal, neighbors) if branch in (0, 2) else (offset, neighbors)
        b = (ordinal, neighbors) if branch in (1, 2) else (ordinal, swapped)
        if branch == 0 and rng.getrandbits(1):
            b = (offset, neighbors)
        if branch == 1 and rng.getrandbits(1):
            a = (ordinal, swapped)
        yield {
            "sheet": sheet,
            "note": note,
            "other": other,
            "cue": cue,
            "title": title,
            "ordinal": ordinal,
            "neighbors": neighbors,
            "a": {"entry": first, "take": earlier, "ordinal": a[0], "neighbors": a[1]},
            "b": {"entry": second, "take": later, "ordinal": b[0], "neighbors": b[1]},
        }


_SHEETS = {row["sheet"]: row for row in _records()}
_NOTES = {row[key]: (row, key) for row in _SHEETS.values() for key in ("note", "other")}
_CUES = {row["cue"]: row for row in _SHEETS.values()}
_ENTRIES = {
    row[key]["entry"]: row[key] for row in _SHEETS.values() for key in ("a", "b")
}


def _note(note):
    row, key = _NOTES[note]
    cue = row["cue"] if key == "note" else None
    return {"sheet": row["sheet"], "title": row["title"], "cue": cue}


def _cue(cue):
    row = _CUES.get(cue)
    if row is None:
        return {"status": "no cue witness found"}
    return {"ordinal": row["ordinal"], "neighbors": row["neighbors"]}


def _occurrences(sheet, title):
    row = _SHEETS[sheet]
    return {key: row[key] for key in ("a", "b")} if row["title"] == title else {}


def _take(entry):
    return {"take": _ENTRIES[entry]["take"]}


def _index(sheet):
    row = _SHEETS[sheet]
    return {"notes": f"{row['note']}, {row['other']}"}


def _matches(row):
    return "".join(
        key
        for key in ("a", "b")
        if (row[key]["ordinal"], row[key]["neighbors"])
        == (row["ordinal"], row["neighbors"])
    )


def _cases(rng, count, *, matches=None):
    return rng.sample(
        [
            row
            for row in _SHEETS.values()
            if matches is None or _matches(row) == matches
        ],
        count,
    )


def _missing_cue_cases(rng, count):
    return [{"note": row["other"]} for row in _cases(rng, count)]


def _entry_cases(rng, count):
    return [
        {"entry": rng.choice((row["a"], row["b"]))["entry"]}
        for row in _cases(rng, count)
    ]


SHEET = Parameter(("sheet", "set_ref"))
TITLE = Parameter(("title", "song"))
NOTE = Parameter(("note", "annotation"))
CUE = Parameter(("cue", "cue_log"))
ENTRY = Parameter(("entry", "occurrence_id"))
NOTE_READ = Call("note", note="{note}", save_as="tag")
JOIN = User(
    (
        "Which logged occurrence should note {note} refer to? Match its title and the cue log's neighbors and within-take ordinal. Keep ties.",
        "Resolve {note} against the listed takes using the witnessed surrounding songs and title occurrence number. Give all exact matches.",
        "Identify the occurrence for note {note} from the set records and separate cue evidence. Don't guess if multiple takes fit.",
    )
)
_SUMMARIES = {
    "a": "Only {candidates.a.entry} (take {candidates.a.take}) matches both cues.",
    "b": "Only {candidates.b.entry} (take {candidates.b.take}) matches both cues.",
    "ab": "Both {candidates.a.entry} and {candidates.b.entry} match. Keep both; a take identifier is needed.",
    "": "Neither candidate matches both cues. Keep the note unbound.",
}


def _join(task_id, matches):
    return Task(
        task_id,
        (
            (
                JOIN,
                NOTE_READ,
                Call("cue", cue="{tag.cue}", save_as="witness"),
                Call(
                    "occurrences",
                    sheet="{tag.sheet}",
                    title="{tag.title}",
                    save_as="candidates",
                ),
                Assistant(
                    (
                        "{tag.title}, occurrence {witness.ordinal} within its take, between {witness.neighbors}: "
                        + _SUMMARIES[matches],
                    )
                ),
            ),
        ),
        partial(_cases, matches=matches),
    )


SIMULATIONS = {
    "note": (direct_case, _note),
    "cue": (direct_case, _cue),
    "occurrences": (direct_case, _occurrences),
    "take": (direct_case, _take),
    "index": (direct_case, _index),
}
SCHEMA = Schema(
    id="acoustic_setlist_duplicate_title_occurrence_binding",
    tools=(
        Tool(
            "note",
            ("read_song_note", "annotation_header"),
            (
                "Read a note's title and source refs.",
                "Find the set and cue cited by a note.",
            ),
            (NOTE,),
        ),
        Tool(
            "cue",
            ("cue_witness", "heard_neighbors"),
            (
                "Read witnessed neighbors and title ordinal.",
                "Get the cue's adjacent songs and within-take count.",
            ),
            (CUE,),
        ),
        Tool(
            "occurrences",
            ("find_title_entries", "song_occurrences"),
            (
                "List title matches by take on a set.",
                "Find exact-title entries and their placement.",
            ),
            (SHEET, TITLE),
        ),
        Tool(
            "take",
            ("entry_take", "take_number"),
            (
                "Read the take number for an entry ID.",
                "Look up which take owns an occurrence.",
            ),
            (ENTRY,),
        ),
        Tool(
            "index",
            ("set_note_index", "list_annotations"),
            (
                "List note references on a set.",
                "Find available annotation IDs for a set.",
            ),
            (SHEET,),
        ),
    ),
    tasks=(
        _join("first_match", "a"),
        _join("second_match", "b"),
        _join("competing", "ab"),
        _join("unbound", ""),
        Task(
            "missing_cue",
            (
                (
                    JOIN,
                    NOTE_READ,
                    Assistant(
                        (
                            "{note} lists {tag.title} but has no cue reference. Leave it unbound until there is evidence for the neighbors and ordinal.",
                        )
                    ),
                ),
            ),
            _missing_cue_cases,
        ),
        Task(
            "intake",
            (
                (
                    User(
                        (
                            "What title and set are on {note}? Give the linked cue reference too.",
                            "Read the header of {note}, not the take it might belong to.",
                            "What did the author cite in note {note}? I don't need it matched yet.",
                        )
                    ),
                    NOTE_READ,
                    Assistant(
                        ("{tag.title} on {tag.sheet}; cue reference {tag.cue}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cue_only",
            (
                (
                    User(
                        (
                            "Which songs flank cue {cue}, and what ordinal does it give?",
                            "Get the cue witness for {cue}; don't pick a take.",
                            "Read just the neighbors and within-take title ordinal in {cue}.",
                        )
                    ),
                    Call("cue", cue="{cue}"),
                    Assistant(
                        (
                            "Occurrence {result.ordinal} within its take, between {result.neighbors}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "title_only",
            (
                (
                    User(
                        (
                            "List entries titled {title} on {sheet}; don't tie them to a note.",
                            "On set {sheet}, give me the occurrence IDs for {title}.",
                            "Find all exact-title hits for {title} on {sheet}, not just the first.",
                        )
                    ),
                    Call("occurrences", sheet="{sheet}", title="{title}"),
                    Assistant(
                        (
                            "{result.a.entry} (take {result.a.take}) and {result.b.entry} (take {result.b.take}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "take_only",
            (
                (
                    User(
                        (
                            "Which take contains entry {entry}?",
                            "Look up the recording take for occurrence {entry}.",
                            "Give me the take number attached to {entry}, not its song ordinal.",
                        )
                    ),
                    Call("take", entry="{entry}"),
                    Assistant(("{entry} belongs to take {result.take}.",)),
                ),
            ),
            _entry_cases,
        ),
        Task(
            "choose_note",
            (
                (
                    User(
                        (
                            "I want to match a note on {sheet} but forgot the note ID. List the choices first.",
                            "Find the note references on {sheet}; don't bind anything until I pick one.",
                            "Before matching a duplicate on {sheet}, tell me which notes I can choose from.",
                        )
                    ),
                    Call("index", sheet="{sheet}"),
                    Assistant(
                        ("Notes on {sheet}: {result.notes}. Which one should I match?",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
