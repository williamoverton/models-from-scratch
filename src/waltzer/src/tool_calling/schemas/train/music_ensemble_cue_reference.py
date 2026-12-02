"""Read ensemble cues as orientation, not as notes for the receiving player."""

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
    rng = Random(81628)
    refs = rng.sample(range(10000, 99999), 1800)
    documented_flags = [True, False] * 300
    rng.shuffle(documented_flags)
    for ix, documented in enumerate(documented_flags):
        part, cue, source = map(str, refs[3 * ix : 3 * ix + 3])
        bar = rng.randrange(8, 100)
        player, origin = rng.sample(
            ("flute", "oboe", "viola", "bassoon", "horn", "cello"), 2
        )
        editions = ("Edition 2.1", "Edition 3.0", "Proof B", "Proof D")
        source_edition, alternate = rng.sample(editions, 2)
        desk_edition = rng.choice((source_edition, alternate, alternate))
        archive_edition = rng.choice(
            (source_edition, source_edition, source_edition, alternate)
        )
        pitch = rng.choice(("A4", "B3", "C5", "D5", "F4", "G3"))
        yield (
            part,
            (bar, player, pitch, cue, desk_edition, bar + rng.randrange(1, 6)),
            cue,
            (
                origin,
                source,
                source_edition,
                bar + rng.randrange(-2, 3),
                documented,
            ),
            source,
            (
                archive_edition,
                rng.choice(
                    ("bound full score", "conductor proof", "corrected score PDF")
                ),
            ),
        )


PARTS, CUES, SOURCES = {}, {}, {}
for _part, _line, _cue, _note, _source, _copy in _records():
    PARTS[_part] = _line
    CUES[_cue] = _note
    SOURCES[_source] = _copy


def _line(part, bar):
    marked, player, pitch, cue, _, _ = PARTS[part]
    if int(bar) != marked:
        return {"marking": "no cue cataloged at this bar"}
    return {
        "player": player,
        "small_notes": pitch,
        "marking": "cue over rest",
        "cue": cue,
    }


def _register(cue):
    instrument, source, edition, bar, documented = CUES[cue]
    if not documented:
        return {"status": "no documented source"}
    return {"instrument": instrument, "source": source, "version": edition, "bar": bar}


def _desk(part):
    return {"version": PARTS[part][4]}


def _source(source, desk_version):
    version, medium = SOURCES[source]
    return {
        "version": version,
        "copy": medium,
        "comparison": "matches" if version == desk_version else "differs from",
    }


def _entrance(part, after):
    _, player, _, _, _, entrance = PARTS[part]
    if entrance <= int(after):
        return {"player": player, "entrance": "none indexed after that bar"}
    return {"player": player, "entrance": f"bar {entrance}"}


def _cases(documented=None):
    def cases(rng, count):
        pool = [
            part
            for part, row in PARTS.items()
            if documented is None or CUES[row[3]][4] == documented
        ]
        for part in rng.sample(pool, count):
            bar, player, _, cue, desk_version, _ = PARTS[part]
            _, source, registered_version, _, _ = CUES[cue]
            yield {
                "part": part,
                "bar": str(bar),
                "player": player,
                "source": source,
                "desk_version": desk_version,
                "registered_comparison": "matches"
                if registered_version == desk_version
                else "differs from",
            }

    return cases


PART = Parameter(("part", "desk_part"))
BAR = Parameter(("bar", "measure"))
CUE = Parameter(("cue", "cue_ref"))
SOURCE = Parameter(("source", "score_ref"))
VERSION = Parameter(("desk_version", "part_edition"))
LINE = Call("line", part="{part}", bar="{bar}")
DESK = Call("desk", part="{part}")
PROVENANCE = User(
    (
        "Trace the cue in part {part}, bar {bar}, to its documented score and version. If found, compare it to the desk edition.",
        "Where did the small notes in {part} at {bar} come from? Use the cue register, and check the version against the desk if there's a source.",
        "Find the recorded score reference for {part} bar {bar}. If documented, check whether its edition agrees with the player's copy; don't guess.",
    )
)
REGISTER = Call("register", save_as="record", cue="{result.cue}")

SCHEMA = Schema(
    "music_ensemble_cue_reference",
    tools=(
        Tool(
            "line",
            ("inspect_part_marks", "read_measure_marks"),
            (
                "Read cue and rest markings in one part bar.",
                "Identify small-note markings without inferring entrances.",
            ),
            (PART, BAR),
        ),
        Tool(
            "register",
            ("cue_source_register", "cue_provenance"),
            (
                "Find the documented source for a cue reference.",
                "Look up a cue's source instrument, score and edition.",
            ),
            (CUE,),
        ),
        Tool(
            "desk",
            ("desk_edition", "current_part_version"),
            (
                "Read the version in use at the stand.",
                "Get the version stamped on the player's part.",
            ),
            (PART,),
        ),
        Tool(
            "source",
            ("compare_source_copy", "check_edition"),
            (
                "Read the archived source copy and compare it to a desk version.",
                "Compare archived score and desk edition labels.",
            ),
            (SOURCE, VERSION),
        ),
        Tool(
            "entrance",
            ("next_played_entry", "find_performer_entrance"),
            (
                "Find the next full-size entry after a bar, ignoring cues.",
                "Locate the player's next sounding entrance.",
            ),
            (PART, Parameter(("after", "after_bar"))),
        ),
    ),
    tasks=(
        Task(
            "cue_or_play",
            (
                (
                    User(
                        (
                            "In {part} at bar {bar}, should the {player} play the little notes? Just read the markings.",
                            "Look at the small notes over bar {bar} of part {part}. Are those actual player notes?",
                            "Is bar {bar} of {part} a cue or a playing instruction?",
                        )
                    ),
                    LINE,
                    Assistant(
                        (
                            "It's a {result.marking}. The {result.player} rests; the small {result.small_notes} is for reference.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "documented_source",
            (
                (
                    PROVENANCE,
                    LINE,
                    REGISTER,
                    Call("desk", save_as="stand", part="{part}"),
                    Call(
                        "source",
                        save_as="archive",
                        source="{record.source}",
                        desk_version="{stand.version}",
                    ),
                    Assistant(
                        (
                            "The register cites {record.instrument}, score {record.source} bar {record.bar} ({record.version}), which {registered_comparison} the desk edition ({stand.version}). Separately, the archived {archive.copy} is labeled {archive.version}, which {archive.comparison} the desk edition.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "undocumented_source",
            (
                (
                    PROVENANCE,
                    LINE,
                    REGISTER,
                    Assistant(
                        (
                            "Cue {result.cue} has {record.status}, so there's no source edition to compare. The part marks it as a {result.marking}.",
                        )
                    ),
                ),
            ),
            _cases(False),
        ),
        Task(
            "player_entry",
            (
                (
                    User(
                        (
                            "What's the {player}'s first real entrance after bar {bar} in {part}? Ignore the cue.",
                            "Go past bar {bar} in {part}; where does the player actually come in?",
                            "For part {part}, find the next played entry after {bar}, not a reference cue.",
                        )
                    ),
                    Call("entrance", part="{part}", after="{bar}"),
                    Assistant(
                        (
                            "The {result.player}'s next played entrance is {result.entrance}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "desk_only",
            (
                (
                    User(
                        (
                            "What edition is printed on desk part {part}? Not the source score's version.",
                            "Read the copy version at the stand for {part}; no provenance search.",
                            "Pull the active version label of part {part} for me.",
                        )
                    ),
                    DESK,
                    Assistant(("The desk copy is marked {result.version}.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "source_copy_only",
            (
                (
                    User(
                        (
                            "I have {desk_version} on the stand. Read the edition of archived score {source} and compare the labels.",
                            "Does source copy {source} carry the same edition label as my {desk_version} part?",
                            "Compare the stamp on score {source} to {desk_version}. I don't need the cue register.",
                        )
                    ),
                    Call("source", source="{source}", desk_version="{desk_version}"),
                    Assistant(
                        (
                            "The {result.copy} says {result.version}; that {result.comparison} your {desk_version} label.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "line": (direct_case, _line),
    "register": (direct_case, _register),
    "desk": (direct_case, _desk),
    "source": (direct_case, _source),
    "entrance": (direct_case, _entrance),
}
