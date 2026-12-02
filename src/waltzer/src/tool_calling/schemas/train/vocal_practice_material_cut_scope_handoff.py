"""Translate an authorized score cut into practice-file coordinates, read only."""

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


def _span(start, stop):
    return f"{start}–{stop}"


def _fixtures():
    rng = Random(35921)
    for _ in range(190):
        for fault in (None, "catalog", "markers"):
            rehearsal = f"H{rng.getrandbits(40):010x}"
            movement, neighbor = rng.sample(
                ("Gloria", "Credo", "Sanctus", "Agnus", "Kyrie"), 2
            )
            edition, alternate = rng.sample(("E1", "E2", "E3"), 2)
            start = rng.randint(19, 64)
            stop = start + rng.randint(5, 11)
            left = rng.randint(2, 13)
            right = left + stop - start + rng.choice((-2, -1, 0, 1, 2))
            observed = {
                "movement": movement,
                "edition": edition if fault != "catalog" else alternate,
                "score": _span(start, stop),
            }
            if fault == "markers":
                changed = rng.choice(tuple(observed))
                observed[changed] = {
                    "movement": neighbor,
                    "edition": alternate,
                    "score": _span(start, stop + 1),
                }[changed]
            yield (
                rehearsal,
                {
                    "movement": movement,
                    "neighbor": neighbor,
                    "edition": edition,
                    "score": _span(start, stop),
                    "local": _span(left, right),
                    "markers": observed,
                    "candidate": f"a{rng.getrandbits(24):06x}",
                    "other": f"a{rng.getrandbits(24):06x}",
                    "catalog_edition": alternate if fault == "catalog" else edition,
                    "old": f"{neighbor} {alternate}, file mm. {_span(left + 1, right + 2)}",
                },
            )


ROWS = dict(_fixtures())


def _scope(rehearsal):
    row = ROWS[rehearsal]
    return {field: row[field] for field in ("movement", "edition", "score")}


def _inventory(rehearsal, movement):
    row = ROWS[rehearsal]
    if movement != row["movement"]:
        raise ValueError("No practice inventory for the requested movement")
    return {
        "file": row["candidate"],
        "edition": row["catalog_edition"],
        "other": f"{row['neighbor']} {row['edition']} {row['other']}",
    }


def _file(rehearsal, file):
    row = ROWS[rehearsal]
    if file != row["candidate"]:
        raise ValueError("No coordinate data for this practice file")
    return row


def _map(rehearsal, file, score_measures):
    row = _file(rehearsal, file)
    if score_measures != row["score"]:
        raise ValueError("No concordance entry for these score boundaries")
    return {"local": row["local"]}


def _markers(rehearsal, file, file_measures):
    row = _file(rehearsal, file)
    if file_measures != row["local"]:
        raise ValueError("No embedded markers at the requested file boundaries")
    return row["markers"]


def _archive(rehearsal):
    return ROWS[rehearsal]["old"]


def _state(rehearsal):
    row = ROWS[rehearsal]
    if row["catalog_edition"] != row["edition"]:
        return "edition_gap"
    return "matched" if row["markers"] == _scope(rehearsal) else "marker_conflict"


def _cases(rng, count, state=None):
    keys = [key for key in ROWS if state is None or _state(key) == state]
    for rehearsal in rng.sample(keys, count):
        row = ROWS[rehearsal]
        yield {
            "rehearsal": rehearsal,
            "movement": row["movement"],
            "score": row["score"],
            "file": row["candidate"],
            "local": row["local"],
        }


REHEARSAL = Parameter(("rehearsal", "session_ref"))
FILE = Parameter(("file", "practice_item"))
SCOPE = Call("scope", rehearsal="{rehearsal}", save_as="scope")
INVENTORY = Call(
    "inventory", rehearsal="{rehearsal}", movement="{scope.movement}", save_as="catalog"
)
MAPPING = Call(
    "map",
    rehearsal="{rehearsal}",
    file="{catalog.file}",
    score_measures="{scope.score}",
    save_as="mapping",
)
MARKERS = Call(
    "markers",
    rehearsal="{rehearsal}",
    file="{catalog.file}",
    file_measures="{mapping.local}",
    save_as="markers",
)
HANDOFF = User(
    (
        "For {rehearsal}, give the practice-file cut only if the authorized movement, exact edition and boundary markers line up. No score edits.",
        "What file and file measure numbers can I hand the singers for {rehearsal}? Use the authorized cut and flag conflicts rather than guessing.",
        "Check whether {rehearsal}'s approved score cut translates to a verified practice cut. Give the handoff if it matches; leave all scores alone.",
    )
)

SCHEMA = Schema(
    id="vocal_practice_material_cut_scope_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "scope",
            ("authorized_rehearsal_cut", "read_cut_scope"),
            (
                "Read the approved movement, edition and score measures.",
                "Get the authorized score boundaries for this rehearsal.",
            ),
            (REHEARSAL,),
        ),
        Tool(
            "inventory",
            ("practice_file_catalog", "movement_file_index"),
            (
                "Look up the movement's practice file and edition.",
                "List the requested movement's file and nearby alternatives.",
            ),
            (REHEARSAL, Parameter(("movement", "score_section"))),
        ),
        Tool(
            "map",
            ("score_to_file_measures", "read_measure_concordance"),
            (
                "Map score boundaries to practice-file measures.",
                "Translate the score range using this file's concordance.",
            ),
            (REHEARSAL, FILE, Parameter(("score_measures", "score_range"))),
        ),
        Tool(
            "markers",
            ("read_embedded_cut_markers", "inspect_boundary_tags"),
            (
                "Independently read movement, edition and source boundary labels in the file.",
                "Read actual file tags at the requested local boundaries.",
            ),
            (REHEARSAL, FILE, Parameter(("file_measures", "local_range"))),
        ),
        Tool(
            "archive",
            ("prior_practice_note", "archived_handoff"),
            (
                "Read the old handoff note, not current authorization.",
                "Look up the previous practice reminder.",
            ),
            (REHEARSAL,),
        ),
    ),
    tasks=(
        Task(
            "verified_handoff",
            (
                (
                    HANDOFF,
                    SCOPE,
                    INVENTORY,
                    MAPPING,
                    MARKERS,
                    Assistant(
                        (
                            "Use {catalog.file}, {scope.movement} {scope.edition}, file mm. {mapping.local} (score mm. {scope.score}). Embedded markers agree. No score edits.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "matched"),
        ),
        Task(
            "hold_for_edition",
            (
                (
                    HANDOFF,
                    SCOPE,
                    INVENTORY,
                    Assistant(
                        (
                            "No handoff: {scope.movement} requires {scope.edition}, but its catalog file is {catalog.edition}. The other movement is not a substitute. No score edits.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "edition_gap"),
        ),
        Task(
            "hold_for_markers",
            (
                (
                    HANDOFF,
                    SCOPE,
                    INVENTORY,
                    MAPPING,
                    MARKERS,
                    Assistant(
                        (
                            "No handoff. File mm. {mapping.local} are tagged {markers.movement} {markers.edition}, score mm. {markers.score}; authorization is {scope.movement} {scope.edition}, mm. {scope.score}. No score edits.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "marker_conflict"),
        ),
        Task(
            "authorized_scope_only",
            (
                (
                    User(
                        (
                            "What movement, edition and score measures were actually approved for {rehearsal}? No file handoff yet.",
                            "Read me the approved cut for {rehearsal} in score coordinates, not practice file numbers.",
                            "Which score cut carries authorization for {rehearsal}? Don't translate it yet.",
                        )
                    ),
                    SCOPE,
                    Assistant(
                        (
                            "Authorized: {scope.movement} {scope.edition}, score mm. {scope.score}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog_only",
            (
                (
                    User(
                        (
                            "What practice file and edition are cataloged for {movement} in {rehearsal}? No cut recommendation.",
                            "Read the {movement} file listing for {rehearsal}; I just need the cataloged edition, not approval.",
                            "Which file does the practice catalog list for {movement} in {rehearsal}, and what edition is it tagged?",
                        )
                    ),
                    Call(
                        "inventory",
                        rehearsal="{rehearsal}",
                        movement="{movement}",
                        save_as="catalog",
                    ),
                    Assistant(
                        (
                            "Catalog lists {catalog.file} for {movement}, edition {catalog.edition}. This isn't authorization.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_markers_only",
            (
                (
                    User(
                        (
                            "Read the actual boundary tags at file mm. {local} in {file}, {rehearsal}. I'm not asking you to authorize a cut.",
                            "For {rehearsal}, inspect {file} at its local measures {local}; report the tagged movement, edition and source range.",
                            "Look up what's embedded at the ends of file mm. {local} in {file} for {rehearsal}. Don't rely on the concordance map.",
                        )
                    ),
                    Call(
                        "markers",
                        rehearsal="{rehearsal}",
                        file="{file}",
                        file_measures="{local}",
                        save_as="markers",
                    ),
                    Assistant(
                        (
                            "Embedded tags: {markers.movement} {markers.edition}, score mm. {markers.score}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "archived_note_only",
            (
                (
                    User(
                        (
                            "Find the old handoff wording for {rehearsal}. Don't use it to authorize this session's cut.",
                            "What did the archived reminder say for {rehearsal}? No new cut or edits.",
                            "Read the previous practice note for {rehearsal}, not the current approval.",
                        )
                    ),
                    Call("archive", rehearsal="{rehearsal}", save_as="old"),
                    Assistant(
                        (
                            "Prior note: {old}. This is historical, not current authorization.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("scope", _scope),
        ("inventory", _inventory),
        ("map", _map),
        ("markers", _markers),
        ("archive", _archive),
    )
}
