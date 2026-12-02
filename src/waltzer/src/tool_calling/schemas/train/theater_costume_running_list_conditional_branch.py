"""Plan and conditionally select one performance variant without dropping shared cues."""

from itertools import product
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


_SHOWS = (
    "Thu matinee",
    "Thu evening",
    "Fri matinee",
    "Fri evening",
    "Sat matinee",
    "Sat evening",
)
_VERSIONS = (
    "Alder",
    "Birch",
    "Cedar",
    "Flint",
    "Hazel",
    "Iris",
    "Maple",
    "Reed",
    "Yew",
)
_ACTIONS = (
    "hang cape",
    "set cap",
    "swap belt",
    "pin sash",
    "zip coat",
    "unclip veil",
    "tie boots",
    "fold shawl",
    "lay gloves",
)


def _fixtures():
    rng = Random("exclusive wardrobe running-list cues")
    outcomes = ["single", "missing", "multiple", "unlisted"] * 220
    rng.shuffle(outcomes)
    specs = rng.sample(
        [
            spec
            for spec in product(_SHOWS, range(1, 10), _VERSIONS, _VERSIONS)
            if spec[2] != spec[3]
        ],
        len(outcomes),
    )
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 5 * len(outcomes)))
    sheets, records, maps, boards = {}, {}, {}, {}
    for (show, scene, first, second), outcome in zip(specs, outcomes):
        sheet, record, cue_map, board, receipt = (f"{next(refs):06X}" for _ in range(5))
        options = [first, second]
        chosen = rng.choice(options)
        if outcome == "single":
            recorded = [chosen]
        elif outcome == "missing":
            recorded = []
        elif outcome == "multiple":
            recorded = rng.sample(options, 2)
        else:
            recorded = [rng.choice([name for name in _VERSIONS if name not in options])]
        slots = rng.sample(range(11, 51), 6)
        actions = rng.sample(_ACTIONS, 6)
        cues = dict(zip(slots, actions))
        sets = {
            version: sorted(slots[2 * index : 2 * index + 2])
            for index, version in enumerate(options)
        }
        shared = sorted(slots[4:])
        active = rng.choice(options)
        active_ids = sorted([*sets[active], *shared])
        expected = sorted([*sets[chosen], *shared])
        post_version, post_ids = chosen, expected
        error = rng.choice(
            ("none", "none", "none", "drop shared", "other branch", "include other")
        )
        if error == "drop shared":
            omitted = rng.choice(shared)
            post_ids = [number for number in expected if number != omitted]
        elif error in ("other branch", "include other"):
            other = options[1 - options.index(chosen)]
            if error == "other branch":
                post_version, post_ids = other, sorted([*sets[other], *shared])
            else:
                post_ids = sorted([*expected, rng.choice(sets[other])])
        sheets[sheet] = {
            "show": show,
            "scene": scene,
            "record": record,
            "map": cue_map,
            "board": board,
            "receipt": receipt,
        }
        records[record] = (show, scene, tuple(recorded))
        maps[cue_map] = (sets, shared, cues)
        boards[board] = {"version": active, "cues": _ids(active_ids)}
        boards[receipt] = {"version": post_version, "cues": _ids(post_ids)}
    return sheets, records, maps, boards


def _ids(numbers):
    return ", ".join(f"Q{number}" for number in numbers)


def _lines(numbers, cues):
    return ", ".join(f"Q{number} {cues[number]}" for number in numbers)


_SHEETS, _RECORDS, _MAPS, _BOARDS = _fixtures()


def _sheet(sheet):
    return {
        key: val
        for key, val in _SHEETS[sheet].items()
        if key not in ("board", "receipt")
    }


def _record(record):
    show, scene, versions = _RECORDS[record]
    return {"show": show, "scene": scene, "versions": ", ".join(versions) or "none"}


def _map(cue_map):
    sets, shared, cues = _MAPS[cue_map]
    first, second = (
        {"version": version, "only": _lines(numbers, cues)}
        for version, numbers in sets.items()
    )
    return {"first": first, "second": second, "shared": _lines(shared, cues)}


def _board(board):
    return _BOARDS[board]


def _assess(record, cue_map):
    _, _, versions = _RECORDS[record]
    sets, shared, cues = _MAPS[cue_map]
    if not versions:
        return "no version is recorded", (), ""
    if len(versions) != 1:
        return "more than one version is recorded", (), ""
    version = versions[0]
    if version not in sets:
        return "the recorded version has no branch on this cue map", (), ""
    numbers = tuple(sorted([*shared, *sets[version]]))
    return f"use {version}: {_lines(numbers, cues)}", numbers, version


def _select(sheet, version):
    row = _SHEETS[sheet]
    _, _, selected = _assess(row["record"], row["map"])
    if not selected or version != selected:
        return {"status": "blocked"}
    return {"receipt": row["receipt"], "version": selected}


def _cases(view):
    def cases(rng, count):
        pool = {}
        for sheet, row in _SHEETS.items():
            _, numbers, _ = _assess(row["record"], row["map"])
            if (view == "valid" and not numbers) or (view == "blocked" and numbers):
                continue
            scope = (row["show"], row["scene"])
            if view == "record":
                details = _RECORDS[row["record"]][2]
            elif view == "board":
                details = tuple(_board(row["board"]).values())
            elif view == "map":
                options = _map(row["map"])
                details = (
                    options["first"]["version"],
                    options["first"]["only"],
                    options["second"]["version"],
                    options["second"]["only"],
                    options["shared"],
                )
            else:
                sets, shared, cues = _MAPS[row["map"]]
                details = (
                    _RECORDS[row["record"]][2],
                    *sets,
                    tuple(shared),
                    tuple(cues.items()),
                )
            pool.setdefault((*scope, *details), []).append(sheet)
        for signature in rng.sample(list(pool), count):
            sheet = rng.choice(pool[signature])
            row = _SHEETS[sheet]
            finding, numbers, selected = _assess(row["record"], row["map"])
            observed = _board(row["receipt"])
            expected = _ids(numbers)
            yield {
                "sheet": sheet,
                "show": row["show"],
                "scene": row["scene"],
                "record_ref": row["record"],
                "map_ref": row["map"],
                "board_ref": row["board"],
                "finding": finding,
                "expected": expected,
                "comparison": "matches"
                if (observed["version"], observed["cues"]) == (selected, expected)
                else "differs",
            }

    return cases


_CONTEXT = Call("sheet", save_as="sheet_data", sheet="{sheet}")
_RECORD_READ = Call("record", save_as="record", record="{sheet_data.record}")
_MAP_READ = Call("map", save_as="cues", cue_map="{sheet_data.map}")
_BRANCHES = "{cues.first.version} only: {cues.first.only}; {cues.second.version} only: {cues.second.only}; shared: {cues.shared}."
_STATUS = "Recorded: {record.versions}. " + _BRANCHES + " Decision: {finding}."
_CONDITIONAL = User(
    (
        "For {show} scene {scene}, activate the one recorded branch at {sheet} only if it's unambiguous and on the map. Keep the shared cues and verify the board.",
        "At {sheet} for {show} scene {scene}, select a branch only when exactly one mapped version is recorded. Retain shared cues and read back any selection.",
        "Check the version register and cue map on {sheet} ({show} scene {scene}). Apply just a single valid recorded branch, with shared cues, and verify if applied.",
    )
)

SCHEMA = Schema(
    id="theater_costume_running_list_conditional_branch",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("read_branch_change_sheet", "lookup_performance_cue_scope"),
            (
                "Read the scoped show and scene with version-register and cue-map refs.",
                "Locate the branch evidence for a running-list change sheet.",
            ),
            (Parameter(("sheet", "change_sheet")),),
        ),
        Tool(
            "record",
            ("read_recorded_versions", "inspect_version_register"),
            (
                "Read the performance's recorded version selections, including zero or multiple.",
                "Get the exact scene's version marks before choosing a branch.",
            ),
            (Parameter(("record", "register_ref")),),
        ),
        Tool(
            "map",
            ("read_branch_cue_map", "inspect_exclusive_cues"),
            (
                "List each version's exclusive cues and the shared cues, in separate sets.",
                "Read disjoint branch-only groups plus the cues that stay in both versions.",
            ),
            (Parameter(("cue_map", "map_ref")),),
        ),
        Tool(
            "board",
            ("read_active_cue_board", "inspect_live_running_list"),
            (
                "Observe actual active version and cue IDs by board ref or selection receipt.",
                "Read the independent dresser board, not the expected branch calculation.",
            ),
            (Parameter(("board", "board_ref")),),
        ),
        Tool(
            "select",
            ("select_running_list_branch", "activate_recorded_version"),
            (
                "Select the one recorded, mapped version, retaining shared cues; return receipt.",
                "Activate a valid scoped branch and leave common cues in the live list.",
            ),
            (
                Parameter(("sheet", "change_sheet")),
                Parameter(("version", "branch_name")),
            ),
        ),
    ),
    tasks=(
        Task(
            "record",
            (
                (
                    User(
                        (
                            "What version marks are recorded in {record_ref} for {show} scene {scene}?",
                            "Read just the version register {record_ref} for {show} scene {scene}; don't select anything.",
                            "For {show} scene {scene}, give me the recorded version or versions on {record_ref}.",
                        )
                    ),
                    Call("record", record="{record_ref}"),
                    Assistant(
                        ("{result.show}, scene {result.scene}: {result.versions}.",)
                    ),
                ),
            ),
            _cases("record"),
        ),
        Task(
            "map",
            (
                (
                    User(
                        (
                            "List the exclusive and shared cues on map {map_ref} for {show} scene {scene}.",
                            "Read {map_ref}, {show} scene {scene}: separate each branch's cues from the common cues.",
                            "Which cues are common and which belong to just one version in {map_ref} ({show} scene {scene})?",
                        )
                    ),
                    Call("map", save_as="cues", cue_map="{map_ref}"),
                    Assistant((_BRANCHES,)),
                ),
            ),
            _cases("map"),
        ),
        Task(
            "board",
            (
                (
                    User(
                        (
                            "What's active on board {board_ref} for {show} scene {scene}? Version and cue IDs only.",
                            "Read {board_ref} for {show} scene {scene}. I need the board as displayed, not the planned map.",
                            "Which version and cues does dresser board {board_ref} show for {show} scene {scene}?",
                        )
                    ),
                    Call("board", board="{board_ref}"),
                    Assistant(("Active {result.version}: {result.cues}.",)),
                ),
            ),
            _cases("board"),
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "At {sheet} for {show} scene {scene}, determine which cues should run from the register and map. No activation.",
                            "Preview {sheet} for {show} scene {scene}: which branch is supported, and which cues would stay? Leave the board alone.",
                            "Read the register and map on {sheet} ({show} scene {scene}) and recommend the running list, if supported; don't apply it.",
                        )
                    ),
                    _CONTEXT,
                    _RECORD_READ,
                    _MAP_READ,
                    Assistant((_STATUS,)),
                ),
            ),
            _cases("preview"),
        ),
        Task(
            "conditional_blocked",
            (
                (
                    _CONDITIONAL,
                    _CONTEXT,
                    _RECORD_READ,
                    _MAP_READ,
                    Assistant((_STATUS + " No branch selected.",)),
                ),
            ),
            _cases("blocked"),
        ),
        Task(
            "conditional_valid",
            (
                (
                    _CONDITIONAL,
                    _CONTEXT,
                    _RECORD_READ,
                    _MAP_READ,
                    Call(
                        "select",
                        save_as="selection",
                        sheet="{sheet}",
                        version="{record.versions}",
                    ),
                    Call("board", board="{selection.receipt}"),
                    Assistant(
                        (
                            "Expected {selection.version}: {expected}. Board shows {result.version}: {result.cues}; it {comparison}.",
                        )
                    ),
                ),
            ),
            _cases("valid"),
        ),
    ),
)

SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "record": (direct_case, _record),
    "map": (direct_case, _map),
    "board": (direct_case, _board),
    "select": (direct_case, _select),
}
