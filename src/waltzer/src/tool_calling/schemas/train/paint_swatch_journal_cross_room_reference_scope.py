"""Keep current room aliases separate from dated label references."""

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

ROOMS = ("Hall", "Den", "Nook", "Gallery", "Study", "Loft", "Foyer")
ALIASES = ("Trim", "Quiet", "Field", "Edge", "Accent", "Base", "Border")
LABELS = ("Moss", "Flax", "Slate", "Clay", "Mist", "Fern", "Linen", "Pearl")


def _fixtures():
    rng = Random(6431)
    journals, notebooks, cases = {}, {}, []
    for i, number in enumerate(rng.sample(range(10_000), 780)):
        journal = f"J{number:04}"
        rooms = rng.sample(ROOMS, 2)
        alias = rng.choice(ALIASES)
        start = date(2025, 2, 1) + timedelta(days=rng.randrange(26))
        for j, room in enumerate(rooms):
            labels = rng.sample(LABELS, 4)
            targets = [
                f"{r}/{label}"
                for r, label in zip(
                    (room, rooms[1 - j], room, rooms[1 - j]), labels, strict=True
                )
            ]
            later = start + timedelta(days=rng.randrange(3, 12))
            active = later + timedelta(days=rng.randrange(4, 20))
            day = tuple(d.isoformat() for d in (start, later, active))
            refs = [f"N{rng.getrandbits(36):09x}" for _ in range(4)]
            history = [(day[0], targets[0], refs[0]), (day[1], targets[1], refs[1])]
            if (i + j) % 3 == 1:
                history.append((day[1], targets[2], refs[2]))
            current = (day[2], targets[3], refs[3])
            for stamp, target, ref in (*history, current):
                if rng.random() < 0.17:
                    continue
                observed_day = (
                    stamp
                    if rng.random() < 0.94
                    else (date.fromisoformat(stamp) + timedelta(days=1)).isoformat()
                )
                observed_target = (
                    target
                    if rng.random() < 0.78
                    else rng.choice([t for t in targets if t != target])
                )
                notebooks[ref] = observed_day, observed_target
            journals[journal, room, alias] = current, history
            when = later + timedelta(days=rng.randrange((active - later).days))
            if (i + j) % 3 == 2:
                when = start - timedelta(days=rng.randrange(1, 6))
            if (i + j) % 3 == 0:
                if rng.random() < 0.25:
                    when = start + timedelta(days=rng.randrange((later - start).days))
                elif rng.random() < 0.25:
                    when = active + timedelta(days=rng.randrange(5))
            cases.append(
                {
                    "journal": journal,
                    "room": room,
                    "alias": alias,
                    "day": when.isoformat(),
                    "ref": refs[1],
                }
            )
    return journals, notebooks, cases


JOURNALS, NOTEBOOKS, CASES = _fixtures()


def _current(journal, room, alias):
    day, target, ref = JOURNALS[journal, room, alias][0]
    return {"day": day, "target": target, "ref": ref}


def _as_of(journal, room, alias, day):
    current, history = JOURNALS[journal, room, alias]
    dated = [row for row in (*history, current) if row[0] <= day]
    if not dated:
        return {"status": "missing"}
    stamp = max(row[0] for row in dated)
    latest = [(target, ref) for entry_day, target, ref in dated if entry_day == stamp]
    if len(latest) > 1:
        return {
            "status": "tied",
            "day": stamp,
            "candidates": ", ".join(sorted(target for target, _ in latest)),
        }
    target, ref = latest[0]
    return {"status": "unique", "day": stamp, "target": target, "ref": ref}


def _notebook(ref):
    if ref not in NOTEBOOKS:
        return {"status": "snapshot absent"}
    day, target = NOTEBOOKS[ref]
    return {"status": "found", "day": day, "target": target}


def _changes(journal, room, alias):
    current, history = JOURNALS[journal, room, alias]
    return {
        "history": "; ".join(
            f"{stamp}: {target}" for stamp, target, _ in (*history, current)
        )
    }


def _namespaces(journal, alias):
    return {
        "rooms": ", ".join(
            sorted(room for j, room, a in JOURNALS if j == journal and a == alias)
        )
    }


def _reconcile(entry):
    stamp, target = entry["day"], entry["target"]
    observed = _notebook(entry["ref"])
    if observed["status"] != "found":
        return (
            f"Index: {target} on {stamp}; independent snapshot missing, so unverified."
        )
    if (observed["day"], observed["target"]) != (stamp, target):
        return f"Index: {target} on {stamp}; snapshot: {observed['target']} on {observed['day']}. Not verified."
    return f"{target} on {stamp}, confirmed by the independent snapshot."


def _cases(rng, count, *, status=None):
    def index(case):
        return _as_of(case["journal"], case["room"], case["alias"], case["day"])

    pool = (
        CASES
        if status is None
        else [case for case in CASES if index(case)["status"] == status]
    )
    for case in rng.sample(pool, count):
        entry = index(case)
        observed = _notebook(case["ref"])
        reading = (
            f"{observed['day']}: {observed['target']}."
            if observed["status"] == "found"
            else "Snapshot absent."
        )
        yield {
            **case,
            "reconciled": _reconcile(entry) if entry["status"] == "unique" else "",
            "reading": reading,
        }


J, R, A, D = (
    Parameter(names)
    for names in (
        ("journal", "file_ref"),
        ("room", "namespace"),
        ("alias", "label_alias"),
        ("day", "cutoff"),
    )
)
SCOPE = {"journal": "{journal}", "room": "{room}", "alias": "{alias}"}
HISTORY = User(
    (
        "Verify {room}'s '{alias}' in {journal} as of {day}, not its current binding. Leave records unchanged.",
        "What did '{alias}' in {journal}'s {room} point to on {day}? Check the dated evidence; don't edit it.",
        "Resolve '{alias}' under {room} in {journal} at cutoff {day}; confirm against the dated notebook if unambiguous.",
    )
)
INDEX = Call("as_of", **SCOPE, day="{day}")
SCHEMA = Schema(
    id="paint_swatch_journal_cross_room_reference_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "current",
            ("current_room_alias", "live_swatch_reference"),
            (
                "Read the active target in one room namespace.",
                "Get the current binding, not an archival one.",
            ),
            (J, R, A),
        ),
        Tool(
            "as_of",
            ("dated_alias_index", "alias_at_cutoff"),
            (
                "Find latest alias candidates on or before a cutoff.",
                "Read the as-of index, retaining ties and gaps.",
            ),
            (J, R, A, D),
        ),
        Tool(
            "notebook",
            ("read_alias_notebook", "dated_reference_snapshot"),
            (
                "Read one independently recorded notebook snapshot by ref.",
                "Get a snapshot's target and observed date.",
            ),
            (Parameter(("ref", "snapshot_key")),),
        ),
        Tool(
            "changes",
            ("room_alias_history", "list_alias_changes"),
            (
                "List every indexed binding for a room alias, including current.",
                "Read the alias timeline without a cutoff.",
            ),
            (J, R, A),
        ),
        Tool(
            "namespaces",
            ("rooms_with_alias", "find_alias_namespaces"),
            (
                "Find rooms that use the alias without resolving targets.",
                "List matching source-room namespaces.",
            ),
            (J, A),
        ),
    ),
    tasks=(
        Task(
            "active_alias",
            (
                (
                    User(
                        (
                            "Where does '{alias}' in {journal}'s {room} point now?",
                            "Show the current binding of '{alias}' under {room} in {journal}.",
                            "Read the live {room} reference '{alias}' in {journal}, not its archives.",
                        )
                    ),
                    Call("current", **SCOPE),
                    Assistant(("Current since {result.day}: {result.target}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "dated_unique",
            (
                (
                    HISTORY,
                    INDEX,
                    Call("notebook", ref="{result.ref}", save_as="note"),
                    Assistant(("{reconciled}",)),
                ),
            ),
            partial(_cases, status="unique"),
        ),
        Task(
            "dated_tie",
            (
                (
                    HISTORY,
                    INDEX,
                    Assistant(
                        (
                            "Tied at {result.day}: {result.candidates}. I can't choose a verified binding.",
                        )
                    ),
                ),
            ),
            partial(_cases, status="tied"),
        ),
        Task(
            "dated_missing",
            (
                (
                    HISTORY,
                    INDEX,
                    Assistant(
                        (
                            "No indexed binding by {day}; the current alias can't fill that gap.",
                        )
                    ),
                ),
            ),
            partial(_cases, status="missing"),
        ),
        Task(
            "timeline",
            (
                (
                    User(
                        (
                            "List the whole history of '{alias}' under {room} in {journal}, including current.",
                            "Read all dated entries for {journal} / {room} / '{alias}'.",
                            "When did '{alias}' in {room} change in {journal}? Show the full indexed timeline.",
                        )
                    ),
                    Call("changes", **SCOPE),
                    Assistant(("{result.history}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_snapshot",
            (
                (
                    User(
                        (
                            "Read the notebook snapshot {ref} exactly as recorded.",
                            "What date and target are written in notebook entry {ref}?",
                            "Check only the original notebook entry for {ref}.",
                        )
                    ),
                    Call("notebook", ref="{ref}"),
                    Assistant(("{reading}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "same_alias_rooms",
            (
                (
                    User(
                        (
                            "Which rooms use '{alias}' in {journal}? No target lookup.",
                            "List source rooms with the alias '{alias}' in {journal}.",
                            "Find namespaces for '{alias}' across {journal}; don't resolve the bindings.",
                        )
                    ),
                    Call("namespaces", journal="{journal}", alias="{alias}"),
                    Assistant(("Source rooms: {result.rooms}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
SIMULATIONS = {
    "current": (direct_case, _current),
    "as_of": (direct_case, _as_of),
    "notebook": (direct_case, _notebook),
    "changes": (direct_case, _changes),
    "namespaces": (direct_case, _namespaces),
}
