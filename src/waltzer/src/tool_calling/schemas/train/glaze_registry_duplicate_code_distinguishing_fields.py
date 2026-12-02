"""Find minimum metadata keys for fictional specimen records sharing a code."""

from functools import partial
from itertools import combinations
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

_FIELDS = ("drawer", "mark", "series")
_VALUES = (("ash", "elm", "oak"), ("arc", "dot", "bar"), ("dawn", "tide", "mist"))
_SHAPES = (
    ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    ((0, 0, 0), (1, 1, 0), (1, 0, 1)),
    ((0, 0, 0), (0, 0, 0), (1, 1, 0)),
    ((0, 0, 0), (1, 0, 0), (2, 0, 0)),
)


def _tables():
    rng = Random(14937)
    codes = rng.sample(range(1000, 9999), 800)
    slips = rng.sample(range(1000, 9999), 800)
    for i, (code, slip) in enumerate(zip(codes, slips)):
        batch = i % 4
        shape = _SHAPES[rng.choice((0, 3)) if batch in (0, 3) else batch]
        order = rng.sample(range(3), 3)
        vocab = [rng.sample(values, 3) for values in _VALUES]

        def capture(pattern, columns):
            rows = [
                tuple(vocab[j][row[column]] for j, column in enumerate(columns))
                for row in pattern
            ]
            return tuple(rng.sample(rows, len(rows)))

        registry = capture(shape, order)
        # The independent shelf transcription sometimes groups the specimens differently.
        shelf = capture(_SHAPES[1] if batch == 3 else shape, order)
        old = rng.choice(_FIELDS)
        records = tuple(f"R{n}" for n in rng.sample(range(10, 100), len(registry)))
        yield f"G{code}", (f"S{slip}", registry, shelf, old, records)


_RECORDS = dict(_tables())
_SHELF = {slip: shelf for slip, _, shelf, _, _ in _RECORDS.values()}


def _minimum(rows):
    for width in range(1, len(_FIELDS) + 1):
        keys = [
            "+".join(_FIELDS[i] for i in fields)
            for fields in combinations(range(len(_FIELDS)), width)
            if len({tuple(row[i] for i in fields) for row in rows}) == len(rows)
        ]
        if keys:
            return keys
    return []


def _describe(keys):
    return "; ".join(keys) if keys else "none (identical metadata rows)"


def _rows(code):
    _, rows, _, _, records = _RECORDS[code]
    return {"columns": list(_FIELDS), "rows": dict(zip(records, rows))}


def _keys(code):
    slip, rows, _, _, records = _RECORDS[code]
    keys = _minimum(rows)
    if keys:
        minimum = _describe(keys)
    else:
        pairs = [
            f"{records[a]}/{records[b]}"
            for a, b in combinations(range(len(rows)), 2)
            if rows[a] == rows[b]
        ]
        minimum = "none; identical records: " + ", ".join(pairs)
    return {"minimum": minimum, "shelf_slip": slip}


def _shelf(slip):
    return {"minimum": _describe(_minimum(_SHELF[slip]))}


def _record(code, fields):
    submitted = fields.split("+")
    names = set(submitted)
    if len(names) != len(submitted) or not names.issubset(_FIELDS):
        return {"status": "not recorded"}
    canonical = "+".join(name for name in _FIELDS if name in names)
    _, rows, shelf, _, _ = _RECORDS[code]
    if _minimum(rows) != [canonical] or _minimum(shelf) != [canonical]:
        return {"status": "not recorded"}
    return {"status": "recorded"}


def _history(code):
    return {"former_index": _RECORDS[code][3], "status": "retired"}


def _cases(rng, count, *, outcome=None):
    pool = []
    for code, (slip, rows, shelf, _, _) in _RECORDS.items():
        primary, independent = _minimum(rows), _minimum(shelf)
        branch = (
            "tie"
            if len(primary) > 1
            else "identical"
            if not primary
            else ("agrees" if primary == independent else "differs")
        )
        if outcome is None or branch == outcome:
            pool.append({"code": code, "slip": slip})
    return rng.sample(pool, count)


CODE = Parameter(("code", "label_code"))
SLIP = Parameter(("slip", "shelf_ref"))
KEYS = Call("keys", code="{code}", save_as="keys")
CONFIRM = User(
    (
        "For {code}, record a field set only if it's the sole smallest key in the registry and on the shelf slip.",
        "Index {code} by its minimum distinguishing fields only if one set wins and the shelf slip independently confirms it.",
        "Please save the unique shortest key for {code} if the shelf copy finds the same sole key; otherwise leave it alone.",
    )
)

SIMULATIONS = {
    "rows": (direct_case, _rows),
    "keys": (direct_case, _keys),
    "shelf": (direct_case, _shelf),
    "record": (direct_case, _record),
    "history": (direct_case, _history),
}

SCHEMA = Schema(
    "glaze_registry_duplicate_code_distinguishing_fields",
    (
        Tool(
            "rows",
            ("code_rows", "list_specimens"),
            ("List specimen metadata by code.", "Show rows behind a reused code."),
            (CODE,),
        ),
        Tool(
            "keys",
            ("minimum_keys", "find_code_keys"),
            (
                "Find all smallest registry keys and shelf ref.",
                "Compute minimum distinguishing fields and link shelf slip.",
            ),
            (CODE,),
        ),
        Tool(
            "shelf",
            ("read_shelf_keys", "inspect_shelf_slip"),
            (
                "Read keys from an independent shelf transcription.",
                "Find minimum keys on a shelf slip.",
            ),
            (SLIP,),
        ),
        Tool(
            "record",
            ("save_code_key", "file_distinguishing_fields"),
            (
                "Record a verified sole minimum key; join fields with +.",
                "Save confirmed minimum field set as a + list.",
            ),
            (CODE, Parameter(("fields", "key_set"))),
        ),
        Tool(
            "history",
            ("code_key_history", "retired_index"),
            ("Read the former code index.", "Show retired field choices by code."),
            (CODE,),
        ),
    ),
    (
        Task(
            "view_raw",
            (
                (
                    User(
                        (
                            "List the raw specimen rows for {code}; I want to compare them myself.",
                            "What are the original metadata values behind {code}?",
                            "Show each registry row bearing {code}, not a suggested key.",
                        )
                    ),
                    Call("rows", code="{code}"),
                    Assistant(
                        (
                            "For {code}, the columns are {result.columns} and the rows are {result.rows}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "find_minimum",
            (
                (
                    User(
                        (
                            "Which smallest field sets distinguish every entry under {code}? Include ties.",
                            "For {code}, list all minimum keys, or say if some rows can't be told apart.",
                            "Which metadata alone separates the rows with code {code}? Report every shortest choice.",
                        )
                    ),
                    KEYS,
                    Assistant(
                        (
                            "Minimum field sets for {code}: {keys.minimum}. Nothing was recorded.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_shelf",
            (
                (
                    User(
                        (
                            "Read shelf slip {slip}. Which minimum keys does that transcription support?",
                            "What does the independent shelf copy {slip} list for distinguishing fields?",
                            "Check {slip} for shortest keys on the shelf side only.",
                        )
                    ),
                    Call("shelf", slip="{slip}"),
                    Assistant(("Shelf minimum: {result.minimum}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_retired",
            (
                (
                    User(
                        (
                            "Which field used to index {code}, before it was retired?",
                            "For {code}, pull the old index from history rather than calculating a new one.",
                            "What does the archived index for {code} say?",
                        )
                    ),
                    Call("history", code="{code}"),
                    Assistant(
                        ("The former index was {result.former_index}; it is retired.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_confirmed",
            (
                (
                    CONFIRM,
                    KEYS,
                    Call("shelf", slip="{keys.shelf_slip}", save_as="check"),
                    Call("record", code="{code}", fields="{keys.minimum}"),
                    Assistant(
                        (
                            "Both sources found {keys.minimum} as the sole minimum. It was {result.status} for {code}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="agrees"),
        ),
        Task(
            "hold_disagreement",
            (
                (
                    CONFIRM,
                    KEYS,
                    Call("shelf", slip="{keys.shelf_slip}", save_as="check"),
                    Assistant(
                        (
                            "I left {code} alone. Registry: {keys.minimum}; shelf: {check.minimum}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="differs"),
        ),
        Task(
            "hold_tie",
            (
                (
                    CONFIRM,
                    KEYS,
                    Assistant(
                        (
                            "I didn't record a key: {keys.minimum} are tied for smallest.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="tie"),
        ),
        Task(
            "hold_identical",
            (
                (
                    CONFIRM,
                    KEYS,
                    Assistant(("Nothing was saved. Minimum key: {keys.minimum}.",)),
                ),
            ),
            partial(_cases, outcome="identical"),
        ),
    ),
    offer_all_tools=True,
)
