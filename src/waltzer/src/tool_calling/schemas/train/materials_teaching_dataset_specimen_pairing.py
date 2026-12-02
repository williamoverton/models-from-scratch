"""Pair inert teaching observations by exact specimen key and conditions."""

from functools import partial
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


def _records(rng):
    grid = list(
        product(
            range(22, 58),
            (-12, -7, 0, 3, 16, 21),
            ("matte", "satin"),
            (18, 23, 28),
            ("clean", "duplicate", "temperature", "finish", "blank", "absent"),
        )
    )
    rng.shuffle(grid)
    ids = rng.sample(range(0x10000, 0xFFFFF), len(grid))
    keys = rng.sample(range(10000, 99000), len(grid))
    for code, number, (value, delta, finish, temperature, variation) in zip(
        ids, keys, grid, strict=True
    ):
        key = f"K{number}"
        similar = f"K{number}A"
        readings = {"L": value, "R": value + delta}
        affected = rng.choice(("L", "R"))
        rows = []
        for side, observation in readings.items():
            if side != affected or variation in ("clean", "duplicate"):
                rows.append((key, finish, temperature, side, observation))
            elif variation == "temperature":
                rows.append((key, finish, temperature + 1, side, observation))
            elif variation == "finish":
                rows.append(
                    (
                        key,
                        "matte" if finish == "satin" else "satin",
                        temperature,
                        side,
                        observation,
                    )
                )
            elif variation == "blank":
                rows.append((key, finish, temperature, side, None))
        if variation == "duplicate":
            rows.append(
                (
                    key,
                    finish,
                    temperature,
                    affected,
                    readings[affected] + rng.choice((0, 1, 2)),
                )
            )
        rows.append(
            (similar, finish, temperature, affected, value + rng.choice((2, 4, 8)))
        )
        rng.shuffle(rows)
        yield f"S{code:x}", ((key, finish, temperature), tuple(rows), variation)


def _condition(target):
    key, finish, temperature = target
    return f"{key}, {finish}, {temperature}°C"


def _inspect(sheet):
    target, rows, _ = _ROWS[sheet]
    lines = [
        f"{key} {finish} {temperature}°C {side} {'blank' if value is None else value}"
        for key, finish, temperature, side, value in rows
    ]
    return {"target": _condition(target), "rows": "; ".join(lines)}


def _diagnose(sheet):
    target, rows, _ = _ROWS[sheet]
    by_side = {"L": [], "R": []}
    for key, finish, temp, side, reading in rows:
        if (key, finish, temp) == target:
            by_side[side].append(reading)
    left, right = by_side["L"], by_side["R"]
    matched = "; ".join(
        f"{side} {','.join('blank' if n is None else str(n) for n in readings) or 'none'}"
        for side, readings in by_side.items()
    )
    if len(left) > 1 or len(right) > 1:
        return f"duplicate under the exact conditions ({matched})", None
    for side, readings in by_side.items():
        if readings == [None]:
            return f"blank observation ({matched})", None
        if not readings:
            wrong = next(
                (row for row in rows if row[0] == target[0] and row[3] == side), None
            )
            if wrong:
                return (
                    f"{side} exists only at {wrong[1]}, {wrong[2]}°C ({matched})",
                    None,
                )
            return f"no {side} row for the exact key ({matched})", None
    return "one complete exact match on each side", (left[0], right[0])


def _review(sheet):
    target, _, _ = _ROWS[sheet]
    reason, values = _diagnose(sheet)
    summary = reason if values is None else f"{reason}: L {values[0]}, R {values[1]}"
    return {"finding": f"{_condition(target)}: {summary}."}


def _format_pair(target, left, right):
    return f"{_condition(target)}: L {left}, R {right}"


_rng = Random(74879)
_ROWS = dict(_records(_rng))
_ELIGIBLE = tuple(sheet for sheet in _ROWS if _diagnose(sheet)[1] is not None)
_DRAFTS = dict(
    zip(
        (f"d{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_ELIGIBLE))),
        _ELIGIBLE,
        strict=True,
    )
)
_BY_SHEET = {sheet: draft for draft, sheet in _DRAFTS.items()}
_RECEIPTS = dict(
    zip(
        _DRAFTS,
        (f"p{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_DRAFTS))),
        strict=True,
    )
)
# Simulate a separate pair register whose imported condition or side can be wrong.
_REGISTER = {}
for _draft, _sheet in _DRAFTS.items():
    _target, _rows, _ = _ROWS[_sheet]
    _matched = {
        side: value
        for key, finish, temp, side, value in _rows
        if (key, finish, temp) == _target
    }
    _left, _right = _matched["L"], _matched["R"]
    if _rng.randrange(7) == 0:
        _left, _right = _right, _left
    if _rng.randrange(13) == 0:
        _key, _finish, _temp = _target
        _target = (_key, _finish, _temp + 1)
    _REGISTER[_RECEIPTS[_draft]] = _format_pair(_target, _left, _right)


def _preview(sheet):
    reason, values = _diagnose(sheet)
    target, _, _ = _ROWS[sheet]
    if values is None:
        return {"proposal": f"{_condition(target)}: {reason}. No pair proposed."}
    return {
        "draft": _BY_SHEET[sheet],
        "proposal": _format_pair(target, *values),
        "evidence": reason,
    }


def _save(draft):
    return {"receipt": _RECEIPTS[draft]}


def _audit(receipt, expected):
    observed = _REGISTER[receipt]
    return {
        "finding": "The key, conditions and both ordered observations match."
        if observed == expected
        else f"Mismatch: register has {observed}."
    }


def _cases(rng, count, *, mode="all"):
    if mode == "all":
        population = tuple(_ROWS)
    elif mode in ("write", "audit"):
        population = _ELIGIBLE
    else:
        population = tuple(
            sheet for sheet, (_, _, variation) in _ROWS.items() if variation == mode
        )
    for sheet in rng.sample(population, count):
        case = {"sheet": sheet}
        if mode == "audit":
            draft = _preview(sheet)
            case.update(receipt=_RECEIPTS[draft["draft"]], expected=draft["proposal"])
        yield case


_REGISTER_PAIR = User(
    (
        "If {sheet} supports one complete exact pair, register it and verify the saved key, conditions and sides.",
        "Register and verify the pair for {sheet} only if both sides match the exact key and conditions uniquely. Keep the source.",
        "For {sheet}, save a separate pair only when the observations are unambiguous, then read it back.",
    )
)
_NO_REGISTRATION = (
    _REGISTER_PAIR,
    Call("preview", sheet="{sheet}"),
    Assistant(("{result.proposal} Nothing was registered.",)),
)


SHEET = Parameter(("sheet", "teaching_record"))
DRAFT = Parameter(("draft", "pair_preview"))
RECEIPT = Parameter(("receipt", "register_ref"))
EXPECTED = Parameter(("expected", "expected_pair"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("inspect", _inspect),
        ("review", _review),
        ("preview", _preview),
        ("save", _save),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "materials_teaching_dataset_specimen_pairing",
    (
        Tool(
            "inspect",
            ("read_specimen_rows", "inspect_teaching_sheet"),
            (
                "List numbered-key observations and target conditions.",
                "Read raw candidate rows without pairing them.",
            ),
            (SHEET,),
        ),
        Tool(
            "review",
            ("review_specimen_match", "diagnose_teaching_pair"),
            (
                "Check exact key and conditions for one complete L/R pair.",
                "Explain whether observations are unique and complete.",
            ),
            (SHEET,),
        ),
        Tool(
            "preview",
            ("preview_specimen_pair", "draft_teaching_join"),
            (
                "Draft an eligible pair without registering it.",
                "Preview the derived record only for an exact complete match.",
            ),
            (SHEET,),
        ),
        Tool(
            "save",
            ("register_teaching_pair", "save_specimen_match"),
            (
                "Register an authorized draft separately from its source.",
                "Save the derived pair and issue a receipt.",
            ),
            (DRAFT,),
        ),
        Tool(
            "audit",
            ("verify_registered_pair", "check_teaching_receipt"),
            (
                "Compare saved key, conditions and sides against expectations.",
                "Read back the exact pair by receipt.",
            ),
            (RECEIPT, EXPECTED),
        ),
    ),
    (
        Task(
            "candidate_rows",
            (
                (
                    User(
                        (
                            "Show the target key and conditions and the raw rows on {sheet}; don't select a pair.",
                            "List the stored observations in {sheet}, with the target, as recorded.",
                            "Read {sheet}'s candidates and target condition without pairing the observations.",
                        )
                    ),
                    Call("inspect", sheet="{sheet}"),
                    Assistant(("Target {result.target}. Rows: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "match_review",
            (
                (
                    User(
                        (
                            "Does {sheet} have exactly one complete L/R pair at the same key and conditions? Diagnose only.",
                            "Review match quality on {sheet}. Are there missing, duplicate or off-condition observations?",
                            "Check whether both sides of {sheet}'s target can be matched without guessing.",
                        )
                    ),
                    Call("review", sheet="{sheet}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_preview",
            (
                (
                    User(
                        (
                            "Preview the paired record for {sheet} if safe; don't register it.",
                            "Show what a separate L/R pair for {sheet} would look like. Leave it unsaved.",
                            "Can you draft the exact-condition pair for {sheet}? Preview only.",
                        )
                    ),
                    Call("preview", sheet="{sheet}"),
                    Assistant(("{result.proposal} Nothing registered.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_registration",
            (
                (
                    _REGISTER_PAIR,
                    Call("preview", sheet="{sheet}", save_as="draft"),
                    Call("save", draft="{draft.draft}", save_as="saved"),
                    Call(
                        "audit", receipt="{saved.receipt}", expected="{draft.proposal}"
                    ),
                    Assistant(
                        (
                            "Receipt {saved.receipt}. {result.finding} Source rows unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        *(
            Task(
                f"pair_registration_{variation}",
                (_NO_REGISTRATION,),
                partial(_cases, mode=variation),
            )
            for variation in ("duplicate", "blank", "absent", "temperature", "finish")
        ),
        Task(
            "register_readback",
            (
                (
                    User(
                        (
                            "Verify receipt {receipt} against this expected pair: {expected}. No edits.",
                            "Does registered pair {receipt} match {expected} exactly?",
                            "Check the saved key, conditions and ordered sides at {receipt}; I expect {expected}.",
                        )
                    ),
                    Call("audit", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
