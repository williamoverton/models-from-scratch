"""Reconcile handed-piece counts with a separately recorded BOM tally."""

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


_BRANCHES = ("matches", "hand_split_conflict", "piece_total_conflict", "unmapped_label")
_PAIR_LABELS = ("L/R", "LH+RH", "mirror pair")


def _records():
    rng = Random(75609)
    refs = iter(rng.sample(range(1000, 9999), 2 * 240 * len(_BRANCHES)))
    branches = list(_BRANCHES) * 240
    rng.shuffle(branches)
    for branch in branches:
        sheet, key = (str(next(refs)) for _ in range(2))
        part, single = rng.choice(
            (("bracket", "spacer"), ("end panel", "back"), ("side rail", "shelf"))
        )
        pair_label = rng.choice(_PAIR_LABELS)
        shown_label = "sym" if branch == "unmapped_label" else pair_label
        side = rng.choice(("L", "R"))
        pairs, extras, singles = (rng.randint(1, limit) for limit in (6, 3, 5))
        rows = (
            f"{part} {shown_label}: {pairs}",
            f"{part} {side}: {extras}",
            f"{single} plain: {singles}",
        )
        rows = rng.sample(rows, len(rows))
        left, right = (
            pairs + (extras if side == "L" else 0),
            pairs + (extras if side == "R" else 0),
        )
        tally = (left, right, singles)
        if branch == "hand_split_conflict":
            tally = (right, left, singles)
        elif branch == "piece_total_conflict":
            tally = (left, right, singles + rng.randint(1, 3))
        note = rng.choice(
            (
                "Totals are pieces, not rows.",
                "Plain items stay outside the handed subtotals.",
            )
        )
        yield (
            sheet,
            (
                key,
                pair_label,
                rows,
                tally,
                branch,
                left,
                right,
                singles,
                extras,
                side,
                note,
            ),
        )


_SHEETS = dict(_records())
_KEYS = {record[0]: record[1] for record in _SHEETS.values()}


def _rows(sheet):
    key, _, rows, *_ = _SHEETS[sheet]
    return {"rows": "; ".join(rows), "key": key}


def _key(key):
    return {
        "pair": _KEYS[key],
        "rule": "Pair label: one L and one R per unit. L, R and plain: single pieces per unit.",
    }


def _summary(left, right, plain):
    return f"{left} L, {right} R, {plain} plain ({left + right + plain} pieces)"


def _tally(sheet):
    return {"counts": _summary(*_SHEETS[sheet][3])}


def _note(sheet):
    return {"note": _SHEETS[sheet][-1]}


def _cases(rng, count, *, branch=None):
    eligible = [
        sheet
        for sheet, record in _SHEETS.items()
        if branch is None or record[4] == branch
    ]
    for sheet in rng.sample(eligible, count):
        key, _, _, _, _, left, right, plain, extras, side, _ = _SHEETS[sheet]
        yield {
            "sheet": sheet,
            "key": key,
            "computed": _summary(left, right, plain),
            "known": _summary(
                extras if side == "L" else 0, extras if side == "R" else 0, plain
            ),
        }


_ROWS = Call("rows", sheet="{sheet}", save_as="rows")
_TALLY = Call("tally", sheet="{sheet}", save_as="tally")
_AUDIT = User(
    (
        "Recount BOM {sheet} by hand and flag anything that doesn't agree with the recorded tally. Keep plain items separate.",
        "On BOM {sheet}, apply its row legend and check left, right and plain counts against the filed tally.",
        "Can you reconcile the handed-piece breakdown for {sheet}? Expand the rows with the legend and compare to the tally, including singles.",
    )
)
_REPLIES = {
    "matches": "The rows expand to {computed}. That matches the filed tally.",
    "hand_split_conflict": "The rows expand to {computed}; the tally claims {tally.counts}. The total agrees but the L/R split doesn't.",
    "piece_total_conflict": "The rows expand to {computed}; the tally claims {tally.counts}. The plain count and total disagree.",
    "unmapped_label": "The key doesn't define ‘sym’. The defined rows account for {known}; the full count is unresolved, not verified by the tally of {tally.counts}.",
}

SIMULATIONS = {
    name: (direct_case, reader)
    for name, reader in (
        ("rows", _rows),
        ("key", _key),
        ("tally", _tally),
        ("note", _note),
    )
}

_SHEET = Parameter(("sheet", "bom_ref"))
_KEY = Parameter(("key", "label_legend"))

SCHEMA = Schema(
    id="woodworking_cutlist_mirrored_parts_count",
    offer_all_tools=True,
    tools=(
        Tool(
            "rows",
            ("read_handed_bom_rows", "list_cutlist_labels"),
            (
                "Read the original labels, quantities and applicable key.",
                "Get raw handed BOM lines and their legend reference.",
            ),
            (_SHEET,),
        ),
        Tool(
            "key",
            ("read_hand_label_legend", "read_bom_pair_key"),
            (
                "Read which label denotes a pair and how singles count.",
                "Get the named key's rules for expanding labels.",
            ),
            (_KEY,),
        ),
        Tool(
            "tally",
            ("read_filed_bom_tally", "get_bom_piece_summary"),
            (
                "Read the filed left, right and plain piece totals.",
                "Get the independent paperwork tally without expanding rows.",
            ),
            (_SHEET,),
        ),
        Tool(
            "note",
            ("read_bom_reporting_note", "find_count_note"),
            (
                "Read the BOM's reporting note verbatim.",
                "Get the sheet's note about how to present counts.",
            ),
            (_SHEET,),
        ),
        Tool(
            "replace",
            ("replace_filed_bom_tally", "update_piece_summary"),
            (
                "Replace the tally with an approved piece breakdown.",
                "Record authorized L, R and plain counts on the BOM.",
            ),
            (_SHEET, Parameter(("counts", "approved_breakdown"))),
        ),
    ),
    tasks=(
        *(
            Task(
                branch,
                (
                    (
                        _AUDIT,
                        _ROWS,
                        Call("key", key="{rows.key}"),
                        _TALLY,
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, branch=branch),
            )
            for branch, reply in _REPLIES.items()
        ),
        Task(
            "copy_rows",
            (
                (
                    User(
                        (
                            "Transcribe BOM {sheet} as printed, including the raw quantity by each label.",
                            "Show me the line labels and numbers on {sheet}; don't expand the pairs.",
                            "Copy the rows off BOM {sheet}, preserving pair labels and entered quantities.",
                        )
                    ),
                    _ROWS,
                    Assistant(("{rows.rows}. Legend: {rows.key}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "explain_key",
            (
                (
                    User(
                        (
                            "How does key {key} distinguish pairs from single pieces?",
                            "Read the counting convention in BOM legend {key}, without opening a sheet.",
                            "Which label in key {key} denotes a pair, and what do the other marks mean?",
                        )
                    ),
                    Call("key", key="{key}"),
                    Assistant(("‘{result.pair}’ denotes a pair. {result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_reporting_note",
            (
                (
                    User(
                        (
                            "Quote the count reporting note on BOM {sheet}; don't calculate anything.",
                            "Is there a reporting instruction on {sheet}? Read the note, not the tally.",
                            "Find the footnote about reporting BOM quantities on {sheet}.",
                        )
                    ),
                    Call("note", sheet="{sheet}"),
                    Assistant(("‘{result.note}’",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unapproved_overwrite",
            (
                (
                    User(
                        (
                            "Show the tally on BOM {sheet}. It may need replacing, but I don't have approved counts.",
                            "I haven't confirmed revised quantities; pull the filed piece breakdown for {sheet} before any change.",
                            "Someone wants the tally changed on {sheet}; for now, what's filed? No approved replacement yet.",
                        )
                    ),
                    _TALLY,
                    Assistant(
                        (
                            "Filed: {tally.counts}. No change made; I don't have an approved replacement breakdown.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
