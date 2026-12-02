"""Resolve detached quantity cells using an explicit local layout convention."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Cell:
    amount: str
    glyph: str
    above: str
    below: str
    directions: tuple[str, ...]
    receipt: str

    @property
    def source(self):
        return f"{self.amount} [{self.glyph}] between {self.above} and {self.below}"


def _fixtures():
    rng = Random(57314)
    cells, index = {}, {}
    pairs = (
        ("oats", "barley"),
        ("cloves", "mace"),
        ("raisins", "currants"),
        ("honey", "molasses"),
        ("cream", "milk"),
        ("butter", "lard"),
        ("almonds", "walnuts"),
        ("thyme", "sage"),
    )
    amounts = (
        "1 oz",
        "2 oz",
        "3 oz",
        "4 oz",
        "1/2 lb",
        "1 lb",
        "1 spoon",
        "2 spoons",
        "3 spoons",
    )
    for pair, amount, glyph in product(
        pairs, amounts, ("dot", "fork", "hook", "tick", "cross")
    ):
        for state in ("verified", "mismatch", "blocked"):
            cell, receipt = (f"{rng.getrandbits(48):012x}" for _ in range(2))
            upper = rng.randint(4, 22)
            above, below = (
                f"L{upper + i} {item}" for i, item in enumerate(rng.sample(pair, 2))
            )
            direction = rng.choice(("above", "below"))
            rules = (direction,)
            if state == "blocked":
                rules = rng.choice(((), ("above", "below"), ("below", "above")))
            row = _Cell(amount, glyph, above, below, rules, receipt)
            cells[cell] = row
            if len(rules) == 1:
                observed_direction = (
                    direction
                    if state == "verified"
                    else ("below" if direction == "above" else "above")
                )
                index[receipt] = {
                    "cell": cell,
                    "source": row.source,
                    "line": getattr(row, observed_direction),
                }
    return cells, index


_CELLS, _INDEX = _fixtures()


def _read_crop(cell):
    return {"crop": _CELLS[cell].source}


def _read_rule(cell):
    row = _CELLS[cell]
    notes = "; ".join(f"{row.glyph} attaches to row {side}" for side in row.directions)
    return {"crop": row.source, "notes": notes or "No leaf rule for this mark."}


def _assess(cell):
    row = _CELLS[cell]
    result = {"crop": row.source}
    if not row.directions:
        return result | {"reason": f"No local convention covers the {row.glyph}."}
    if len(set(row.directions)) != 1:
        return result | {
            "reason": f"Two applicable notes disagree on which row the {row.glyph} carries to."
        }
    direction = row.directions[0]
    line = getattr(row, direction)
    return result | {
        "line": line,
        "reason": f"The local {row.glyph} rule points {direction}, to {line}.",
    }


def _attach(cell, line):
    if _assess(cell).get("line") != line:
        raise ValueError("Attachment not supported by the layout convention")
    return {"receipt": _CELLS[cell].receipt}


def _read_link(receipt):
    return _INDEX[receipt]


def _cases(rng, count, intent):
    pool = {}
    cells = list(_CELLS.items())
    rng.shuffle(cells)
    for cell, row in cells:
        assessed = _assess(cell)
        observed = _INDEX.get(row.receipt)
        if intent in ("crop", "rule", "assess"):
            case = {"cell": cell}
        elif intent == "receipt" and observed is not None:
            case = {"receipt": row.receipt}
        elif intent == "blocked" and "line" not in assessed:
            case = {"cell": cell}
        elif observed is not None and intent == (
            "verified" if assessed["line"] == observed["line"] else "mismatch"
        ):
            case = {"cell": cell}
        else:
            continue
        key = (
            row.amount,
            row.glyph,
            frozenset(line.split(" ", 1)[1] for line in (row.above, row.below)),
        )
        pool.setdefault(key, case)
    yield from rng.sample(tuple(pool.values()), count)


_REQUEST = User(
    (
        "Attach quantity cell {cell} in the index only if its local layout rule picks one ingredient row. Verify the link; leave the scan transcription alone.",
        "Can {cell} be assigned by an explicit convention on this leaf? If so, file and verify that attachment. Don't guess or edit the source.",
        "For {cell}, add an index link only when the carryover convention resolves the row. Check the saved link without changing the transcription.",
    )
)
_ASSESS = Call("assess", cell="{cell}", save_as="evidence")
_ATTACH = Call("attach", cell="{cell}", line="{evidence.line}", save_as="write")
_VERIFY = Call("receipt", receipt="{write.receipt}", save_as="index")
_CELL = Parameter(("cell", "quantity_entry"))

SCHEMA = Schema(
    "recipe_manuscript_ingredient_column_carryover",
    (
        Tool(
            "crop",
            ("read_quantity_crop", "inspect_ingredient_rows"),
            (
                "Read amount, mark and nearby rows without attaching them.",
                "Return the detached quantity crop transcription.",
            ),
            (_CELL,),
        ),
        Tool(
            "rule",
            ("read_carryover_convention", "get_leaf_layout_notes"),
            (
                "Read the actual local rules for the quantity mark.",
                "List the leaf notes on the mark without deciding the link.",
            ),
            (_CELL,),
        ),
        Tool(
            "assess",
            ("assess_quantity_attachment", "resolve_carryover_row"),
            (
                "Find the exact row if an explicit layout convention resolves the cell.",
                "Assess the mark against applicable local rules, not proximity.",
            ),
            (_CELL,),
        ),
        Tool(
            "attach",
            ("save_quantity_link", "index_carryover_attachment"),
            (
                "Store the supported quantity-to-row link only.",
                "Write an attachment in the index and return a receipt.",
            ),
            (_CELL, Parameter(("line", "ingredient_row"))),
        ),
        Tool(
            "receipt",
            ("read_attachment_receipt", "get_quantity_index_entry"),
            (
                "Read the observed ingredient link independently by receipt.",
                "Return the stored quantity attachment record.",
            ),
            (Parameter(("receipt", "link_ticket")),),
        ),
    ),
    (
        Task(
            "read-crop",
            (
                (
                    User(
                        (
                            "Transcribe the nearby rows and loose quantity in crop {cell}, without deciding where it belongs.",
                            "What's visible in the crop around {cell}? Include the mark and both rows.",
                            "Show the literal crop for {cell}: amount, mark and adjacent text only.",
                        )
                    ),
                    Call("crop", cell="{cell}"),
                    Assistant(("{result.crop}.",)),
                ),
            ),
            partial(_cases, intent="crop"),
        ),
        Task(
            "read-rule",
            (
                (
                    User(
                        (
                            "List the leaf's written rules for the mark at {cell}; don't link the quantity.",
                            "What do the layout notes specify for {cell}? Give the notes as filed, not an adjudication.",
                            "Which carryover instructions are actually recorded for the mark in {cell}? Just read the notes.",
                        )
                    ),
                    Call("rule", cell="{cell}"),
                    Assistant(("{result.crop}. Notes: {result.notes}",)),
                ),
            ),
            partial(_cases, intent="rule"),
        ),
        Task(
            "assess-only",
            (
                (
                    User(
                        (
                            "Does a documented layout rule settle which row {cell} goes with? Read only.",
                            "For {cell}, assess whether the leaf convention resolves the loose amount; don't save a link.",
                            "Evaluate attachment evidence for {cell} and tell me the reason without writing anything.",
                        )
                    ),
                    _ASSESS,
                    Assistant(("{evidence.crop}. {evidence.reason}",)),
                ),
            ),
            partial(_cases, intent="assess"),
        ),
        Task(
            "read-link",
            (
                (
                    User(
                        (
                            "Which ingredient row is actually stored under attachment receipt {receipt}?",
                            "Read back {receipt} from the quantity index, including the source crop.",
                            "Look up link receipt {receipt} and show the recorded row.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(("{result.source}. Indexed row: {result.line}.",)),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "unresolved-layout",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    Assistant(
                        ("{evidence.crop}. {evidence.reason} I left it unattached.",)
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "link-confirmed",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _ATTACH,
                    _VERIFY,
                    Assistant(("{evidence.reason} The index confirms {index.line}.",)),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "link-disagreement",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _ATTACH,
                    _VERIFY,
                    Assistant(
                        (
                            "{evidence.reason} Expected {evidence.line}, but the index shows {index.line}; the link isn't verified.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "crop": (direct_case, _read_crop),
    "rule": (direct_case, _read_rule),
    "assess": (direct_case, _assess),
    "attach": (direct_case, _attach),
    "receipt": (direct_case, _read_link),
}
