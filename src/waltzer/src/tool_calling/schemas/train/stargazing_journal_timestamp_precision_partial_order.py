"""Order journal frames only when all dates allowed by their precision agree."""

from calendar import monthrange
from datetime import date, timedelta
from functools import partial
from itertools import combinations, permutations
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


_RULE = "Closed calendar-day bounds; before only if earlier latest < later earliest."
_FRAMES = ("A", "B", "C")


def _day_bounds(stamp):
    parts = tuple(map(int, stamp.split("-")))
    if len(parts) == 1:
        return date(parts[0], 1, 1), date(parts[0], 12, 31)
    if len(parts) == 2:
        year, month = parts
        return date(year, month, 1), date(year, month, monthrange(year, month)[1])
    return (date(*parts),) * 2


def _edge(stamps, left, right):
    a, b = _day_bounds(stamps[left]), _day_bounds(stamps[right])
    if a[1] < b[0]:
        return f"{left} < {right}"
    if b[1] < a[0]:
        return f"{right} < {left}"
    return None


_rng = Random(975030)
_KEYS = iter(_rng.sample(range(0x10000, 0xFFFFFF), 6000))
_ROWS = {}
_DRAFTS = {}
_WRITES = {}
_ARCHIVE = {}
_ORDERED = []
_INCOMPARABLE = []
for _i in range(600):
    _journal = f"{next(_KEYS):x}"
    _year = _rng.randrange(1970, 2070)
    _month = _rng.randrange(1, 13)
    _first = date(_year, _month, 1)
    _last = date(_year, _month, monthrange(_year, _month)[1])
    _inside = _rng.choice(
        (_first, _last, _first + timedelta(days=_rng.randrange(1, 27)))
    )
    _outside = _rng.choice(
        (
            _first - timedelta(days=_rng.randrange(1, 21)),
            _last + timedelta(days=_rng.randrange(1, 21)),
        )
    )
    _stamps = [f"{_year}-{_month:02}", _inside.isoformat(), _outside.isoformat()]
    if _i % 4 == 0:
        _stamps[0] = str(_year)
    elif _i % 4 == 1:
        _stamps[2] = _outside.isoformat()[:7]
    _rng.shuffle(_stamps)
    _row = dict(zip(_FRAMES, _stamps, strict=True))
    _ROWS[_journal] = _row
    for _left, _right in permutations(_FRAMES, 2):
        _key = (_journal, _left, _right)
        if (_order := _edge(_row, _left, _right)) is None:
            _INCOMPARABLE.append(_key)
            continue
        _ORDERED.append(_key)
        _draft, _receipt = (f"{next(_KEYS):x}" for _ in range(2))
        _DRAFTS[_key] = _draft
        _WRITES[_draft] = _receipt
        _ARCHIVE[_receipt] = (
            " < ".join(reversed(_order.split(" < ")))
            if _rng.randrange(4) == 0
            else _order
        )


def _source(journal):
    return {
        "dates": "; ".join(
            f"{frame} {stamp}" for frame, stamp in _ROWS[journal].items()
        ),
        "rule": _RULE,
    }


def _graph(journal):
    stamps = _ROWS[journal]
    ordered, incomparable = [], []
    for left, right in combinations(_FRAMES, 2):
        if order := _edge(stamps, left, right):
            ordered.append(order)
        else:
            incomparable.append(f"{left}/{right}")
    return {
        "edges": ", ".join(ordered) or "none",
        "incomparable": ", ".join(incomparable) or "none",
        "rule": _RULE,
    }


def _pair(journal, left, right):
    stamps = _ROWS[journal]
    a, b = _day_bounds(stamps[left]), _day_bounds(stamps[right])
    ranges = f"{left} [{a[0]},{a[1]}]; {right} [{b[0]},{b[1]}]"
    if order := _edge(stamps, left, right):
        return {
            "ranges": ranges,
            "relation": order,
            "draft": _DRAFTS[journal, left, right],
        }
    return {
        "ranges": ranges,
        "relation": "incomparable (a shared date prevents strict order)",
    }


def _file(draft):
    return {"receipt": _WRITES[draft]}


def _verify(receipt, expected):
    observed = _ARCHIVE[receipt]
    return {
        "finding": f"matches {observed}"
        if observed == expected
        else f"expected {expected}, found {observed}"
    }


def _cases(rng, count):
    for journal in rng.sample(tuple(_ROWS), count):
        yield {"journal": journal}


def _pair_cases(rng, count, *, mode="any"):
    population = {
        "any": _ORDERED + _INCOMPARABLE,
        "ordered": _ORDERED,
        "incomparable": _INCOMPARABLE,
    }[mode]
    for journal, left, right in rng.sample(population, count):
        yield {"journal": journal, "left": left, "right": right}


def _receipt_cases(rng, count):
    for key in rng.sample(_ORDERED, count):
        receipt = _WRITES[_DRAFTS[key]]
        yield {"receipt": receipt, "edge": _edge(_ROWS[key[0]], *key[1:])}


_FILE = User(
    (
        "In {journal}, file and verify an edge for {left} and {right} only if their dates force a strict order.",
        "If one of {left}/{right} is definitely earlier in {journal}, archive that direction and read it back.",
        "Check {journal} for strict precedence between {left} and {right}. Save and verify the edge only if justified.",
    )
)
_PAIR_CALL = Call("pair", journal="{journal}", left="{left}", right="{right}")
_JOURNAL = Parameter(("journal", "frame_group"))
SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("source", _source),
        ("graph", _graph),
        ("pair", _pair),
        ("file", _file),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "stargazing_journal_timestamp_precision_partial_order",
    (
        Tool(
            "source",
            ("read_frame_datestamps", "inspect_date_precision"),
            (
                "Read original date labels and the strict ordering rule.",
                "List source dates as recorded, without inferring chronology.",
            ),
            (_JOURNAL,),
        ),
        Tool(
            "graph",
            ("derive_partial_order", "list_entailed_edges"),
            (
                "Find every strict precedence edge and incomparable pair.",
                "Build a partial order over all journal frames.",
            ),
            (_JOURNAL,),
        ),
        Tool(
            "pair",
            ("compare_frame_dates", "bound_pair_order"),
            (
                "Compare two date intervals; draft an edge only for strict order.",
                "Get two frame bounds and their pairwise relation.",
            ),
            (
                _JOURNAL,
                Parameter(("left", "frame_one")),
                Parameter(("right", "frame_two")),
            ),
        ),
        Tool(
            "file",
            ("archive_order_edge", "file_precedence_draft"),
            (
                "Write the eligible edge draft and return a receipt.",
                "Save a derived ordering edge, not new dates.",
            ),
            (Parameter(("draft", "edge_ref")),),
        ),
        Tool(
            "verify",
            ("verify_order_edge", "readback_precedence"),
            (
                "Check the stored edge direction by receipt.",
                "Compare an archived edge to the expected direction.",
            ),
            (
                Parameter(("receipt", "archive_ref")),
                Parameter(("expected", "expected_edge")),
            ),
        ),
    ),
    (
        Task(
            "source_dates",
            (
                (
                    User(
                        (
                            "Show the original date labels and ordering rule for {journal} without sorting.",
                            "What precision was recorded in {journal}, and what's the rule for comparing it?",
                            "Get the raw datestamps and date-boundary rule for {journal}.",
                        )
                    ),
                    Call("source", journal="{journal}"),
                    Assistant(("{result.dates}. {result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "all_edges",
            (
                (
                    User(
                        (
                            "For {journal}, give every strict precedence edge and name the incomparable pairs.",
                            "Build the partial order for {journal}; do not put overlapping dates in a total order.",
                            "Which frame pairs in {journal} have a forced direction, and which don't?",
                        )
                    ),
                    Call("graph", journal="{journal}"),
                    Assistant(
                        (
                            "Strict edges: {result.edges}. Incomparable: {result.incomparable}. {result.rule}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "one_pair",
            (
                (
                    User(
                        (
                            "Compare only {left} and {right} in {journal}; show their allowed dates and direction, if any.",
                            "Are {left} and {right} strictly ordered in {journal}? Include the closed date bounds.",
                            "Check the bounds and relation for {left}/{right} in {journal}. No changes.",
                        )
                    ),
                    _PAIR_CALL,
                    Assistant(("{result.ranges}. Relation: {result.relation}.",)),
                ),
            ),
            _pair_cases,
        ),
        Task(
            "file_edge",
            (
                (
                    _FILE,
                    Call(
                        "pair",
                        journal="{journal}",
                        left="{left}",
                        right="{right}",
                        save_as="comparison",
                    ),
                    Call("file", draft="{comparison.draft}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        expected="{comparison.relation}",
                    ),
                    Assistant(("Receipt {saved.receipt}: {result.finding}.",)),
                ),
            ),
            partial(_pair_cases, mode="ordered"),
        ),
        Task(
            "no_edge_to_file",
            (
                (
                    _FILE,
                    _PAIR_CALL,
                    Assistant(
                        (
                            "{result.ranges}. The bounds share a date, so no strict edge was filed.",
                        )
                    ),
                ),
            ),
            partial(_pair_cases, mode="incomparable"),
        ),
        Task(
            "edge_readback",
            (
                (
                    User(
                        (
                            "Read receipt {receipt}; its edge should be '{edge}'.",
                            "Does stored order {receipt} match '{edge}' exactly?",
                            "Verify '{edge}' against the order receipt {receipt} without editing anything.",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{edge}"),
                    Assistant(("Archive check: {result.finding}.",)),
                ),
            ),
            _receipt_cases,
        ),
    ),
    offer_all_tools=True,
)
