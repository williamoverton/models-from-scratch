"""Compare preimages of rounded readings, including exact midpoint membership."""

from decimal import Decimal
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

_RULES = ("even", "upper", "lower")


def _bounds(center, step, rule):
    half = Decimal(step) / 2
    closed = (center // step) % 2 == 0
    left, right = {
        "even": (closed, closed),
        "upper": (True, False),
        "lower": (False, True),
    }[rule]
    return center - half, center + half, left, right


def _label(low, high, left, right):
    return f"{'[' if left else '('}{low},{high}{']' if right else ')'}"


def _common(a, b):
    low, high = max(a[0], b[0]), min(a[1], b[1])

    def includes(interval, point):
        start, end, left, right = interval
        return (start < point or (start == point and left)) and (
            point < end or (point == end and right)
        )

    left = includes(a, low) and includes(b, low)
    right = includes(a, high) and includes(b, high)
    if low > high or (low == high and not left):
        return "none"
    return _label(low, high, left, right)


def _records(rng):
    rows = [
        (index * step, step, first, (index + shift) * step, step, second)
        for index, step, shift, first, second in product(
            range(-25, 26), range(2, 8), range(-3, 4), _RULES, _RULES
        )
    ]
    # Mixed steps allow positive-width intersections with different centers.
    rows.extend(
        (index * 2 * step, 2 * step, first, (2 * index + shift) * step, step, second)
        for index, step, shift, first, second in product(
            range(-13, 14), range(2, 6), (-2, -1, 1, 2), _RULES, _RULES
        )
    )
    rng.shuffle(rows)
    return dict(
        zip(
            (f"Q{code:x}" for code in rng.sample(range(0x10000, 0xFFFFF), len(rows))),
            rows,
            strict=True,
        )
    )


_rng = Random(20319)
_ROWS = _records(_rng)


def _read(pair):
    a, step_a, rule_a, b, step_b, rule_b = _ROWS[pair]
    return {
        "readings": f"A {a}, step {step_a}, ties {rule_a}; B {b}, step {step_b}, ties {rule_b} (µm)"
    }


def _compare(pair):
    values = _ROWS[pair]
    a, b = _bounds(*values[:3]), _bounds(*values[3:])
    common = _common(a, b)
    if a == b:
        relation = "identical preimages, not proof of equal unrounded values"
    elif common == "none":
        relation = (
            "excluded midpoint contact"
            if max(a[0], b[0]) == min(a[1], b[1])
            else "separated"
        )
    elif max(a[0], b[0]) == min(a[1], b[1]):
        relation = "one shared midpoint, not equal preimages"
    else:
        relation = "overlap of positive width, not equal preimages"
    return {
        "intervals": f"A {_label(*a)}, B {_label(*b)} µm",
        "common": common,
        "relation": relation,
    }


_ELIGIBLE = tuple(pair for pair in _ROWS if _compare(pair)["common"] != "none")
_PREVIEWS = dict(
    zip(
        (f"p{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_ELIGIBLE))),
        _ELIGIBLE,
        strict=True,
    )
)
_BY_PAIR = {pair: preview for preview, pair in _PREVIEWS.items()}
_RECEIPTS = dict(
    zip(
        _PREVIEWS,
        (f"r{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_ELIGIBLE))),
        strict=True,
    )
)
# Offline archive observations can disagree with the preview (for instance, dropped endpoint flags).
_ARCHIVE = {}
for _preview_id, _pair in _PREVIEWS.items():
    _common_text = _compare(_pair)["common"]
    _observed = f"[{_common_text[1:-1]}]" if _rng.randrange(5) == 0 else _common_text
    if _rng.randrange(13) == 0:
        _observed = "none"
    _ARCHIVE[_RECEIPTS[_preview_id]] = _observed


def _preview(pair):
    result = _compare(pair)
    common = result["common"]
    if pair not in _BY_PAIR:
        return {
            "common": common,
            "note": f"{result['intervals']}; {result['relation']}. No overlap note is eligible.",
        }
    return {
        "preview": _BY_PAIR[pair],
        "common": common,
        "note": f"{result['intervals']}; {result['relation']}.",
    }


def _save(preview):
    return {"receipt": _RECEIPTS[preview]}


def _audit(receipt, expected):
    observed = _ARCHIVE[receipt]
    message = (
        f"Archive matches {expected} µm."
        if observed == expected
        else f"Expected {expected} µm; archive shows {observed}."
    )
    return {"finding": message}


def _cases(rng, count, *, mode="pair"):
    if mode == "pair":
        population = tuple(_ROWS)
    elif mode in ("separated", "excluded midpoint contact"):
        population = tuple(pair for pair in _ROWS if _compare(pair)["relation"] == mode)
    else:
        population = _ELIGIBLE
    if mode == "audit":
        population = tuple(
            {_compare(pair)["common"]: pair for pair in population}.values()
        )
    for pair in rng.sample(population, count):
        case = {"pair": pair}
        if mode == "audit":
            case.update(
                receipt=_RECEIPTS[_BY_PAIR[pair]], expected=_compare(pair)["common"]
            )
        yield case


_FILE_NOTE = User(
    (
        "For {pair}, if the intervals share any included values, file a separate overlap note and verify its endpoints.",
        "Archive an overlap note for {pair} only if the intersection is nonempty. Read it back against the draft.",
        "If {pair} has a common interval, save and verify that note. Leave the readings alone.",
    )
)
_NO_OVERLAP_NOTE = (
    _FILE_NOTE,
    Call("preview", pair="{pair}"),
    Assistant(("{result.note} The intersection is empty; nothing was filed.",)),
)


PAIR = Parameter(("pair", "readings_ref"))
PREVIEW = Parameter(("preview", "note_draft"))
RECEIPT = Parameter(("receipt", "archive_ref"))
EXPECTED = Parameter(("expected", "expected_interval"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("read", _read),
        ("compare", _compare),
        ("preview", _preview),
        ("save", _save),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "metrology_dataset_rounding_interval_overlap",
    (
        Tool(
            "read",
            ("read_rounding_inputs", "get_quantization_settings"),
            (
                "Get displayed readings, steps and tie rules.",
                "Inspect rounding inputs without comparing.",
            ),
            (PAIR,),
        ),
        Tool(
            "compare",
            ("compare_preimages", "intersect_reading_intervals"),
            (
                "Compare exact intervals and their endpoint membership.",
                "Find common values under both tie rules.",
            ),
            (PAIR,),
        ),
        Tool(
            "preview",
            ("preview_overlap_note", "draft_interval_annotation"),
            (
                "Preview an overlap note only for nonempty intersections.",
                "Draft a derived note; never edit original readings.",
            ),
            (PAIR,),
        ),
        Tool(
            "save",
            ("save_overlap_note", "file_interval_annotation"),
            (
                "File an eligible preview as a separate archive note.",
                "Save an authorized draft and get a receipt.",
            ),
            (PREVIEW,),
        ),
        Tool(
            "audit",
            ("verify_overlap_archive", "check_interval_receipt"),
            (
                "Compare the archived interval with an expected interval.",
                "Read back exact endpoint flags by receipt.",
            ),
            (RECEIPT, EXPECTED),
        ),
    ),
    (
        Task(
            "rounding_inputs",
            (
                (
                    User(
                        (
                            "For {pair}, show the reported readings, step sizes and tie rules only.",
                            "What quantizer settings were used for {pair}? No interval calculation.",
                            "Read the two source values and their rounding settings in {pair}.",
                        )
                    ),
                    Call("read", pair="{pair}"),
                    Assistant(("{result.readings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "intersection",
            (
                (
                    User(
                        (
                            "Compare possible unrounded values for {pair}; take the endpoint tie rules literally.",
                            "Do the rounding intervals in {pair} overlap, touch at an excluded endpoint, or stay apart?",
                            "Find the exact common interval for {pair}. Don't treat overlap as equality.",
                        )
                    ),
                    Call("compare", pair="{pair}"),
                    Assistant(
                        (
                            "{result.intervals}; common: {result.common}. Result: {result.relation}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "note_preview",
            (
                (
                    User(
                        (
                            "Show what an overlap note for {pair} would say, without filing it.",
                            "Preview the archive annotation for {pair}, if one is eligible. Keep it unsaved.",
                            "Can you draft an overlap note on {pair}? Leave it at the preview.",
                        )
                    ),
                    Call("preview", pair="{pair}"),
                    Assistant(
                        (
                            "{result.note} Common interval: {result.common}. Nothing was saved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "archive_note",
            (
                (
                    _FILE_NOTE,
                    Call("preview", pair="{pair}", save_as="draft"),
                    Call("save", preview="{draft.preview}", save_as="saved"),
                    Call("audit", receipt="{saved.receipt}", expected="{draft.common}"),
                    Assistant(("Receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task(
            "archive_note_separated",
            (_NO_OVERLAP_NOTE,),
            partial(_cases, mode="separated"),
        ),
        Task(
            "archive_note_excluded_midpoint",
            (_NO_OVERLAP_NOTE,),
            partial(_cases, mode="excluded midpoint contact"),
        ),
        Task(
            "archive_readback",
            (
                (
                    User(
                        (
                            "Check receipt {receipt}: the common interval should be {expected} µm. Don't change it.",
                            "Does note {receipt} record {expected} µm exactly, brackets included?",
                            "Verify {expected} µm against archived note {receipt}, read only.",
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
