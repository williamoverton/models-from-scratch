"""Translate exact signed offsets only along a documented datum relationship."""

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


def _records(rng):
    grid = list(
        product(
            range(-64, 65),
            (2, 3),
            ("X", "Y"),
            (False, True),
            ("forward", "reverse", "missing"),
        )
    )
    rng.shuffle(grid)
    ids = rng.sample(range(0x10000, 0xFFFFF), len(grid))
    for code, (reading, places, target_axis, correct_axis, direction) in zip(
        ids, grid, strict=True
    ):
        original = f"{Decimal(reading) / 4:.{places}f}"
        measured_axis = (
            target_axis if correct_axis else ("Y" if target_axis == "X" else "X")
        )
        if direction == "missing":
            link = None
        else:
            offset = rng.choice((-1, 1)) * rng.randrange(100, 1000)
            link = ("B", "A", offset) if direction == "forward" else ("A", "B", -offset)
        yield f"D{code:x}", (original, measured_axis, target_axis, link)


def _source(record):
    original, axis, _, _ = _ROWS[record]
    return {"observation": f"{original} mm from A along +{axis}"}


def _distance(milli):
    return Decimal(milli) / 1000


def _relationship(record):
    _, _, axis, link = _ROWS[record]
    if link is None:
        return {"link": f"No established A/B origin shift on +{axis}."}
    target, base, offset = link
    return {
        "link": f"{target}'s origin is {_distance(offset):+} mm from {base}'s origin along +{axis}."
    }


def _translated(record):
    original, measured_axis, target_axis, link = _ROWS[record]
    if measured_axis != target_axis or link is None:
        return None
    target, _, offset = link
    b_relative_to_a = _distance(offset if target == "B" else -offset)
    return f"{Decimal(original) - b_relative_to_a:f}"


def _snapshot(record, converted):
    original, axis, _, _ = _ROWS[record]
    return f"A {original}; B {converted}; +{axis}; mm"


_rng = Random(92029)
_ROWS = dict(_records(_rng))
_ELIGIBLE = tuple(record for record in _ROWS if _translated(record) is not None)
_DRAFTS = dict(
    zip(
        (f"p{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_ELIGIBLE))),
        _ELIGIBLE,
        strict=True,
    )
)
_BY_RECORD = {record: draft for draft, record in _DRAFTS.items()}
_RECEIPTS = dict(
    zip(
        _DRAFTS,
        (f"r{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_DRAFTS))),
        strict=True,
    )
)
# Readback is a separate stored visual record, with faults in either value independently.
_COPIES = {}
for _draft, _record in _DRAFTS.items():
    _original, _axis, _, (_target, _base, _offset) = _ROWS[_record]
    _signed = _distance(_offset) * (-1 if _base == "A" else 1)
    _value = Decimal(_original) + (-_signed if _rng.randrange(9) == 0 else _signed)
    if _rng.randrange(11) == 0:
        _original = f"{Decimal(_original):.1f}"
    _COPIES[_RECEIPTS[_draft]] = f"A {_original}; B {_value:f}; +{_axis}; mm"


def _preview(record):
    _, measured_axis, target_axis, link = _ROWS[record]
    translated = _translated(record)
    source = _source(record)["observation"]
    relationship = _relationship(record)["link"]
    if translated is None:
        problem = (
            f"Measured axis +{measured_axis} is not target axis +{target_axis}. "
            if measured_axis != target_axis
            else ""
        )
        return {
            "evidence": f"Source: {source}. {relationship} {problem}No translation proposed."
        }
    return {
        "draft": _BY_RECORD[record],
        "expected": _snapshot(record, translated),
        "evidence": f"Source: {source}. {relationship} Proposed B reading: {translated} mm.",
    }


def _save(draft):
    return {"receipt": _RECEIPTS[draft]}


def _audit(receipt, expected):
    observed = _COPIES[receipt]
    finding = (
        "Both readings, their written precision, axis and unit match."
        if observed == expected
        else f"Mismatch: expected {expected}; found {observed}."
    )
    return {"finding": finding}


def _cases(rng, count, *, mode="all"):
    if mode in ("all", "source", "relationship"):
        population = tuple(_ROWS)
    elif mode == "missing_link":
        population = tuple(
            record for record, (_, _, _, link) in _ROWS.items() if link is None
        )
    elif mode == "wrong_axis":
        population = tuple(
            record
            for record, (_, measured_axis, target_axis, link) in _ROWS.items()
            if link is not None and measured_axis != target_axis
        )
    else:
        population = _ELIGIBLE
    if mode == "source":
        population = tuple(
            {_source(record)["observation"]: record for record in population}.values()
        )
    elif mode == "relationship":
        population = tuple(
            {
                (_source(record)["observation"], _relationship(record)["link"]): record
                for record in population
            }.values()
        )
    elif mode == "audit":
        # A relationship entered in either direction can imply the same snapshot.
        population = tuple(
            {
                _snapshot(record, _translated(record)): record for record in population
            }.values()
        )
    for record in rng.sample(population, count):
        case = {"record": record}
        if mode == "audit":
            case.update(
                receipt=_RECEIPTS[_BY_RECORD[record]],
                expected=_snapshot(record, _translated(record)),
            )
        if mode == "relationship":
            case["observation"] = _source(record)["observation"]
        yield case


_SAVE_COPY = User(
    (
        "For {record}, save and verify a separate B-datum copy if the axis and signed link support it. Preserve A exactly.",
        "If {record} can be translated to B from the documented shift, save a separate copy and check both stored values.",
        "Only with established signed evidence on the measurement axis, copy {record} to datum B and verify the readback. Keep A as written.",
    )
)
_NO_COPY = (
    _SAVE_COPY,
    Call("preview", record="{record}"),
    Assistant(("{result.evidence} No B-datum copy was saved.",)),
)


RECORD = Parameter(("record", "offset_entry"))
DRAFT = Parameter(("draft", "conversion_preview"))
RECEIPT = Parameter(("receipt", "copy_ref"))
EXPECTED = Parameter(("expected", "expected_snapshot"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("source", _source),
        ("relationship", _relationship),
        ("preview", _preview),
        ("save", _save),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "metrology_dataset_reference_datum_change",
    (
        Tool(
            "source",
            ("read_exact_offset", "get_original_measurement"),
            (
                "Get the recorded reading, precision, datum and axis.",
                "Inspect the stored offset without converting.",
            ),
            (RECORD,),
        ),
        Tool(
            "relationship",
            ("read_datum_link", "lookup_signed_origin_shift"),
            (
                "Read the signed origin relationship and its axis.",
                "Find the established A/B datum link without translating.",
            ),
            (RECORD,),
        ),
        Tool(
            "preview",
            ("preview_datum_copy", "draft_signed_translation"),
            (
                "Preview a separate translated reading only on the established axis.",
                "Check both evidence sources and propose a B-datum copy.",
            ),
            (RECORD,),
        ),
        Tool(
            "save",
            ("save_datum_copy", "store_offset_derivative"),
            (
                "Save an authorized conversion draft without editing A.",
                "Write a separate B record with the exact source reading.",
            ),
            (DRAFT,),
        ),
        Tool(
            "audit",
            ("verify_datum_copy", "check_offset_receipt"),
            (
                "Read back the saved A/B snapshot and compare it exactly.",
                "Check both readings and written precision by receipt.",
            ),
            (RECEIPT, EXPECTED),
        ),
    ),
    (
        Task(
            "source_offset",
            (
                (
                    User(
                        (
                            "Read the exact source offset and axis for {record}; no conversion.",
                            "What does the original A-datum entry {record} say, including precision?",
                            "Get the recorded measurement for {record} as written.",
                        )
                    ),
                    Call("source", record="{record}"),
                    Assistant(("{result.observation}.",)),
                ),
            ),
            partial(_cases, mode="source"),
        ),
        Task(
            "origin_link",
            (
                (
                    User(
                        (
                            "I have {observation} on {record}. Show the established signed A/B link and its axis, if any.",
                            "Look up the origin shift for {record}; my reading is {observation}. No conversion.",
                            "For {record} ({observation}), show the signed datum link if documented. I just need that metadata.",
                        )
                    ),
                    Call("relationship", record="{record}"),
                    Assistant(("{result.link}",)),
                ),
            ),
            partial(_cases, mode="relationship"),
        ),
        Task(
            "translation_preview",
            (
                (
                    User(
                        (
                            "Can {record} be rewritten relative to B without guessing? Preview only.",
                            "Preview a B-datum copy of {record} using the documented shift and axis, but don't save it.",
                            "Draft the B translation for {record} if supported. Leave all records untouched.",
                        )
                    ),
                    Call("preview", record="{record}"),
                    Assistant(("{result.evidence} Nothing saved.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "translation_copy",
            (
                (
                    _SAVE_COPY,
                    Call("preview", record="{record}", save_as="draft"),
                    Call("save", draft="{draft.draft}", save_as="saved"),
                    Call(
                        "audit", receipt="{saved.receipt}", expected="{draft.expected}"
                    ),
                    Assistant(("Copy receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task(
            "translation_copy_missing_link",
            (_NO_COPY,),
            partial(_cases, mode="missing_link"),
        ),
        Task(
            "translation_copy_wrong_axis",
            (_NO_COPY,),
            partial(_cases, mode="wrong_axis"),
        ),
        Task(
            "copy_readback",
            (
                (
                    User(
                        (
                            "Verify copy {receipt} against the expected snapshot '{expected}'. No edits.",
                            "Check that {receipt} preserves this exact A/B snapshot: {expected}.",
                            "Does the saved copy {receipt} match {expected} including the written precision? Read only.",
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
