"""Bound two archived capture times under a toy affine clock model."""

from fractions import Fraction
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


def _range(low, high):
    return f"[{low},{high}]"


def _bounds(row):
    t0, r0, t1, lo, hi, a, b = row
    # R(t) = r0 + (1 + d)(t - t0); only d remains free after anchor 1.
    span = t1 - t0
    low = max(Fraction(-1, 10), Fraction(lo - r0 - span, span))
    high = min(Fraction(1, 10), Fraction(hi - r0 - span, span))
    if low > high:
        return None
    a_low, a_high = sorted(r0 + (1 + d) * (a - t0) for d in (low, high))
    b_low, b_high = sorted(r0 + (1 + d) * (b - t0) for d in (low, high))
    # The same d applies to both captures; do not subtract marginal ranges.
    return (
        _range(a_low, a_high),
        _range(b_low, b_high),
        ((1 + low) * (b - a), (1 + high) * (b - a)),
    )


_rng = Random(493101)
_KEYS = _rng.sample(range(0x10000, 0xFFFFF), 3600)
_ROWS = {}
_DRAFTS = {}
_WRITES = {}
_ARCHIVE = {}
_WITNESSES = {}
for _i in range(900):
    _ref, _draft, _receipt, _witness = (f"{n:x}" for n in _KEYS[4 * _i : 4 * _i + 4])
    _t0 = _rng.randrange(10, 151)
    _r0 = _t0 + _rng.randrange(-15, 16)
    _span = _rng.choice((20, 30, 40, 50))
    _drift = _span // 10
    _a = _t0 + _rng.randrange(-10, _span // 2)
    _b = _t0 + _rng.randrange(_span // 2, _span + 11)
    _width = _rng.randrange(0, 6)
    _shift = _rng.randrange(-_drift, _drift + 1)
    if _i % 3 == 0:
        _outside = _drift + _rng.randrange(1, 6)
        _shift = _rng.choice((_outside, -_outside - _width))
    _lo = _r0 + _span + _shift
    _hi = _lo + _width
    _row = (_t0, _r0, _t0 + _span, _lo, _hi, _a, _b)
    _ROWS[_ref] = (_row, _witness)
    _wlo = _b - _a + _rng.randrange(-5, 6)
    _WITNESSES[_witness] = (_wlo, _wlo + _rng.randrange(0, 5))
    if (_support := _bounds(_row)) is not None:
        _DRAFTS[_ref] = _draft
        _WRITES[_draft] = _receipt
        _low, _high = _support[2]
        # An archive read can observe a stale upper endpoint.
        _ARCHIVE[_receipt] = _range(_low, _high + (_rng.randrange(4) == 0))


def _read(pair):
    (t0, r0, t1, lo, hi, a, b), _ = _ROWS[pair]
    return {
        "model": "R(t)=r0+(1+d)(t-t0), -1/10<=d<=1/10",
        "inputs": f"A={a}, B={b}; anchor 1: R({t0})={r0}; separate anchor 2: R({t1}) in [{lo},{hi}] (s)",
    }


def _solve(pair):
    row, witness = _ROWS[pair]
    if (support := _bounds(row)) is None:
        return {
            "finding": "No drift satisfies both anchors and the allowed slope range."
        }
    a, b, gap = support
    return {
        "times": f"A {a}; B {b}",
        "gap": _range(*gap),
        "draft": _DRAFTS[pair],
        "witness": witness,
    }


def _parse_range(text):
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError("expected a closed gap interval")
    low, high = map(Fraction, text[1:-1].split(","))
    return low, high


def _compare(witness, expected):
    low, high = _WITNESSES[witness]
    start, end = _parse_range(expected)
    relation = (
        "disjoint" if high < start or end < low else "overlap (not proof of equality)"
    )
    return {"observed": _range(low, high), "relation": relation}


def _file(draft):
    return {"receipt": _WRITES[draft]}


def _verify(receipt, expected):
    observed = _ARCHIVE[receipt]
    matches = _parse_range(observed) == _parse_range(expected)
    return {
        "finding": "matches"
        if matches
        else f"mismatch: expected {expected}, found {observed}"
    }


def _cases(rng, count, *, mode="any"):
    population = tuple(
        ref
        for ref in _ROWS
        if mode == "any" or (ref in _DRAFTS) == (mode == "supported")
    )
    for ref in rng.sample(population, count):
        yield {"pair": ref}


def _readback_cases(rng, count):
    for ref in rng.sample(tuple(_DRAFTS), count):
        yield {"receipt": _WRITES[_DRAFTS[ref]], "gap": _solve(ref)["gap"]}


def _witness_cases(rng, count):
    for ref in rng.sample(tuple(_DRAFTS), count):
        fit = _solve(ref)
        yield {"witness": fit["witness"], "gap": fit["gap"]}


_FILE = User(
    (
        "File and verify a separate B minus A gap note for {pair} only if both reference anchors fit the clock model.",
        "If the affine model supports a gap for {pair}, save that interval and check its receipt. Leave the captures alone.",
        "For {pair}, archive the supported time gap and read it back, but don't file anything if the anchors conflict.",
    )
)
_FIT = User(
    (
        "Bound both corrected capture times and B minus A for {pair}, or tell me if impossible.",
        "What times and elapsed interval fit both anchors on {pair}? Don't save anything.",
        "Solve the archive's drift model for {pair}; give the two time ranges and their gap if feasible.",
    )
)
_INDEPENDENT = User(
    (
        "For {pair}, derive the gap and check whether the independent gap reading overlaps it. Do not file a note.",
        "Does the separate elapsed-time record overlap the affine gap for {pair}, if there is one?",
        "Compare the anchor-derived gap on {pair} with its independent witness if the anchors fit; no edits.",
    )
)
_SOLVE = Call("solve", pair="{pair}")
_PAIR = Parameter(("pair", "capture_pair"))
_EXPECTED = Parameter(("expected", "expected_gap"))
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("read", _read),
        ("solve", _solve),
        ("compare", _compare),
        ("file", _file),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "stargazing_journal_clock_drift_anchor_interval",
    (
        Tool(
            "read",
            ("read_clock_anchors", "source_clock_inputs"),
            (
                "Read two captures, anchors and drift rule.",
                "Show clock inputs without fitting.",
            ),
            (_PAIR,),
        ),
        Tool(
            "solve",
            ("bound_capture_times", "fit_affine_interval"),
            (
                "Bound both times and their gap, or report infeasibility.",
                "Derive a gap draft under both reference anchors.",
            ),
            (_PAIR,),
        ),
        Tool(
            "compare",
            ("compare_gap_witness", "check_independent_span"),
            (
                "Compare an independent gap reading to a closed interval.",
                "Test gap compatibility against a separate record.",
            ),
            (Parameter(("witness", "independent_ref")), _EXPECTED),
        ),
        Tool(
            "file",
            ("file_gap_note", "archive_clock_draft"),
            (
                "Save an eligible gap draft as a separate note.",
                "File a gap draft and return its receipt.",
            ),
            (Parameter(("draft", "gap_draft")),),
        ),
        Tool(
            "verify",
            ("verify_gap_note", "check_clock_receipt"),
            (
                "Compare stored gap endpoints against expected endpoints.",
                "Read back an archived gap and report exact agreement.",
            ),
            (Parameter(("receipt", "note_ref")), _EXPECTED),
        ),
    ),
    (
        Task(
            "clock_inputs",
            (
                (
                    User(
                        (
                            "Show the model and raw anchors for {pair} without solving.",
                            "What was logged for {pair}, including the allowed drift?",
                            "Read both capture readings and the original reference constraints for {pair}.",
                        )
                    ),
                    Call("read", pair="{pair}"),
                    Assistant(("{result.model}. {result.inputs}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "supported_times",
            (
                (
                    _FIT,
                    _SOLVE,
                    Assistant(("{result.times} s. B minus A: {result.gap} s.",)),
                ),
            ),
            partial(_cases, mode="supported"),
        ),
        Task(
            "inconsistent_times",
            (
                (
                    _FIT,
                    _SOLVE,
                    Assistant(
                        (
                            "{result.finding} No corrected time or gap interval is supported.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="impossible"),
        ),
        Task(
            "independent_gap",
            (
                (
                    _INDEPENDENT,
                    Call("solve", pair="{pair}", save_as="fit"),
                    Call("compare", witness="{fit.witness}", expected="{fit.gap}"),
                    Assistant(
                        (
                            "Affine gap {fit.gap} s; independent {result.observed} s: {result.relation}.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="supported"),
        ),
        Task(
            "no_gap_to_compare",
            (
                (
                    _INDEPENDENT,
                    _SOLVE,
                    Assistant(
                        (
                            "{result.finding} There is no model gap to compare with the witness.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="impossible"),
        ),
        Task(
            "witness_review",
            (
                (
                    User(
                        (
                            "Compare the independent gap reading {witness} with the closed range {gap} s.",
                            "Does the witness {witness} overlap {gap} seconds? Don't fit the clock again.",
                            "Read witness {witness} and check it against my gap interval {gap} s.",
                        )
                    ),
                    Call("compare", witness="{witness}", expected="{gap}"),
                    Assistant(
                        (
                            "Witness {result.observed} s versus {gap} s: {result.relation}.",
                        )
                    ),
                ),
            ),
            _witness_cases,
        ),
        Task(
            "file_gap",
            (
                (
                    _FILE,
                    Call("solve", pair="{pair}", save_as="fit"),
                    Call("file", draft="{fit.draft}", save_as="filed"),
                    Call("verify", receipt="{filed.receipt}", expected="{fit.gap}"),
                    Assistant(
                        (
                            "Receipt {filed.receipt} for gap {fit.gap} s: {result.finding}.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="supported"),
        ),
        Task(
            "no_supported_gap_to_file",
            ((_FILE, _SOLVE, Assistant(("{result.finding} Nothing was filed.",))),),
            partial(_cases, mode="impossible"),
        ),
        Task(
            "receipt_check",
            (
                (
                    User(
                        (
                            "Does note {receipt} store the gap {gap} exactly?",
                            "Read back {receipt} and compare it to {gap} seconds.",
                            "Verify both endpoints of {gap} s against receipt {receipt}; don't edit it.",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{gap}"),
                    Assistant(("Archive check: {result.finding}.",)),
                ),
            ),
            _readback_cases,
        ),
    ),
    offer_all_tools=True,
)
