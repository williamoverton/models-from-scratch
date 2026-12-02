"""Diff exact sourced caption claims, not evidence inferred from edits."""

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


def _line(claim):
    text, source = claim
    return f"{text} [{source}]"


def _lines(claims):
    return "; ".join(map(_line, claims)) or "none"


def _delta(old, new):
    return (
        tuple(claim for claim in old if claim in new),
        tuple(claim for claim in old if claim not in new),
        tuple(claim for claim in new if claim not in old),
    )


_rng = Random(187811)
_ROW_COUNT = 1260
_KEYS = iter(_rng.sample(range(0x10000, 0xFFFFF), 3 * _ROW_COUNT))
_ROWS = {}
_DRAFTS = {}
_WRITES = {}
_ARCHIVE = {}
_MULTIPLE_REMOVALS = set()
for _i in range(_ROW_COUNT):
    _pair, _draft, _receipt = (f"{next(_KEYS):x}" for _ in range(3))
    _photo, _edge_log, _shape_log, _prior_review = (
        f"s{n:x}" for n in _rng.sample(range(16, 256), 4)
    )
    _count = _rng.randrange(2, 12)
    _corner = _rng.choice(("top left", "lower left", "upper right", "lower right"))
    _edge = _rng.choice(("top", "left", "right", "bottom"))
    _shape = _rng.choice(("arc", "chain", "fan", "row"))
    _stable = (f"{_count} marks at {_corner}", _photo)
    _trimmed = (f"{_edge} edge in shadow", _edge_log)
    _shape_claim = (f"short {_shape} visible", _shape_log)
    _wording = (f"a visible short {_shape}", _shape_log)
    _streak = _rng.choice(
        ("one streak just inside the frame", "two faint streaks beside the edge")
    )
    _added = (_streak, _rng.choice((_edge_log, _prior_review)))
    _old = [_stable, _trimmed, _shape_claim]
    _mode = _i % 7
    if _mode < 2:
        _new = [_stable, _shape_claim] if _mode == 0 else [_stable, _trimmed]
    elif _mode == 2:
        _new = [_stable, _shape_claim, _added]
    elif _mode == 3:
        _new = [_stable, _trimmed, _wording]
    elif _mode == 4:
        _new = [_stable, _trimmed, _shape_claim, _added]
    elif _mode == 5:
        _new = [_rng.choice(_old)]
    else:
        _new = _old.copy()
    _rng.shuffle(_old)
    _rng.shuffle(_new)
    _sources = {
        _photo: f"image record: {_stable[0]}",
        _edge_log: f"margin log: {_trimmed[0]}",
        _shape_log: f"shape log: {_shape_claim[0]}",
    }
    if _added[1] == _edge_log:
        _sources[_edge_log] += f"; {_streak}"
    else:
        _sources[_prior_review] = f"pre-existing review: {_streak}"
    _ROWS[_pair] = (_old, _new, _sources)
    _, _removed, _introduced = _delta(_old, _new)
    if len(_removed) == 1 and not _introduced:
        _DRAFTS[_pair] = _draft
        _WRITES[_draft] = _receipt
        # The archive index may record the wrong claim as withdrawn.
        _ARCHIVE[_receipt] = _line(
            _rng.choice(_new) if _rng.randrange(4) == 0 else _removed[0]
        )
    elif len(_removed) > 1 and not _introduced:
        _MULTIPLE_REMOVALS.add(_pair)


def _versions(pair):
    old, new, _ = _ROWS[pair]
    return {"earlier": _lines(old), "later": _lines(new)}


def _sources(pair):
    old, new, sources = _ROWS[pair]
    prior = {source for _, source in old}
    current = {source for _, source in new}
    reused = ", ".join(sorted(prior & current)) or "none"
    first_cited = ", ".join(sorted(current - prior)) or "none"
    return {
        "reused": reused,
        "first_cited": first_cited,
        "notes": "; ".join(f"{key}: {value}" for key, value in sources.items()),
    }


def _compare(pair):
    old, new, _ = _ROWS[pair]
    unchanged, removed, added = _delta(old, new)
    result = {
        "unchanged": _lines(unchanged),
        "removed": _lines(removed),
        "added": _lines(added),
    }
    if pair in _DRAFTS:
        result["draft"] = _DRAFTS[pair]
    return result


def _file(draft):
    return {"receipt": _WRITES[draft]}


def _verify(receipt, expected):
    observed = _ARCHIVE[receipt]
    return {
        "finding": f"matches: {observed}"
        if observed == expected
        else f"expected {expected}; found {observed}"
    }


def _cases(rng, count, *, mode="any"):
    pool = {
        "any": tuple(_ROWS),
        "eligible": tuple(_DRAFTS),
        "ineligible": tuple(
            pair
            for pair in _ROWS
            if pair not in _DRAFTS and pair not in _MULTIPLE_REMOVALS
        ),
        "multiple": tuple(pair for pair in _ROWS if pair in _MULTIPLE_REMOVALS),
    }[mode]
    for pair in rng.sample(pool, count):
        yield {"pair": pair}


def _readback_cases(rng, count):
    for pair in rng.sample(tuple(_DRAFTS), count):
        yield {"receipt": _WRITES[_DRAFTS[pair]], "claim": _compare(pair)["removed"]}


_FILE = User(
    (
        "Compare {pair}. Only if exactly one sourced claim disappeared and none were added, file a removal note and verify it.",
        "Archive and read back one withdrawal for {pair} if the diff is a single deletion with no additions. Don't change either caption.",
        "If the sole claim change in {pair} is one removal, record and verify that exact removed claim and its source. Otherwise don't file.",
    )
)
_COMPARE = Call("compare", pair="{pair}")
_PAIR = Parameter(("pair", "caption_versions"))
SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("versions", _versions),
        ("sources", _sources),
        ("compare", _compare),
        ("file", _file),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "stargazing_journal_caption_revision_claim_diff",
    (
        Tool(
            "versions",
            ("read_caption_versions", "inspect_caption_snapshots"),
            (
                "Read both literal claim lists with source refs.",
                "Show the earlier and later captions without diffing.",
            ),
            (_PAIR,),
        ),
        Tool(
            "sources",
            ("trace_caption_sources", "inspect_evidence_lineage"),
            (
                "Read linked evidence and flag reused or first-cited sources.",
                "Compare source citations without treating edits as new observations.",
            ),
            (_PAIR,),
        ),
        Tool(
            "compare",
            ("diff_sourced_claims", "compare_caption_claims"),
            (
                "Diff exact claim text and source; draft a single pure removal.",
                "List unchanged, removed, and added sourced claims.",
            ),
            (_PAIR,),
        ),
        Tool(
            "file",
            ("file_claim_removal", "archive_withdrawal_note"),
            (
                "Store an eligible removal note, not a caption edit.",
                "Archive a removal draft and return the receipt.",
            ),
            (Parameter(("draft", "removal_ref")),),
        ),
        Tool(
            "verify",
            ("check_removal_receipt", "verify_withdrawn_claim"),
            (
                "Compare stored claim text and citation to the expected removal.",
                "Read back the archive's recorded withdrawal.",
            ),
            (
                Parameter(("receipt", "note_ref")),
                Parameter(("expected", "expected_claim")),
            ),
        ),
    ),
    (
        Task(
            "caption_snapshots",
            (
                (
                    User(
                        (
                            "Show the claims in each version of {pair}, with citations and no interpretation.",
                            "What do the earlier and later captions in {pair} say verbatim? Keep their source refs.",
                            "Read both stored claim lists for {pair}; skip the diff.",
                        )
                    ),
                    Call("versions", pair="{pair}"),
                    Assistant(("Earlier: {result.earlier}. Later: {result.later}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_claim_diff",
            (
                (
                    User(
                        (
                            "Diff {pair} by exact wording and source. List unchanged, dropped, and new claims.",
                            "For {pair}, which claims stayed, which disappeared, and which were added? Keep citations.",
                            "Show the three claim-level diff buckets for {pair}, without changing either version.",
                        )
                    ),
                    _COMPARE,
                    Assistant(
                        (
                            "Unchanged: {result.unchanged}. Removed: {result.removed}. Added: {result.added}. Edits alone are not new evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "source_lineage",
            (
                (
                    User(
                        (
                            "For {pair}, trace the source notes and say whether anything was first cited, rather than just reworded.",
                            "Which references does {pair}'s later caption reuse? Check the source ledger, not just the edited lines.",
                            "Show the evidence behind {pair}: shared sources and any first cited in the later version.",
                        )
                    ),
                    Call("sources", pair="{pair}"),
                    Assistant(
                        (
                            "Reused: {result.reused}. First cited: {result.first_cited}. {result.notes}. A new line is not a new observation.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_pure_removal",
            (
                (
                    _FILE,
                    Call("compare", pair="{pair}", save_as="diff"),
                    Call("file", draft="{diff.draft}", save_as="saved"),
                    Call(
                        "verify", receipt="{saved.receipt}", expected="{diff.removed}"
                    ),
                    Assistant(("Receipt {saved.receipt}: {result.finding}.",)),
                ),
            ),
            partial(_cases, mode="eligible"),
        ),
        Task(
            "no_pure_removal_to_file",
            (
                (
                    _FILE,
                    _COMPARE,
                    Assistant(
                        (
                            "Removed: {result.removed}. Added: {result.added}. Not a single pure removal; nothing was filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="ineligible"),
        ),
        Task(
            "multiple_removals_to_hold",
            (
                (
                    _FILE,
                    _COMPARE,
                    Assistant(
                        (
                            "Two claims were removed: {result.removed}. No claims were added, but you authorized filing only for one removal, so nothing was filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="multiple"),
        ),
        Task(
            "removal_readback",
            (
                (
                    User(
                        (
                            "Check removal receipt {receipt} against the exact claim and citation '{claim}'.",
                            "Does {receipt} record '{claim}' as withdrawn? Read only.",
                            "Verify '{claim}' against withdrawal note {receipt}; do not edit it.",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{claim}"),
                    Assistant(("Archive check: {result.finding}.",)),
                ),
            ),
            _readback_cases,
        ),
    ),
    offer_all_tools=True,
)
