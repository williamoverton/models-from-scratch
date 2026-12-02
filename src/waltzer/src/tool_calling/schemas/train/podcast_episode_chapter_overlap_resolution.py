"""Resolve chapter boundaries without treating overlapping speech as a marker error."""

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


def _marker_text(end_a, start_b, end_b):
    return f"A:0-{end_a} B:{start_b}-{end_b}"


def _snapshot(ends, inclusive):
    convention = "inclusive ends" if inclusive else "exclusive ends"
    return f"{convention}; {_marker_text(*ends)}"


def _markers(episode):
    duration, inclusive, ends, _, _, _, _ = _ROWS[episode]
    return {"markers": f"{duration} frames; {_snapshot(ends, inclusive)}"}


def _intersection(left, right, inclusive):
    first = max(left[0], right[0])
    last = min(left[1], right[1]) - (not inclusive)
    return (
        f"frames {first}-{last}"
        if first < last
        else f"frame {first}"
        if first == last
        else "none"
    )


def _speech(episode):
    _, _, _, (voice_a, voice_b), _, _, _ = _ROWS[episode]
    return {
        "spans": f"V1:{voice_a[0]}-{voice_a[1]} V2:{voice_b[0]}-{voice_b[1]} [start,end)",
        "overlap": _intersection(voice_a, voice_b, False),
    }


_rng = Random(26582)
_ids = _rng.sample(range(0x1000, 0xFFFF), 2200)
_refs = _rng.sample(range(0x1000, 0xFFFF), 4400)
_ROWS, _SAVED, _EXPORT = {}, {}, {}
for _i, _token in enumerate(_ids):
    _episode = f"e{_token:x}"
    _split = _rng.randrange(20, 92)
    _duration = _split + _rng.randrange(12, 32)
    _inclusive = _rng.choice((True, False))
    _last = _duration - _inclusive
    _mode = _rng.choice(("repair", "repair", "clean", "conflict", "outside"))
    _overhang = _rng.randrange(1, 5)
    _voices = (
        (_split - 7, _split + _rng.randrange(-3, 5)),
        (_split - 1, _split + _rng.randrange(5, 10)),
    )
    _alt = _split + _rng.choice((-3, -2, 2, 3)) if _mode == "conflict" else None
    _end_supported = _mode != "outside"
    if _mode == "clean":
        _raw = (_split - _inclusive, _split, _last)
    elif _mode == "outside" or (_mode == "repair" and _rng.randrange(3) == 0):
        _raw = (_split, _split, _duration + _overhang)
    else:
        _raw = (_split if _inclusive else _split + _overhang, _split, _last)
    _draft = f"p{_refs[2 * _i]:x}" if _mode == "repair" else None
    _ROWS[_episode] = (
        _duration,
        _inclusive,
        _raw,
        _voices,
        (_split, _alt, _end_supported),
        _mode,
        _draft,
    )
    if _draft:
        _receipt = f"r{_refs[2 * _i + 1]:x}"
        _SAVED[_draft] = _receipt
        # The export reader sees a detached chapter index; a stale end may survive the write.
        _fault = _rng.randrange(5)
        _read_a = _split - _inclusive if _fault != 0 else _split + (not _inclusive)
        _read_b = _last if _fault != 1 else _duration + 1
        _EXPORT[_receipt] = _snapshot(
            (_read_a, _split, _read_b), not _inclusive if _fault == 2 else _inclusive
        )


def _review(episode):
    (
        duration,
        inclusive,
        (a_end, b_start, b_end),
        _,
        (split, alt, end_supported),
        _,
        draft,
    ) = _ROWS[episode]
    last = duration - inclusive
    evidence = f"{_markers(episode)['markers']}. Chapters must abut; approved B start: {split}."
    if alt is not None:
        evidence += f" A second approved cut says B starts at {alt}."
    if end_supported:
        evidence += " Approved B end: file end."
    else:
        evidence += " No approved B end."
    marker_overlap = _intersection((0, a_end), (b_start, b_end), inclusive)
    finding = f"Marker overlap: {marker_overlap}."
    if b_end > last:
        finding += f" B end {b_end} exceeds {last}."
    speech = _speech(episode)
    result = {
        "evidence": evidence,
        "finding": finding,
        "speech": speech["spans"],
        "speech_overlap": speech["overlap"],
    }
    if alt is not None:
        return result | {
            "reason": "Approved starts conflict; request a reconciled edit note."
        }
    if b_end > last and not end_supported:
        return result | {
            "reason": "The out-of-range marker has no approved replacement."
        }
    corrected = (split - inclusive, split, last if end_supported else b_end)
    if corrected == (a_end, b_start, b_end):
        return result | {"reason": "The markers already match the edit note."}
    return result | {"expected": _snapshot(corrected, inclusive), "draft": draft}


def _save(draft):
    return {"receipt": _SAVED[draft]}


def _audit(receipt, expected):
    observed = _EXPORT[receipt]
    finding = (
        "Both exported spans and the end convention match."
        if observed == expected
        else f"Chapter readback disagrees: {observed}."
    )
    return {"finding": finding}


def _cases(rng, count, *, modes=None):
    population = [
        episode for episode, row in _ROWS.items() if modes is None or row[-2] in modes
    ]
    for episode in rng.sample(population, count):
        yield {"episode": episode}


def _audit_cases(rng, count):
    population = {}
    for episode, row in _ROWS.items():
        if row[-2] == "repair":
            proposal = _review(episode)
            population[proposal["expected"]] = _SAVED[proposal["draft"]]
    for expected in rng.sample(tuple(population), count):
        yield {"receipt": population[expected], "expected": expected}


_PREVIEW = User(
    (
        "For {episode}, tell me if the chapter markers overlap or need a fix. Distinguish actual speech overlap. Preview only.",
        "Check {episode}'s chapter boundaries against the edit notes and duration; report voice overlap separately. No edits.",
        "Read only: diagnose {episode}'s markers and any independent speech overlap. Show supported replacements if needed.",
    )
)
_SAVE = User(
    (
        "If the edit notes settle a needed chapter fix on {episode}, save and verify a local index. Leave the speech and live feed alone.",
        "For {episode}, apply only a documented chapter correction to a local copy and check it. Tell me about speech overlap separately; don't publish.",
        "Make and verify a local chapter repair for {episode} only if needed and supported. Report voice overlaps without editing speech.",
    )
)
_HOLD = Assistant(
    (
        "{result.finding} Speech overlap: {result.speech_overlap}. {result.reason} Nothing saved.",
    )
)
_EPISODE = Parameter(("episode", "recording_ref"))

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("markers", _markers),
        ("speech", _speech),
        ("review", _review),
        ("save", _save),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "podcast_episode_chapter_overlap_resolution",
    (
        Tool(
            "markers",
            ("read_chapter_markers", "get_index_intervals"),
            (
                "Read chapter spans, duration and end convention.",
                "Inspect raw chapter timing metadata without correcting it.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "speech",
            ("read_voice_overlaps", "inspect_speech_spans"),
            (
                "Compare independent voice intervals, not chapter boundaries.",
                "Read speech spans and actual overlap.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "review",
            ("review_chapter_edits", "preview_chapter_repair"),
            (
                "Check chapters against edit evidence and report speech separately.",
                "Diagnose chapter bounds and preview only documented fixes.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "save",
            ("save_local_chapters", "write_chapter_sidecar"),
            (
                "Write an approved draft to a local index only.",
                "Store a chapter correction without publishing.",
            ),
            (Parameter(("draft", "repair_ref")),),
        ),
        Tool(
            "audit",
            ("verify_chapter_export", "compare_index_readback"),
            (
                "Compare exported spans and end convention.",
                "Check a local chapter receipt against the exact expected index.",
            ),
            (
                Parameter(("receipt", "index_ref")),
                Parameter(("expected", "expected_index")),
            ),
        ),
    ),
    (
        Task(
            "source_markers",
            (
                (
                    User(
                        (
                            "Read {episode}'s marker intervals, duration and end convention.",
                            "Show the raw chapter timing metadata for {episode}, not any fixes.",
                            "What chapter spans and boundary convention does {episode} use?",
                        )
                    ),
                    Call("markers", episode="{episode}"),
                    Assistant(("{result.markers}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "speech_overlap",
            (
                (
                    User(
                        (
                            "Are the two voices on {episode} speaking over each other? Ignore chapters.",
                            "Read the voice timing on {episode} and report shared frames.",
                            "For {episode}, check actual speech overlap, not the chapter index.",
                        )
                    ),
                    Call("speech", episode="{episode}"),
                    Assistant(("{result.spans}. Speech overlap: {result.overlap}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_repair",
            (
                (
                    _PREVIEW,
                    Call("review", episode="{episode}"),
                    Assistant(
                        (
                            "{result.finding} Speech overlap: {result.speech_overlap}. Proposed: {result.expected}. Nothing saved.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("repair",)),
        ),
        Task(
            "preview_hold",
            ((_PREVIEW, Call("review", episode="{episode}"), _HOLD),),
            partial(_cases, modes=("clean", "conflict", "outside")),
        ),
        Task(
            "save_repair",
            (
                (
                    _SAVE,
                    Call("review", episode="{episode}", save_as="plan"),
                    Call("save", draft="{plan.draft}", save_as="saved"),
                    Call(
                        "audit", receipt="{saved.receipt}", expected="{plan.expected}"
                    ),
                    Assistant(
                        (
                            "Local index {saved.receipt}. {result.finding} Speech overlap: {plan.speech_overlap}.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("repair",)),
        ),
        Task(
            "hold_conflict",
            ((_SAVE, Call("review", episode="{episode}"), _HOLD),),
            partial(_cases, modes=("conflict",)),
        ),
        Task(
            "hold_outside",
            ((_SAVE, Call("review", episode="{episode}"), _HOLD),),
            partial(_cases, modes=("outside",)),
        ),
        Task(
            "already_consistent",
            ((_SAVE, Call("review", episode="{episode}"), _HOLD),),
            partial(_cases, modes=("clean",)),
        ),
        Task(
            "export_verification",
            (
                (
                    User(
                        (
                            "Read {receipt} back against this chapter index: {expected}.",
                            "For local index {receipt}, verify '{expected}' only.",
                            "Check whether {receipt} exports exactly {expected}. Don't edit it.",
                        )
                    ),
                    Call("audit", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _audit_cases,
        ),
    ),
    offer_all_tools=True,
)
