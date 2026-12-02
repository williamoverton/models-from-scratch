"""Correct only speaker labels supported by a time-scoped alias handoff."""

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


def _segments(episode):
    segments, _, _, _, _, _ = _EPISODES[episode]
    return {
        "segments": " ".join(
            f"{key}:{start}-{end}/{label}" for key, start, end, label in segments
        )
    }


def _cues(episode):
    _, alias, target, window, other, _ = _EPISODES[episode]
    start, end = window
    secondary = f"Channel check: {alias} matches {other or target} in that same window."
    return {
        "cues": f"Signed cue: {alias} means {target} at {start}-{end} s only. {secondary}"
    }


def _scope(segments, alias, window):
    left, right = window
    inside = []
    crossing = []
    for key, start, end, label in segments:
        if label == alias and start < right and end > left:
            if left <= start and end <= right:
                inside.append(key)
            else:
                crossing.append(key)
    return inside, crossing


def _labels(rows):
    return " ".join(f"{key}={label}" for key, label in sorted(rows.items()))


_rng = Random(26678)
_ids = _rng.sample(range(0x1000, 0xFFFF), 1600)
_refs = _rng.sample(range(0x1000, 0xFFFF), 3200)
_EPISODES, _CHECKOUTS, _READBACKS, _POPULATIONS = {}, {}, {}, {}
for _i, _token in enumerate(_ids):
    _episode = f"e{_token:x}"
    _alias = _rng.choice(("Guest", "Caller", "Reader", "Panelist"))
    _target, _other_name = _rng.sample(
        ("Nia", "Liv", "Mateo", "Kai", "Sam", "Priya", "Rae", "Noor", "Ellis"), 2
    )
    _start = _rng.randrange(10, 91)
    _end = _start + _rng.randrange(8, 20)
    _mode = _rng.choice(("supported", "supported", "crossing", "conflict"))
    _keys = _rng.sample("ABCDEFGHJKL", 5)
    _prior, _first, _second, _host, _later = _keys
    _segments_row = (
        (_prior, _start - 6, _start - 3, _alias),
        (_first, _start - 1 if _mode == "crossing" else _start, _start + 2, _alias),
        (_host, _start + 2, _start + 4, "Host"),
        (_second, _end - 3, _end, _alias),
        (_later, _end, _end + _rng.randrange(2, 6), _alias),
    )
    _other = _other_name if _mode == "conflict" else None
    _draft = f"p{_refs[2 * _i]:x}" if _mode == "supported" else None
    _EPISODES[_episode] = (
        _segments_row,
        _alias,
        _target,
        (_start, _end),
        _other,
        _draft,
    )
    _POPULATIONS.setdefault(_mode, []).append(_episode)
    if _draft:
        _receipt = f"r{_refs[2 * _i + 1]:x}"
        _CHECKOUTS[_draft] = _receipt
        # The checkout reader has its own imported label records, including partial writes.
        _observed = {
            _prior: _alias,
            _first: _target,
            _second: _target,
            _host: "Host",
            _later: _alias,
        }
        _fault = _rng.randrange(6)
        if _fault == 0:
            _observed[_second] = _alias
        elif _fault == 1:
            _observed[_rng.choice((_prior, _later, _host))] = _target
        elif _fault == 2:
            _observed[_first] = _other_name
        _READBACKS[_receipt] = _observed


def _plan(episode):
    segments, alias, target, window, other, draft = _EPISODES[episode]
    evidence = f"[start,end) seconds: {_segments(episode)['segments']}. {_cues(episode)['cues']}"
    inside, crossing = _scope(segments, alias, window)
    if other:
        return {
            "evidence": evidence,
            "supported": "None",
            "issue": f"{', '.join(inside + crossing)} disputed: signed cue says {target}, channel check says {other}.",
        }
    change = f"{', '.join(inside)} → {target}"
    if crossing:
        return {
            "evidence": evidence,
            "supported": change,
            "issue": f"{', '.join(crossing)} crosses the cue boundary; the whole segment cannot be assigned.",
        }
    expected = _labels(
        {key: target if key in inside else label for key, _, _, label in segments}
    )
    return {"evidence": evidence, "change": change, "labels": expected, "draft": draft}


def _apply(draft):
    return {"receipt": _CHECKOUTS[draft]}


def _verify(receipt, expected):
    observed = _READBACKS[receipt]
    requested = dict(piece.split("=", 1) for piece in expected.split())
    differences = [
        f"{key}: expected {requested.get(key, 'absent')}, read {observed.get(key, 'absent')}"
        for key in sorted(observed.keys() | requested.keys())
        if observed.get(key) != requested.get(key)
    ]
    return {
        "finding": "; ".join(differences) + "."
        if differences
        else "Exact corrected and untouched labels match."
    }


def _cases(rng, count, *, mode=None):
    for episode in rng.sample(
        tuple(_EPISODES) if mode is None else _POPULATIONS[mode], count
    ):
        yield {"episode": episode}


def _verify_cases(rng, count):
    pairs = {}
    for episode in _POPULATIONS["supported"]:
        proposal = _plan(episode)
        pairs[proposal["labels"]] = _CHECKOUTS[proposal["draft"]]
    for expected in rng.sample(tuple(pairs), count):
        yield {"receipt": pairs[expected], "expected": expected}


_PREVIEW = User(
    (
        "For {episode}, preview which speaker labels the alias handoff actually supports. Don't apply it.",
        "Which occurrences on {episode} could be relabeled from the cue evidence? Read only.",
        "Show me the correction scope for {episode}'s reused alias, without writing to the transcript.",
    )
)
_APPLY = User(
    (
        "Apply {episode}'s signed alias correction to a local copy only if its entire scope is clear. No partial patch; check every label.",
        "For {episode}, make and verify a local correction only if every affected occurrence is settled. Otherwise leave all labels alone.",
        "For {episode}, relabel the supported occurrences in a working copy and verify the rest only if the full handoff is unambiguous. Don't apply a subset.",
    )
)
_PREVIEW_HOLD = Assistant(
    ("Supported: {result.supported}. {result.issue} Nothing saved.",)
)
_HOLD = Assistant(("{result.issue} No labels changed.",))
_EPISODE = Parameter(("episode", "transcript_ref"))

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("segments", _segments),
        ("cues", _cues),
        ("plan", _plan),
        ("apply", _apply),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "podcast_transcript_speaker_alias_reassignment",
    (
        Tool(
            "segments",
            ("read_speaker_spans", "list_transcript_labels"),
            (
                "Read segment IDs, source times and current labels.",
                "Show stored speaker tags without interpreting them.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "cues",
            ("read_alias_cues", "get_speaker_handoff_log"),
            (
                "Read the signed cue and independent channel note.",
                "Show alias handoff evidence and its time scope.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "plan",
            ("preview_speaker_relabel", "draft_alias_correction"),
            (
                "Derive safe correction scope or report conflicting evidence.",
                "Preview alias relabeling from segment times and cue records.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "apply",
            ("apply_local_speaker_patch", "write_alias_correction_copy"),
            (
                "Write a supported label patch to a local copy.",
                "Apply an authorized speech label draft offline.",
            ),
            (Parameter(("draft", "correction_ref")),),
        ),
        Tool(
            "verify",
            ("verify_speaker_labels", "check_alias_patch_readback"),
            (
                "Check a saved label map against expected ID=label pairs.",
                "Compare every saved speaker label, including untouched ones.",
            ),
            (
                Parameter(("receipt", "copy_ref")),
                Parameter(("expected", "expected_labels")),
            ),
        ),
    ),
    (
        Task(
            "source_labels",
            (
                (
                    User(
                        (
                            "Read the original labels and segment times in {episode}.",
                            "Which speaker aliases are stored on {episode}, and where?",
                            "Show the source segment labels for {episode}; don't infer identities.",
                        )
                    ),
                    Call("segments", episode="{episode}"),
                    Assistant(("Source spans (seconds): {result.segments}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cue_log",
            (
                (
                    User(
                        (
                            "Read the alias cues and channel notes for {episode}.",
                            "What did the handoff log say about {episode}'s reused name?",
                            "Fetch the source handoff evidence for {episode}, not a correction plan.",
                        )
                    ),
                    Call("cues", episode="{episode}"),
                    Assistant(("{result.cues}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_scope",
            (
                (
                    _PREVIEW,
                    Call("plan", episode="{episode}"),
                    Assistant(
                        (
                            "Only {result.change}. Other occurrences stay as written. Nothing saved.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="supported"),
        ),
        Task(
            "preview_crossing",
            ((_PREVIEW, Call("plan", episode="{episode}"), _PREVIEW_HOLD),),
            partial(_cases, mode="crossing"),
        ),
        Task(
            "preview_conflict",
            ((_PREVIEW, Call("plan", episode="{episode}"), _PREVIEW_HOLD),),
            partial(_cases, mode="conflict"),
        ),
        Task(
            "apply_scope",
            (
                (
                    _APPLY,
                    Call("plan", episode="{episode}", save_as="plan"),
                    Call("apply", draft="{plan.draft}", save_as="saved"),
                    Call("verify", receipt="{saved.receipt}", expected="{plan.labels}"),
                    Assistant(
                        (
                            "Copy {saved.receipt}; intended correction: {plan.change}. {result.finding}",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="supported"),
        ),
        Task(
            "hold_crossing",
            ((_APPLY, Call("plan", episode="{episode}"), _HOLD),),
            partial(_cases, mode="crossing"),
        ),
        Task(
            "hold_conflict",
            ((_APPLY, Call("plan", episode="{episode}"), _HOLD),),
            partial(_cases, mode="conflict"),
        ),
        Task(
            "readback_scope",
            (
                (
                    User(
                        (
                            "Check {receipt} against all expected segment labels: {expected}.",
                            "Verify these ID=label pairs on {receipt}: {expected}. No edits.",
                            "For {receipt}, read back the complete label set. I expect {expected}.",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _verify_cases,
        ),
    ),
    offer_all_tools=True,
)
