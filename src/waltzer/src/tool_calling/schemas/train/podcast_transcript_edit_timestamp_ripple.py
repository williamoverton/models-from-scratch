"""Map source annotations through a local edit without rewriting the transcript."""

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


def _ranges(spans):
    return "/".join(f"{start}-{end}" for start, end in spans)


def _source(episode):
    spans, _, _, _ = _ROWS[episode]
    return {"spans": " ".join(f"{label}:{start}-{end}" for label, start, end in spans)}


def _cuts(episode):
    _, cuts, basis, _ = _ROWS[episode]
    return {"edits": f"{_ranges(cuts)} s; {basis} clock"}


def _ripple(spans, cuts):
    mapped = []
    for label, start, end in spans:
        cursor = start
        pieces = []
        for left, right in cuts:
            if right <= cursor:
                continue
            if left >= end:
                break
            if cursor < left:
                pieces.append((cursor, left))
            cursor = max(cursor, right)
        if cursor < end:
            pieces.append((cursor, end))

        def edited(t):
            return t - sum(right - left for left, right in cuts if right <= t)

        status = _status(pieces, sum(b - a for a, b in pieces), end - start)
        mapped.append(
            f"{label}:{status}"
            + (
                f"={_ranges((edited(a), edited(b)) for a, b in pieces)}"
                if pieces
                else ""
            )
        )
    return " ".join(mapped)


def _status(runs, retained, original):
    if not runs:
        return "removed"
    if len(runs) > 1:
        return "split"
    return "trimmed" if retained < original else "survives"


def _export_observation(spans, cuts, stale_label):
    # Independent export capture reconstructs runs from retained one-second cells.
    observed = []
    for label, start, end in spans:
        runs = []
        previous = None
        edited = 0
        for second in range(end):
            if any(left <= second < right for left, right in cuts):
                continue
            if second >= start:
                if previous != second - 1 or not runs:
                    runs.append([edited, edited + 1])
                else:
                    runs[-1][1] += 1
                previous = second
            edited += 1
        status = _status(runs, sum(b - a for a, b in runs), end - start)
        if runs and label == stale_label:
            runs[-1][1] += 1
        observed.append(f"{label}:{status}" + (f"={_ranges(runs)}" if runs else ""))
    return " ".join(observed)


_rng = Random(26171)
_episode_ids = _rng.sample(range(0x1000, 0xFFFF), 1600)
_refs = _rng.sample(range(0x1000, 0xFFFF), 3200)
_ROWS, _EXPORT, _RECEIPTS, _ORIGINALS = {}, {}, {}, {}
for _index, _token in enumerate(_episode_ids):
    _episode = f"e{_token:x}"
    _cue = _rng.randrange(8, 59)
    _width = _rng.randrange(3, 10)
    _tail = _cue + _width + _rng.randrange(3, 11)
    _second = _rng.randrange(2, 8)
    _cuts_row = ((_cue, _cue + _width),)
    if _rng.choice((False, True)):
        _cuts_row += ((_tail, _tail + _second),)
    _end = _cuts_row[-1][1]
    _removed, _split, _surviving = _rng.sample("ABC", 3)
    _spans = tuple(
        sorted(
            (
                (_removed, _cue, _cue + _rng.randrange(1, _width + 1)),
                (_split, _cue - _rng.randrange(1, 6), _end + _rng.randrange(1, 7)),
                (
                    _surviving,
                    _end + _rng.randrange(-1, 2),
                    _end + _rng.randrange(3, 13),
                ),
            )
        )
    )
    _basis = _rng.choice(("source", "source", "unspecified"))
    _draft = f"m{_refs[2 * _index]:x}" if _basis == "source" else None
    _ROWS[_episode] = (_spans, _cuts_row, _basis, _draft)
    if _draft:
        _receipt = f"r{_refs[2 * _index + 1]:x}"
        _RECEIPTS[_draft] = _receipt
        _original = f"{_cue - 5}s Host: {_rng.choice(('Back in a minute.', 'We should explain this.', 'Here is the next clip.'))}"
        _ORIGINALS[_episode] = _original
        _readback = (
            _original.partition(" Host:")[2] if _rng.randrange(9) == 0 else _original
        )
        _stale = _surviving if _rng.randrange(4) == 0 else None
        _EXPORT[_receipt] = (
            _export_observation(_spans, _cuts_row, _stale),
            _episode,
            _readback,
        )


def _preview(episode):
    spans, cuts, basis, draft = _ROWS[episode]
    evidence = f"Source {_source(episode)['spans']}; cuts {_cuts(episode)['edits']}; [start,end)."
    if basis != "source":
        return {
            "evidence": evidence,
            "reason": "The edit sheet doesn't identify the source clock.",
        }
    return {"evidence": evidence, "mapping": _ripple(spans, cuts), "draft": draft}


def _save(draft):
    return {"receipt": _RECEIPTS[draft]}


def _audit(receipt, expected):
    observed, episode, source_readback = _EXPORT[receipt]
    mapping = (
        "The exported spans match."
        if observed == expected
        else f"Wrong export: {observed}."
    )
    source = (
        "Original unchanged."
        if source_readback == _ORIGINALS[episode]
        else "Source readback differs from its baseline."
    )
    return {"finding": f"{mapping} {source}"}


def _cases(rng, count, *, state=None):
    population = [
        episode
        for episode, (_, _, basis, _) in _ROWS.items()
        if state is None or basis == state
    ]
    for episode in rng.sample(population, count):
        yield {"episode": episode}


def _audit_cases(rng, count):
    population = {}
    for spans, cuts, _, draft in _ROWS.values():
        if draft:
            population[_ripple(spans, cuts)] = _RECEIPTS[draft]
    for expected in rng.sample(tuple(population), count):
        yield {"receipt": population[expected], "expected": expected}


_SAVE = User(
    (
        "If the edit clock is known for {episode}, make a separate mapped annotation sheet and verify it. Keep the source transcript.",
        "Re-time the annotation copy for {episode}, not the transcript. Save and check it only if the cuts can be placed on the source clock.",
        "For {episode}, store a ripple map only if the timeline evidence supports it; verify the copy and source afterward.",
    )
)
_PREVIEW = User(
    (
        "Preview how the cuts change {episode}'s annotations. Don't save anything.",
        "Which spans are gone, split or still present on {episode}'s edited timeline? Read only.",
        "Show a draft annotation mapping for {episode} if possible. Leave the files alone.",
    )
)
_BLOCKED = Assistant(("{result.reason} No annotation sheet saved.",))
_EPISODE = Parameter(("episode", "recording"))

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("source", _source),
        ("cuts", _cuts),
        ("preview", _preview),
        ("save", _save),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "podcast_transcript_edit_timestamp_ripple",
    (
        Tool(
            "source",
            ("read_transcript_spans", "get_source_annotations"),
            ("Read original annotation spans.", "List annotations before edits."),
            (_EPISODE,),
        ),
        Tool(
            "cuts",
            ("read_cut_sheet", "get_timeline_edits"),
            ("Read cut ranges and their clock.", "Inspect the recorded edit list."),
            (_EPISODE,),
        ),
        Tool(
            "preview",
            ("preview_annotation_ripple", "draft_edited_spans"),
            (
                "Map source annotations through half-open cuts if supported.",
                "Build a read-only ripple proposal.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "save",
            ("save_annotation_copy", "store_ripple_sheet"),
            (
                "Save a supported mapping separately.",
                "Write a derivative sheet, not the transcript.",
            ),
            (Parameter(("draft", "map_ref")),),
        ),
        Tool(
            "audit",
            ("check_annotation_export", "verify_ripple_copy"),
            (
                "Compare export spans and check source integrity.",
                "Check a saved mapping against expected spans and its source baseline.",
            ),
            (Parameter(("receipt", "export_ref")), Parameter(("expected", "span_map"))),
        ),
    ),
    (
        Task(
            "original_annotations",
            (
                (
                    User(
                        (
                            "Read the unedited annotation timing for {episode}.",
                            "What source spans are marked on {episode}?",
                            "List {episode}'s original timings, not the cut sheet.",
                        )
                    ),
                    Call("source", episode="{episode}"),
                    Assistant(("Source spans in seconds: {result.spans}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "edit_list",
            (
                (
                    User(
                        (
                            "What cuts and timebase were logged for {episode}?",
                            "Read the {episode} cut sheet as written.",
                            "For {episode}, list removals and their clock, not remapped spans.",
                        )
                    ),
                    Call("cuts", episode="{episode}"),
                    Assistant(("Cuts: {result.edits}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "map_preview",
            (
                (
                    _PREVIEW,
                    Call("preview", episode="{episode}"),
                    Assistant(("Edited spans: {result.mapping}. Nothing saved.",)),
                ),
            ),
            partial(_cases, state="source"),
        ),
        Task(
            "map_preview_missing_clock",
            ((_PREVIEW, Call("preview", episode="{episode}"), _BLOCKED),),
            partial(_cases, state="unspecified"),
        ),
        Task(
            "save_derivative",
            (
                (
                    _SAVE,
                    Call("preview", episode="{episode}", save_as="plan"),
                    Call("save", draft="{plan.draft}", save_as="saved"),
                    Call("audit", receipt="{saved.receipt}", expected="{plan.mapping}"),
                    Assistant(("Saved sidecar {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, state="source"),
        ),
        Task(
            "hold_derivative",
            ((_SAVE, Call("preview", episode="{episode}"), _BLOCKED),),
            partial(_cases, state="unspecified"),
        ),
        Task(
            "export_check",
            (
                (
                    User(
                        (
                            "Check {receipt} against '{expected}' and its source baseline.",
                            "Read back {receipt}; I expect '{expected}' and an unchanged transcript.",
                            "Verify the original and the saved mapping '{expected}' for {receipt}.",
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
