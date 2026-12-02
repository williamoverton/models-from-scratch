"""Distinguish overlapping speech from shared speech before changing caption labels."""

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


def _script(sheet):
    return _SCRIPTS[sheet]


def _audio(take):
    return _AUDIO[take]


def _overlap(sheet):
    return _TIMINGS[sheet]


def _save(sheet, take, labels):
    if (sheet, take) not in _COPIES or _script(sheet)["labels"] != labels:
        return {"copy": "none"}
    return {"copy": _COPIES[sheet, take]}


def _check(copy, sheet, take, labels):
    observed = _READBACK[copy]
    differences = [
        f"{key}: expected {want}, read {found}"
        for key, want, found in zip(
            ("sheet", "take", "labels"), (sheet, take, labels), observed
        )
        if want != found
    ]
    return {
        "finding": "; ".join(differences)
        if differences
        else "Both cue labels and source identity match"
    }


_SCRIPTS, _AUDIO, _TIMINGS, _COPIES, _READBACK = {}, {}, {}, {}, {}
_ROWS = {"supported": [], "disputed": [], "other take": []}
_rng = Random(28271)
_keys = iter(_rng.sample(range(0x10000, 0x100000), 4 * 1800))
_SOLOS = ("Ada", "Kit", "Mara", "Jules", "Inez", "Ren")
_GROUPS = ("Chorus", "Sailors", "Neighbors", "Players")


def _entry(span, words):
    return f"{span[0]}–{span[1]} “{words}”"


for _ in range(1800):
    _sheet, _take, _nearby, _copy = (f"{next(_keys):x}" for _ in range(4))
    _cue_a, _cue_b = _rng.sample("ABCDEFGHJKLM", 2)
    _one, _two = _rng.sample(_SOLOS, 2)
    _group = _rng.choice(_GROUPS)
    _kind = _rng.choice(("parallel", "solo plus group", "unison with adjacent solo"))
    _voices = [_one, _two] if _kind == "parallel" else [_one, _group]
    _rng.shuffle(_voices)
    _start = _rng.randrange(12, 80)
    _length = _rng.randrange(3, 8)
    _offset = (
        _length if _kind == "unison with adjacent solo" else _rng.randrange(_length)
    )
    _a = (_start, _start + _length)
    _b = (_start + _offset, _start + _offset + _rng.randrange(2, 9))
    _word_a, _word_b = _rng.sample(
        (
            "Wait here",
            "The wind is rising",
            "All aboard",
            "Not tonight",
            "Hold the door",
        ),
        2,
    )
    _entries = (_entry(_a, _word_a), _entry(_b, _word_b))
    _labels = f"{_cue_a}={_voices[0]}/{_cue_b}={_voices[1]}"
    _SCRIPTS[_sheet] = {
        "cues": f"{_cue_a} {_entries[0]}; {_cue_b} {_entries[1]}",
        "labels": _labels,
    }
    _left, _right = max(_a[0], _b[0]), min(_a[1], _b[1])
    _interval = f"{_left}–{_right}" if _left < _right else "none (touch at boundary)"
    _TIMINGS[_sheet] = {
        "cues": f"{_cue_a} {_a[0]}–{_a[1]}; {_cue_b} {_b[0]}–{_b[1]}",
        "overlap": _interval,
    }
    _wrong_scope = _rng.random() < 0.22
    _different_voice = _rng.random() < 0.24
    _heard = _voices.copy()
    if _different_voice:
        _index = _rng.randrange(2)
        _heard[_index] = _two if _voices[_index] in _GROUPS else _group
    _audio_rows = [
        f"{text}: {voice}" + (" in unison" if voice in _GROUPS else " solo")
        for text, voice in zip(_entries, _heard)
    ]
    _rng.shuffle(_audio_rows)
    _AUDIO[_take] = {
        "take": _nearby if _wrong_scope else _take,
        "heard": "; ".join(_audio_rows),
    }
    _branch = (
        "other take"
        if _wrong_scope
        else "disputed"
        if _different_voice
        else "supported"
    )
    _explanation = {
        "parallel": f"Two separate solos overlap at {_interval}s, not a group label",
        "solo plus group": f"The solo and the unison group overlap at {_interval}s; only the shared line gets the group label",
        "unison with adjacent solo": "The unison group speaks a shared line; the adjacent solo does not overlap",
    }[_kind]
    _ROWS[_branch].append(
        {"sheet": _sheet, "take": _take, "classification": _explanation}
    )
    if _branch == "supported":
        _COPIES[_sheet, _take] = _copy
        # The copy index reflects saved labels, not the requested plan or the receipt alone.
        _merged = f"{_cue_a}={_group}/{_cue_b}={_group}"
        _READBACK[_copy] = _rng.choice(
            ((_sheet, _take, _labels),) * 5
            + (
                (_sheet, _nearby, _labels),
                (_sheet, _take, _merged),
                (_sheet, _take, f"{_cue_a}={_voices[0]}"),
            )
        )


def _cases(rng, count, *, branch=None):
    pool = (
        [row for rows in _ROWS.values() for row in rows]
        if branch is None
        else _ROWS[branch]
    )
    yield from rng.sample(pool, count)


def _audits(rng, count):
    for row in rng.sample(_ROWS["supported"], count):
        sheet, take = row["sheet"], row["take"]
        yield {**row, "copy": _COPIES[sheet, take], "labels": _script(sheet)["labels"]}


_EDIT = User(
    (
        "Compare cue sheet {sheet} with recording {take}. Patch and verify a local caption copy only if both sources agree on the labels. Don’t turn mere overlap into an ensemble label.",
        "For sheet {sheet} and take {take}, separate parallel speech from genuine unison. If the exact recording supports all script labels, save and verify them locally; otherwise hold.",
        "Use script {sheet} and recorded take {take} to resolve solo and ensemble captions. Make and check a working copy only when the matching sources settle both cues.",
    )
)
_SHEET = Parameter(("sheet", "cue_sheet"))
_TAKE = Parameter(("take", "recording_ref"))
_LABELS = Parameter(("labels", "cue_label_pairs"))
_COPY = Parameter(("copy", "caption_copy"))
_SCRIPT = Call("script", save_as="script", sheet="{sheet}")
_AUDIO_CALL = Call("audio", save_as="audio", take="{take}")

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("script", _script),
        ("audio", _audio),
        ("overlap", _overlap),
        ("save", _save),
        ("check", _check),
    )
}

SCHEMA = Schema(
    "theater_caption_speaker_label_ensemble",
    (
        Tool(
            "script",
            ("read_scripted_speakers", "open_dialogue_cue_sheet"),
            (
                "Read scripted cue times, words and speakers.",
                "Fetch intended speakers for the scripted cues.",
            ),
            (_SHEET,),
        ),
        Tool(
            "audio",
            ("read_recorded_voice_log", "inspect_take_speech"),
            (
                "Read the sourced take, heard words and solo or unison voices.",
                "Fetch independent recorded speech observations.",
            ),
            (_TAKE,),
        ),
        Tool(
            "overlap",
            ("intersect_caption_cues", "read_cue_timing_overlap"),
            (
                "Find shared time between half-open caption spans only.",
                "Compare cue timing without deciding speaker labels.",
            ),
            (_SHEET,),
        ),
        Tool(
            "save",
            ("write_local_caption_labels", "stage_speaker_labels"),
            (
                "Save exact cue labels in a local copy for one take.",
                "Stage the supported labels offline against the sheet and recording.",
            ),
            (_SHEET, _TAKE, _LABELS),
        ),
        Tool(
            "check",
            ("verify_caption_label_copy", "compare_saved_speaker_map"),
            (
                "Compare a copy’s saved labels and source identity to expected values.",
                "Read back cue labels under the expected sheet and take.",
            ),
            (_COPY, _SHEET, _TAKE, _LABELS),
        ),
    ),
    (
        Task(
            "script_intent",
            (
                (
                    User(
                        (
                            "What speaker labels are intended in script {sheet}?",
                            "Read the script labels and lines from {sheet}, no audio review.",
                            "Show me the written cue-to-speaker assignments for {sheet}.",
                        )
                    ),
                    _SCRIPT,
                    Assistant(
                        (
                            "Script seconds: {script.cues}. Intended labels: {script.labels}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observed_voices",
            (
                (
                    User(
                        (
                            "Read the listening log filed under take {take}; which recording and voices does it actually describe?",
                            "What was heard in the recording log for {take}? Do not infer from the script.",
                            "Show the actual take ID and solo or group observations in the audio record for {take}.",
                        )
                    ),
                    _AUDIO_CALL,
                    Assistant(("The log describes {audio.take}: {audio.heard}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "time_only",
            (
                (
                    User(
                        (
                            "Do the half-open cue spans on {sheet} overlap, and exactly where? Ignore speaker identity.",
                            "Read cue timing for {sheet} and give their intersection only; no relabeling.",
                            "On {sheet}, give the overlap in seconds, if any. A shared boundary doesn’t count.",
                        )
                    ),
                    Call("overlap", sheet="{sheet}"),
                    Assistant(
                        (
                            "[Start, end) seconds: {result.cues}. Overlap: {result.overlap}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "apply_supported",
            (
                (
                    _EDIT,
                    _SCRIPT,
                    _AUDIO_CALL,
                    Call(
                        "save",
                        save_as="saved",
                        sheet="{sheet}",
                        take="{take}",
                        labels="{script.labels}",
                    ),
                    Call(
                        "check",
                        copy="{saved.copy}",
                        sheet="{sheet}",
                        take="{take}",
                        labels="{script.labels}",
                    ),
                    Assistant(
                        (
                            "{classification}. Local copy {saved.copy}: {result.finding}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="supported"),
        ),
        Task(
            "hold_disputed",
            (
                (
                    _EDIT,
                    _SCRIPT,
                    _AUDIO_CALL,
                    Assistant(
                        (
                            "No labels changed: the script calls for {script.labels}, but take {audio.take} has {audio.heard}. They disagree on who speaks.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="disputed"),
        ),
        Task(
            "hold_wrong_take",
            (
                (
                    _EDIT,
                    _SCRIPT,
                    _AUDIO_CALL,
                    Assistant(
                        (
                            "No labels changed. The audio log describes {audio.take}, not {take}; it cannot corroborate labels for the requested take.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="other take"),
        ),
        Task(
            "verify_copy",
            (
                (
                    User(
                        (
                            "Verify copy {copy} against sheet {sheet}, take {take}, and labels {labels}.",
                            "Read back {copy}: expected source is {sheet}/{take} and expected labels are {labels}.",
                            "Does caption copy {copy} contain exactly {labels} for {sheet}, take {take}? Don’t change it.",
                        )
                    ),
                    Call(
                        "check",
                        copy="{copy}",
                        sheet="{sheet}",
                        take="{take}",
                        labels="{labels}",
                    ),
                    Assistant(("{result.finding}. No changes made.",)),
                ),
            ),
            _audits,
        ),
    ),
    offer_all_tools=True,
)
