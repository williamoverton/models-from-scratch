"""Use measured file extent and the timed cue's overlap accounting policy."""

from functools import cache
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


_OUTCOMES = (
    "deduct",
    "count",
    "start_bound",
    "end_bound",
    "no_end",
    "outside",
    "overlap_cap",
)


@cache
def _catalog():
    rng = Random(120229)
    cues, files, rules = {}, {}, {}
    cohorts = {kind: [] for kind in _OUTCOMES}
    extents = rng.sample(range(12351, 72352), 400)
    size = len(extents) * len(cohorts)
    keys = iter(rng.sample(range(10000, 99999), size))
    media = iter(rng.sample(range(10000, 99999), size))
    overlaps = rng.sample(range(103, 2512), len(extents))
    used_starts = set()
    for index, (extent, overlap) in enumerate(zip(extents, overlaps)):
        start = rng.randint(773, extent // 3)
        while start in used_starts:
            start = rng.randint(773, extent // 3)
        used_starts.add(start)
        end = extent - rng.randint(777, extent // 4)
        for kind in _OUTCOMES:
            segment, file = f"G{next(keys)}", f"F{next(media)}"
            cue_in = (
                -start
                if kind == "start_bound"
                else extent + start
                if kind == "outside"
                else start
            )
            cue_out, measured = end, extent
            if kind == "no_end":
                cue_out = "unset"
            elif kind == "end_bound":
                # Change just the cue-out or just the file extent, not both.
                if index % 2:
                    measured = end - overlap
                else:
                    cue_out = 2 * extent - end
            cues[segment] = {"file": file, "in_ms": cue_in, "out_ms": cue_out}
            files[file] = {"extent_ms": measured}
            rules[segment] = {
                "mode": "count_full" if kind == "count" else "deduct_overlap",
                "overlap_ms": min(extent, end - start + overlap)
                if kind == "overlap_cap"
                else overlap,
            }
            cohorts[kind].append(segment)
    return cues, files, rules, cohorts


def cue_range(segment):
    return _catalog()[0][segment]


def file_extent(file):
    return _catalog()[1][file]


def overlap_rule(segment):
    return _catalog()[2][segment]


def _seconds(ms):
    whole, remainder = divmod(ms, 1000)
    return f"{whole}.{remainder:03d}"


def _contribution(cue, extent, rule):
    start = min(extent, max(0, cue["in_ms"]))
    end = min(extent, max(0, cue["out_ms"]))
    span = max(0, end - start)
    deducted = min(span, rule["overlap_ms"]) if rule["mode"] == "deduct_overlap" else 0
    return {
        "start": start,
        "end": end,
        "deducted": deducted,
        "seconds": _seconds(span - deducted),
    }


def _cases(rng, count, kind="deduct", alternate=None):
    cues, files, rules, cohorts = _catalog()
    pool = (
        cohorts[kind]
        if alternate is None
        else cohorts[kind][::2] + cohorts[alternate][1::2]
    )
    for segment in rng.sample(pool, count):
        cue = cues[segment]
        file = cue["file"]
        extent = files[file]["extent_ms"]
        result = (
            {}
            if cue["out_ms"] == "unset"
            else _contribution(cue, extent, rules[segment])
        )
        yield {"segment": segment, "file": file, **result}


_AUDIT = User(
    (
        "How many seconds does {segment} add to the rundown after trimming and overlap? Use the file's actual extent.",
        "Work out {segment}'s playable contribution, not its raw file duration. Keep millisecond precision.",
        "Calculate the time budget for {segment} from its bounded cues and overlap policy. Flag missing evidence.",
    )
)
_CUES = Call("cue", save_as="cues", segment="{segment}")
_FILE = Call("file", save_as="media", file="{cues.file}")
_RULE = Call("rule", save_as="policy", segment="{segment}")
_SPAN = "Bounded span: {start}–{end} ms."
_NET = "Net contribution: {seconds} s."
_FINDING = {
    "deduct": f"{_SPAN} Deduct {{deducted}} ms of overlap. {_NET}",
    "count": f"{_SPAN} The rule counts the full span without deducting overlap. {_NET}",
    "start_bound": f"Cue-in is before the file begins, so it starts at 0 ms. {_SPAN} Deduct {{deducted}} ms. {_NET}",
    "end_bound": f"Cue-out is beyond EOF, so use the measured extent. {_SPAN} Deduct {{deducted}} ms. {_NET}",
    "no_end": "Cue-out is unset. File extent isn't a substitute for the missing trim point, so the contribution is unknown.",
    "outside": f"The bounded cue-in is after cue-out, leaving no playable span. {_NET}",
    "overlap_cap": f"{_SPAN} The overlap covers the whole bounded span; cap the deduction at {{deducted}} ms. {_NET}",
}


def _audit(kind):
    reads = (_CUES,) if kind == "no_end" else (_CUES, _FILE, _RULE)
    return Task(
        kind,
        ((_AUDIT, *reads, Assistant((_FINDING[kind],))),),
        lambda rng, count: _cases(rng, count, kind),
    )


SCHEMA = Schema(
    id="radio_segment_duration_basis",
    tools=(
        Tool(
            "cue",
            ("cue_range", "segment_trim"),
            (
                "Read file reference and stored cue points; unset means unknown.",
                "Look up an edit's cue-in and cue-out in ms.",
            ),
            (Parameter(("segment", "edit")),),
        ),
        Tool(
            "file",
            ("file_extent", "measured_duration"),
            (
                "Read measured playable file extent in ms.",
                "Measure the file boundary from the media record.",
            ),
            (Parameter(("file", "media_id")),),
        ),
        Tool(
            "rule",
            ("overlap_rule", "mix_accounting"),
            (
                "Read overlap and whether to deduct it up to the bounded span.",
                "Look up overlap ms and whether the rundown counts the full span.",
            ),
            (Parameter(("segment", "edit")),),
        ),
        Tool(
            "wave",
            ("waveform_peaks", "file_peak_levels"),
            (
                "Read waveform peak levels for a source file.",
                "Look up source metering data.",
            ),
            (Parameter(("file", "media_id")),),
        ),
        Tool(
            "notes",
            ("edit_notes", "segment_comments"),
            (
                "Read producer notes on a segment.",
                "Look up editorial comments, not measured timing.",
            ),
            (Parameter(("segment", "edit")),),
        ),
    ),
    tasks=(
        *(_audit(kind) for kind in _OUTCOMES),
        Task(
            "raw_file",
            (
                (
                    User(
                        (
                            "How long is the source file {file} itself, before trims and crossfades? Give milliseconds.",
                            "Read the measured extent in ms of media file {file}.",
                            "Just give the raw file length for {file}, in milliseconds.",
                        )
                    ),
                    Call("file", save_as="media", file="{file}"),
                    Assistant(("File {file} is {media.extent_ms} ms long.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stored_points",
            (
                (
                    User(
                        (
                            "Before I decide on recutting {segment}, read its cue points. Don't change them.",
                            "What points are stored for {segment}? Leave the edit untouched.",
                            "Read the logged cue-in and cue-out for {segment}, not the computed runtime.",
                        )
                    ),
                    _CUES,
                    Assistant(
                        (
                            "Stored points (ms): cue-in {cues.in_ms}; cue-out {cues.out_ms}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, alternate="no_end"),
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "How is {segment}'s overlap accounted for? I only need the mix policy.",
                            "Read the overlap rule for {segment}, without measuring the file.",
                            "Which overlap setting applies to {segment}, and what overlap does it specify?",
                        )
                    ),
                    _RULE,
                    Assistant(
                        (
                            "The setting is {policy.mode}, with {policy.overlap_ms} ms of overlap.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, alternate="count"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "cue": (direct_case, cue_range),
    "file": (direct_case, file_extent),
    "rule": (direct_case, overlap_rule),
}
