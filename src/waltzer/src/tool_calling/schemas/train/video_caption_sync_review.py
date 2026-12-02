from functools import partial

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


def _shift(track, shift_ms):
    return {"draft": f"{track}-preview", "shift_ms": int(shift_ms), "published": False}


def _retime(track, opening_ms, middle_ms, closing_ms):
    return {
        "track": track,
        "adjustments_ms": f"{[-int(value) for value in (opening_ms, middle_ms, closing_ms)]}",
        "method": "align three anchors and inspect intervening cues",
    }


def _gap(source_audio, gap_start_ms, gap_end_ms):
    duration = int(gap_end_ms) - int(gap_start_ms)
    return {
        "source_audio": source_audio,
        "duration_ms": duration,
        "action": "transcribe speech before timing review",
    }


def _manifest(track):
    return {
        "track": track,
        "timebase": "milliseconds from media start",
        "source_audio": f"{track}-audio",
    }


def _verify(track, opening_ms, middle_ms, closing_ms, tolerance_ms):
    errors = tuple(abs(int(value)) for value in (opening_ms, middle_ms, closing_ms))
    return {
        "within_limit": "yes" if max(errors) <= int(tolerance_ms) else "no",
        "worst_ms": max(errors),
        "track": track,
    }


def _cases(rng, count, mode):
    for _ in range(count):
        offset = rng.choice((-1, 1)) * rng.randrange(160, 701, 20)
        opening = middle = closing = offset
        start = rng.randrange(12_000, 47_000, 500)
        end = start + rng.randrange(1_500, 5_001, 500)
        coverage = "All speech has captions."
        if mode == "retime":
            step = rng.choice((-1, 1)) * rng.randrange(140, 241, 20)
            middle += step
            closing += 2 * step + rng.choice((-60, 40, 80))
        elif mode == "gap":
            coverage = f"Speech is uncaptioned from {start} ms to {end} ms; anchors are outside the gap."
        elif mode == "manifest":
            coverage = "Speech coverage has not been checked."
        elif mode == "verify":
            opening, middle, closing = (rng.randrange(-100, 101, 10) for _ in range(3))
        anchors = f"opening {opening}, middle {middle}, closing {closing}"
        offset_range = (
            "not checked"
            if mode == "manifest"
            else f"min {min(opening, middle, closing)}, max {max(opening, middle, closing)}"
        )
        yield {
            "track": f"CT-{rng.randrange(10000, 99999)}",
            "opening_ms": str(opening),
            "middle_ms": str(middle),
            "closing_ms": str(closing),
            "shift_ms": str(-offset),
            "gap_start_ms": str(start),
            "gap_end_ms": str(end),
            "coverage": coverage,
            "anchors": "not sampled" if mode == "manifest" else anchors,
            "offset_range": offset_range,
            "tolerance_ms": str(rng.choice((50, 75, 100))),
        }


REVIEW = User(
    (
        "Review {track}: {coverage} Caption minus audio (ms), anchors: {anchors}; all cue boundaries: {offset_range}. Stage only if one shift fixes it; otherwise advise.",
        "Can you triage {track}? {coverage} Caption minus audio (ms): {anchors}. Full cue-boundary audit: {offset_range}. Preview only a uniform fix; don't publish.",
        "Before release, check {track}. Caption minus audio (ms): {anchors}; every cue start and end: {offset_range}. {coverage} Draft only if one shift fixes it; otherwise advise.",
    )
)
TRACK = Parameter(("track", "caption_ref"))
ANCHORS = (
    Parameter(("opening_ms", "start_offset_ms")),
    Parameter(("middle_ms", "mid_offset_ms")),
    Parameter(("closing_ms", "end_offset_ms")),
)
ANCHOR_ARGS = {
    "opening_ms": "{opening_ms}",
    "middle_ms": "{middle_ms}",
    "closing_ms": "{closing_ms}",
}

SCHEMA = Schema(
    id="video_caption_sync_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "shift",
            ("stage_caption_shift", "preview_uniform_retime"),
            (
                "Create an unpublished caption preview by adding the same signed milliseconds to every cue.",
                "Stage a caption copy with a single signed millisecond correction; never publish it.",
            ),
            (TRACK, Parameter(("shift_ms", "add_to_cues_ms"))),
        ),
        Tool(
            "retime",
            ("plan_anchor_alignment", "map_caption_drift"),
            (
                "Plan local corrections from opening, middle and closing caption-minus-audio offsets in ms.",
                "Convert three signed millisecond offsets to an anchor-based retiming plan without editing.",
            ),
            (TRACK, *ANCHORS),
        ),
        Tool(
            "gap",
            ("scope_missing_captions", "plan_caption_coverage"),
            (
                "Scope transcription on a source audio reference for a known uncaptioned span in ms.",
                "Prepare a coverage repair note using the source audio and start and end milliseconds; do not edit cues.",
            ),
            (
                Parameter(("source_audio", "audio_ref")),
                Parameter(("gap_start_ms", "first_missing_ms")),
                Parameter(("gap_end_ms", "end_of_gap_ms")),
            ),
        ),
        Tool(
            "manifest",
            ("read_caption_manifest", "lookup_caption_assets"),
            (
                "Find the source audio reference and timebase for a caption track before taking measurements.",
                "Read which audio reference and media clock to use for a track; does not measure sync.",
            ),
            (TRACK,),
        ),
        Tool(
            "verify",
            ("verify_sampled_sync", "check_caption_tolerance"),
            (
                "Compare absolute opening, middle and closing offset samples with an inclusive ms tolerance.",
                "Check three measured residuals against a maximum absolute error in milliseconds.",
            ),
            (TRACK, *ANCHORS, Parameter(("tolerance_ms", "limit_ms"))),
        ),
    ),
    tasks=(
        Task(
            "anchor_review_a",
            (
                (
                    REVIEW,
                    Call("shift", track="{track}", shift_ms="{shift_ms}"),
                    Assistant(
                        (
                            "Staged {result.draft} with a {result.shift_ms} ms shift. Nothing published.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="shift"),
        ),
        Task(
            "anchor_review_b",
            (
                (
                    REVIEW,
                    Call("retime", track="{track}", **ANCHOR_ARGS),
                    Assistant(
                        (
                            "The offset varies. Opening, middle and closing corrections in ms: {result.adjustments_ms}. Next: {result.method}. No preview staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="retime"),
        ),
        Task(
            "anchor_review_c",
            (
                (
                    REVIEW,
                    Call("manifest", save_as="assets", track="{track}"),
                    Call(
                        "gap",
                        source_audio="{assets.source_audio}",
                        gap_start_ms="{gap_start_ms}",
                        gap_end_ms="{gap_end_ms}",
                    ),
                    Assistant(
                        (
                            "A shift cannot restore the missing {result.duration_ms} ms from {result.source_audio}. Next: {result.action}. No preview staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="gap"),
        ),
        Task(
            "anchor_review_d",
            (
                (
                    REVIEW,
                    Call("manifest", track="{track}"),
                    Assistant(
                        (
                            "Use {result.source_audio} to check speech coverage and measure every cue boundary's offset in {result.timebase}. No preview staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="manifest"),
        ),
        Task(
            "measure_residual",
            (
                (
                    User(
                        (
                            "For {track}, check these caption-minus-audio offsets in ms: {anchors}. Limit: {tolerance_ms} ms absolute at every anchor. Do not edit.",
                            "Do all three samples for {track} fit within ±{tolerance_ms} ms? Caption minus audio in ms: {anchors}.",
                            "Spot-check {track} with a {tolerance_ms} ms absolute limit. Residual errors (ms): {anchors}. Just report the result.",
                        )
                    ),
                    Call(
                        "verify",
                        track="{track}",
                        tolerance_ms="{tolerance_ms}",
                        **ANCHOR_ARGS,
                    ),
                    Assistant(
                        (
                            "All three within {tolerance_ms} ms: {result.within_limit}. Worst absolute residual: {result.worst_ms} ms.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="verify"),
        ),
    ),
)

SIMULATIONS = {
    "shift": (direct_case, _shift),
    "retime": (direct_case, _retime),
    "gap": (direct_case, _gap),
    "manifest": (direct_case, _manifest),
    "verify": (direct_case, _verify),
}
