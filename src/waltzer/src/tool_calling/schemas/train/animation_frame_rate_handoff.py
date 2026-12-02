from fractions import Fraction
from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


RATES = ("24000/1001", "24/1", "25/1", "30000/1001", "30/1", "48/1")
# Pairs include both drop/duplicate cadence changes and small fractional pulls.
DELIVERIES = ((0, 1), (1, 0), (2, 1), (3, 4), (4, 3), (5, 1), (1, 5), (1, 2))


def delivery_index(clip):
    return blake2s(clip.encode(), digest_size=1).digest()[0] % len(DELIVERIES)


def clip_fixture(clip):
    number = int(clip[2:])
    source_index, target_index = DELIVERIES[delivery_index(clip)]
    source, target = RATES[source_index], RATES[target_index]
    ratio = Fraction(target) / Fraction(source)
    frames = ratio.denominator * (2 + number // len(DELIVERIES) % 53)
    if ratio.denominator < 10:
        frames *= 12
    return source, target, frames


def seconds(frames, rate):
    return f"{float(frames / Fraction(rate)):.3f}"


def read_header(clip):
    rate, _, frames = clip_fixture(clip)
    return {
        "clip": clip,
        "rate": rate,
        "frames": frames,
        "seconds": seconds(frames, rate),
    }


def editorial_rate(job):
    index = int(job[2:]) % len(DELIVERIES)
    return {"required": RATES[DELIVERIES[index][1]]}


def compare_cadence(current, target, frames):
    ratio = Fraction(target) / Fraction(current)
    return {
        "speed_factor": str(ratio),
        "before": seconds(int(frames), current),
        "after": seconds(int(frames), target),
    }


def resample(clip, target):
    source, _, frames = clip_fixture(clip)
    ideal = frames * Fraction(target) / Fraction(source)
    # Half-up rounding if an exact duration is not representable in whole frames.
    output_frames = int(ideal + Fraction(1, 2))
    return {
        "frames": output_frames,
        "rate": target,
        "seconds": seconds(output_frames, target),
        "source_seconds": seconds(frames, source),
        "exact_duration": output_frames == ideal,
    }


def retime(clip, target):
    source, _, frames = clip_fixture(clip)
    return {
        "frames": frames,
        "rate": target,
        **compare_cadence(source, target, str(frames)),
    }


def cases(target_kind):
    def generate(rng, count):
        for _ in range(count):
            number = rng.randrange(10000, 99000)
            clip = f"AN{number}"
            source, target, frames = clip_fixture(clip)
            if target_kind == "equivalent":
                target = source
            if target_kind in ("conform", "equivalent"):
                rate = Fraction(target)
                factor = rng.choice((2, 3, 5, 7)) if rng.choice((False, True)) else 1
                target = f"{rate.numerator * factor}/{rate.denominator * factor}"
            job_block = number // len(DELIVERIES) + rng.randrange(1, 60)
            job_number = job_block * len(DELIVERIES) + delivery_index(clip)
            yield {
                "clip": clip,
                "job": f"ED{job_number}",
                "source_rate": source,
                "target": target,
                "frames": str(frames),
            }

    return generate


HEADER = Call("header", save_as="header", clip="{clip}")
CONFORM = User(
    (
        "Deliver a simulated {target} fps copy of {clip} by resampling if needed. Preserve its running time; if it already matches, report that without making a copy.",
        "Check {clip} for {target} fps. If it's a different rate, conform a test copy without speeding or slowing the action. If it matches, just confirm.",
        "Does {clip} need a duration-preserving conform to {target} fps? Simulate it only if its current rate differs.",
    )
)

SCHEMA = Schema(
    id="animation_frame_rate_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "header",
            ("read_clip_header", "inspect_clip_cadence"),
            (
                "Read exact stored fps, frame count and duration for a clip.",
                "Inspect the clip's rational rate and runtime without changing it.",
            ),
            (P(("clip", "clip_id")),),
        ),
        Tool(
            "target",
            ("read_editorial_timebase", "get_handoff_rate"),
            (
                "Read the required rational frame rate for an editorial job.",
                "Look up the signed-off destination fps by job ID.",
            ),
            (P(("job", "handoff_job")),),
        ),
        Tool(
            "compare",
            ("preview_speed_pull", "compare_playback_rates"),
            (
                "Calculate runtime and speed change if frame count stays fixed.",
                "Preview one-frame-per-frame playback at a new fps, without making a copy.",
            ),
            (
                P(("current", "source_fps")),
                P(("target", "destination_fps")),
                P(("frames", "frame_count")),
            ),
        ),
        Tool(
            "resample",
            ("simulate_duration_conform", "conform_keep_runtime"),
            (
                "Simulate resampling a clip to target fps while preserving duration to the nearest frame.",
                "Make an offline timing-preserving conform; frame count may change.",
            ),
            (P(("clip", "clip_id")), P(("target", "destination_fps"))),
        ),
        Tool(
            "retime",
            ("simulate_frame_for_frame", "retime_keep_frames"),
            (
                "Simulate changing playback speed at target fps without changing frame count.",
                "Make an offline retime retaining every frame once; runtime changes with fps.",
            ),
            (P(("clip", "clip_id")), P(("target", "destination_fps"))),
        ),
    ),
    tasks=(
        Task(
            "conform_a",
            (
                (
                    CONFORM,
                    HEADER,
                    Call("resample", clip="{header.clip}", target="{target}"),
                    Assistant(
                        (
                            "Simulated conform: {result.frames} frames at {result.rate} fps, still {result.seconds} seconds. Source unchanged.",
                        )
                    ),
                ),
            ),
            cases("conform"),
        ),
        Task(
            "conform_b",
            (
                (
                    CONFORM,
                    HEADER,
                    Assistant(
                        (
                            "{header.rate} and {target} are the same exact rate. {clip} is already compliant; no copy made.",
                        )
                    ),
                ),
            ),
            cases("equivalent"),
        ),
        Task(
            "action_speed",
            (
                (
                    User(
                        (
                            "Simulate a frame-for-frame speed change for {clip} to {target} fps. Keep each frame once, even though runtime changes.",
                            "For {clip}, I want a {target} fps speed pull, not a duration-preserving conform. Simulate it with all frames intact.",
                            "Run a test retime of {clip}: play the original frame count at {target} fps, with no frame resampling.",
                        )
                    ),
                    Call("retime", clip="{clip}", target="{target}"),
                    Assistant(
                        (
                            "At {result.rate} fps, all {result.frames} frames are retained. Runtime goes from {result.before} to {result.after} seconds; playback speed is {result.speed_factor}×.",
                        )
                    ),
                ),
            ),
            cases("delivery"),
        ),
        Task(
            "header_check",
            (
                (
                    User(
                        (
                            "The timeline display rounds the fps. What exact rate and frame count are stored in {clip}? Leave the clip as is.",
                            "Read the header of {clip}: I need the rational fps and number of frames, not a conversion.",
                            "Can you confirm the encoded timebase and frame count of {clip} without touching it?",
                        )
                    ),
                    HEADER,
                    Assistant(
                        (
                            "Stored: {header.rate} fps and {header.frames} frames ({header.seconds} seconds).",
                        )
                    ),
                ),
            ),
            cases("delivery"),
        ),
        Task(
            "change_request",
            (
                (
                    User(
                        (
                            "{clip} needs to end up at {target} fps. Can you handle this?",
                            "Could you change {clip} to {target} fps for delivery?",
                            "We need {clip} at {target} fps. Please take a look at changing it.",
                        )
                    ),
                    HEADER,
                    Assistant(
                        (
                            "{clip} is {header.rate} fps now. Should I preserve its {header.seconds}-second runtime by resampling, or keep each frame once and let the speed change? I haven't made a copy.",
                        )
                    ),
                ),
            ),
            cases("delivery"),
        ),
        Task(
            "editorial_preview",
            (
                (
                    User(
                        (
                            "Editorial job {job} has the destination rate. For this {frames}-frame shot at {source_rate} fps, preview the runtime there if every frame is kept. No copy.",
                            "Check the required fps in {job}. How long would {frames} frames from {source_rate} fps run at that rate? Estimate only, keep the frame count fixed.",
                            "At the approved rate for {job}, what would be the runtime of {frames} frames? They currently play at {source_rate} fps. Just compare playback; don't render.",
                        )
                    ),
                    Call("target", save_as="editorial", job="{job}"),
                    Call(
                        "compare",
                        current="{source_rate}",
                        target="{editorial.required}",
                        frames="{frames}",
                    ),
                    Assistant(
                        (
                            "{editorial.required} fps plays those frames in {result.after} seconds instead of {result.before}, at {result.speed_factor}× speed. No copy made.",
                        )
                    ),
                ),
            ),
            cases("delivery"),
        ),
        Task(
            "brief_lookup",
            (
                (
                    User(
                        (
                            "What exact fps has editorial requested in {job}? No clip operations.",
                            "Read the signed-off delivery rate for {job}; don't inspect a clip.",
                            "I only need the rational fps in the editorial brief for {job}.",
                        )
                    ),
                    Call("target", job="{job}"),
                    Assistant(
                        ("The signed-off timebase for {job} is {result.required} fps.",)
                    ),
                ),
            ),
            cases("delivery"),
        ),
    ),
)

SIMULATIONS = {
    "header": (direct_case, read_header),
    "target": (direct_case, editorial_rate),
    "compare": (direct_case, compare_cadence),
    "resample": (direct_case, resample),
    "retime": (direct_case, retime),
}
