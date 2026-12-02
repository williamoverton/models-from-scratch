"""Keep transcript-derived topic marks separate from time-grid proposals."""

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


MAX_CLIP_SECONDS = 216


def _clips():
    rng = Random(8026)
    rows = {}
    for i, key in enumerate(rng.sample(range(1000, 10000), 600)):
        duration = rng.randint(36, MAX_CLIP_SECONDS)
        incomplete = i % 3 == 1
        transcript_end = rng.randint(20, duration - 1) if incomplete else duration
        if i % 3 == 2:
            mark_count = 0
        else:
            mark_count = rng.randint(0 if incomplete else 1, 4)
        marks = sorted(rng.sample(range(5, transcript_end - 4), mark_count))
        existing = sorted(rng.sample(range(5, duration - 4), rng.randint(0, 3)))
        rows[f"HV{key}"] = (
            duration,
            transcript_end,
            ", ".join(map(str, marks)),
            ", ".join(map(str, existing)) or "none",
        )
    return rows


CLIPS = _clips()


def _duration(clip):
    return {"seconds": CLIPS[clip][0]}


def _transcript(clip):
    _, end, marks, _ = CLIPS[clip]
    return {"through": end, "topic_seconds": marks or "none"}


def _grid(duration, seconds):
    marks = range(int(seconds), int(duration), int(seconds))
    return {"seconds": ", ".join(map(str, marks)) or "none"}


def _draft(clip, seconds):
    return {"draft_seconds": seconds, "video_changed": False}


def _existing(clip):
    return {"draft_seconds": CLIPS[clip][3]}


def _cases(rng, count, topics=None, grid=None):
    def outcome(row):
        duration, end, marks, _ = row
        if end != duration:
            return "incomplete"
        return "marked" if marks else "continuous"

    pool = tuple(
        clip for clip, row in CLIPS.items() if topics is None or outcome(row) == topics
    )
    for clip in rng.sample(pool, count):
        if grid is None:
            yield {"clip": clip}
        else:
            duration = CLIPS[clip][0]
            step = (
                rng.randrange(30, duration)
                if grid == "nonempty"
                else rng.randint(duration, MAX_CLIP_SECONDS)
            )
            yield {"clip": clip, "step": step}


CLIP = Parameter(("clip", "video"))
LENGTH = Call("duration", clip="{clip}", save_as="media")
TRANSCRIPT = Call("transcript", clip="{clip}", save_as="captions")
TOPIC_REQUEST = User(
    (
        "For {clip}, draft markers at topic changes only if the transcript covers the whole clip. If not, tell me where it stops; don't fill gaps by guessing.",
        "Use the topic transitions in {clip} for marker drafts, not a time grid. Require captions from start to finish before staging anything.",
        "Stage topic-change timestamps in {clip} if its transcript spans the full runtime. Flag any missing tail and leave the draft alone if coverage is incomplete.",
    )
)
INTERVAL_REQUEST = User(
    (
        "In {clip}, draft markers every {step} seconds, starting at {step}s and stopping before the end. Ignore topic breaks.",
        "For {clip}, use a fixed {step}-second grid for a marker draft. Skip zero and the endpoint; no transcript needed.",
        "Stage the multiples of {step}s strictly inside {clip}. These are interval markers, not topic changes.",
    )
)
TOPIC_CHECK = (TOPIC_REQUEST, TRANSCRIPT, LENGTH)
INTERVAL_PLAN = (
    INTERVAL_REQUEST,
    LENGTH,
    Call("grid", duration="{media.seconds}", seconds="{step}", save_as="plan"),
)
DRAFTED = Assistant(
    (
        "Staged markers at {result.draft_seconds} seconds. The video itself is unchanged.",
    )
)

SCHEMA = Schema(
    id="home_video_chapter_boundaries",
    offer_all_tools=True,
    tools=(
        Tool(
            "transcript",
            ("transcript_topics", "caption_boundaries"),
            (
                "Read topic changes in seconds and continuous caption coverage from zero.",
                "Read transcript topic marks and where continuous coverage ends.",
            ),
            (CLIP,),
        ),
        Tool(
            "duration",
            ("media_runtime", "read_clip_length"),
            (
                "Read actual seconds from the media container, not the transcript.",
                "Look up the video runtime in seconds.",
            ),
            (CLIP,),
        ),
        Tool(
            "grid",
            ("interval_marks", "plan_time_grid"),
            (
                "List positive interval multiples strictly below the duration; all in seconds.",
                "Calculate a timestamp grid excluding zero and the duration endpoint.",
            ),
            (
                Parameter(("duration", "runtime_seconds")),
                Parameter(("seconds", "interval_seconds")),
            ),
        ),
        Tool(
            "draft",
            ("stage_video_markers", "draft_chapters"),
            (
                "Stage a new draft of comma-separated marker seconds; leave media alone.",
                "Save marker seconds in a new draft without editing the video.",
            ),
            (CLIP, Parameter(("seconds", "marker_seconds"))),
        ),
        Tool(
            "existing",
            ("read_marker_draft", "staged_chapters"),
            (
                "Read the existing marker draft, if any.",
                "List saved draft timestamps without creating markers.",
            ),
            (CLIP,),
        ),
    ),
    tasks=(
        Task(
            "verified_topics",
            (
                TOPIC_CHECK
                + (
                    Call("draft", clip="{clip}", seconds="{captions.topic_seconds}"),
                    DRAFTED,
                ),
            ),
            partial(_cases, topics="marked"),
        ),
        Task(
            "transcript_tail_missing",
            (
                TOPIC_CHECK
                + (
                    Assistant(
                        (
                            "Captions stop at {captions.through}s of {media.seconds}s. I didn't stage topic markers with the tail missing.",
                        )
                    ),
                ),
            ),
            partial(_cases, topics="incomplete"),
        ),
        Task(
            "no_topic_change",
            (
                TOPIC_CHECK
                + (
                    Assistant(
                        (
                            "Captions cover all {media.seconds}s but show no topic changes. I didn't stage any markers.",
                        )
                    ),
                ),
            ),
            partial(_cases, topics="continuous"),
        ),
        Task(
            "interval_markers",
            (
                INTERVAL_PLAN
                + (Call("draft", clip="{clip}", seconds="{plan.seconds}"), DRAFTED),
            ),
            partial(_cases, grid="nonempty"),
        ),
        Task(
            "no_interior_tick",
            (
                INTERVAL_PLAN
                + (
                    Assistant(
                        (
                            "No marker falls before the {media.seconds}s endpoint on a {step}-second grid. Nothing was staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, grid="empty"),
        ),
        Task(
            "transcript_only",
            (
                (
                    User(
                        (
                            "How far do the captions in {clip} actually go? Just read them.",
                            "Report {clip}'s continuous transcript endpoint; don't draft markers.",
                            "Check where the transcript stops in {clip}, without comparing it to the video length.",
                        )
                    ),
                    TRANSCRIPT,
                    Assistant(
                        (
                            "Continuous captions extend from the start to {captions.through}s.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "existing_draft_only",
            (
                (
                    User(
                        (
                            "Show the marker draft already saved for {clip}.",
                            "Which timestamps are currently staged in {clip}? Don't create new ones.",
                            "Check {clip}'s draft markers as they are now, not a fresh chapter plan.",
                        )
                    ),
                    Call("existing", clip="{clip}"),
                    Assistant(("Draft marker seconds: {result.draft_seconds}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "transcript": (direct_case, _transcript),
    "duration": (direct_case, _duration),
    "grid": (direct_case, _grid),
    "draft": (direct_case, _draft),
    "existing": (direct_case, _existing),
}
