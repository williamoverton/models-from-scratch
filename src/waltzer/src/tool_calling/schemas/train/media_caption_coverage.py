from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        names = rng.sample(("V1", "V2", "V3", "V4", "V5", "V6"), 3)
        language, other = rng.sample(("English", "French", "Spanish", "German"), 2)
        missing = rng.randrange(3)
        rows = [
            (name, (other,) if i == missing else (language, other))
            for i, name in enumerate(names)
        ]
        yield {
            "language": language,
            "rows": rows,
            "videos": "; ".join(
                f"{name}: {', '.join(languages)}" for name, languages in rows
            ),
        }


def prepare(*, task_id, case):
    video = next(
        name for name, languages in case["rows"] if case["language"] not in languages
    )
    return Decision(fields=case, arguments={"video": video})


def resolve(video):
    return f"Flagged video: {video}."


CAPTION_LANGUAGES = ("English", "French", "Spanish", "German")
CAPTION_FORMATS = {
    "V1": ("WebVTT",),
    "V2": ("SubRip", "WebVTT"),
    "V3": (),
    "V4": ("TTML",),
    "V5": ("SubRip",),
    "V6": ("TTML", "WebVTT"),
}
CHANNEL_DEFAULTS = {
    "CH-101": "English",
    "CH-202": "Spanish",
    "CH-303": "German",
    "CH-404": "French",
}


def language_count_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(tuple(CAPTION_FORMATS), rng.randint(3, 6))
        language = rng.choice(CAPTION_LANGUAGES)
        rows = []
        for video_id in ids:
            languages = rng.sample(CAPTION_LANGUAGES, rng.randint(1, 3))
            rows.append(f"{video_id}: {', '.join(languages)}")
        yield {"language": language, "videos": "; ".join(rows)}


def resolve_language_count(videos, language):
    caption_lists = (row.split(":", 1)[1] for row in videos.split(";"))
    return str(
        sum(
            language in {value.strip() for value in captions.split(",")}
            for captions in caption_lists
        )
    )


def file_formats_cases(rng, count):
    for _ in range(count):
        yield {"video_id": rng.choice(tuple(CAPTION_FORMATS))}


def resolve_file_formats(video_id):
    return ", ".join(CAPTION_FORMATS[video_id]) or "none"


def badge_cases(rng, count):
    for _ in range(count):
        yield {"language": rng.choice(CAPTION_LANGUAGES)}


def resolve_badge(language):
    return f"{language} captions unavailable"


def channel_default_cases(rng, count):
    for _ in range(count):
        yield {"channel_id": rng.choice(tuple(CHANNEL_DEFAULTS))}


def resolve_channel_default(channel_id):
    return CHANNEL_DEFAULTS[channel_id]


SCHEMA = Schema(
    id="media_caption_coverage",
    tools=(
        Tool(
            id="media_caption_coverage",
            names=(
                "flag_video_missing_captions",
                "mark_video_for_captioning",
                "flag_video_for_captioning",
                "mark_video_missing_captions",
                "record_captioning_flag",
                "flag_selected_video",
                "mark_selected_video_for_captions",
                "record_video_caption_flag",
                "flag_caption_work_item",
                "mark_video_caption_needed",
            ),
            descriptions=(
                "Flag a video by identifier.",
                "Mark the named video for captioning.",
                "Flag the selected video ID for captioning.",
                "Record a captioning flag for the supplied video identifier.",
                "Mark the specified video as needing captions.",
                "Flag the named video for caption work.",
                "Record that the selected video needs captioning.",
                "Mark a video identified by ID for captioning.",
                "Flag the given video identifier as needing captions.",
                "Record the selected video as a captioning work item.",
            ),
            parameters=(Parameter(names=("video", "video_id")),),
        ),
        Tool(
            id="list_caption_file_formats",
            names=("list_caption_file_formats",),
            descriptions=("List the caption file formats for a video asset.",),
            parameters=(Parameter(("video_id",)),),
        ),
        Tool(
            id="count_videos_with_caption_language",
            names=("count_videos_with_caption_language",),
            descriptions=(
                "Return how many videos have a caption language, without identifying individual videos.",
            ),
            parameters=(Parameter(("videos",)), Parameter(("language",))),
        ),
        Tool(
            id="preview_missing_caption_badge",
            names=("preview_missing_caption_badge",),
            descriptions=(
                "Render a sample missing-caption badge without flagging a video.",
            ),
            parameters=(Parameter(("language",)),),
        ),
        Tool(
            id="lookup_default_subtitle_language",
            names=("lookup_default_subtitle_language",),
            descriptions=(
                "Read the preferred subtitle language recorded for a channel.",
            ),
            parameters=(Parameter(("channel_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="coverage",
            traces=(
                (
                    User(
                        (
                            "Each video's caption languages are listed: {videos}. Flag the video missing {language} captions.",
                            "Caption tracks: {videos}. Mark the video that does not have a {language} track.",
                            "Which video needs {language} captions? Flag it based on these tracks: {videos}.",
                            "Review the caption languages ({videos}) and flag the video without {language}.",
                            "From {videos}, mark the video missing a {language} caption track.",
                            "Please flag the video requiring {language} captions: {videos}.",
                            "The available caption tracks are {videos}. Identify and flag the video lacking {language}.",
                            "Check {videos} for {language} caption coverage and mark the video that lacks it.",
                            "One of these videos has no {language} captions: {videos}. Flag that video.",
                            "Using the listed caption languages, {videos}, mark the video that needs a {language} track.",
                            "Flag the video without captions in {language}; the tracks are {videos}.",
                            "For captioning in {language}, which video should be flagged? Available tracks: {videos}.",
                        )
                    ),
                    Call("media_caption_coverage"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="language_count",
            traces=(
                (
                    User(
                        (
                            "How many videos in this caption inventory already have {language} captions? Give a count without flagging anything: {videos}.",
                            "In {videos}, tally assets with {language} in their caption list. No changes or video IDs in the answer.",
                        )
                    ),
                    Call("count_videos_with_caption_language"),
                    Assistant(
                        (
                            "Videos with the requested captions: {result}.",
                            "The caption inventory has {result} matching videos.",
                        )
                    ),
                ),
            ),
            cases=language_count_cases,
        ),
        Task(
            id="file_formats",
            traces=(
                (
                    User(
                        (
                            "Which caption file formats are stored for asset {video_id}?",
                            "Show the subtitle file types available for {video_id}, not the languages.",
                        )
                    ),
                    Call("list_caption_file_formats"),
                    Assistant(
                        (
                            "Available caption formats: {result}.",
                            "File formats on record: {result}.",
                        )
                    ),
                ),
            ),
            cases=file_formats_cases,
        ),
        Task(
            id="badge",
            traces=(
                (
                    User(
                        (
                            "Show the unavailable-caption badge for {language}. This is a preview; do not flag a video.",
                            "Mock up the indicator viewers see when {language} captions are missing. Give me the label only.",
                        )
                    ),
                    Call("preview_missing_caption_badge"),
                    Assistant(
                        ("Badge preview: [{result}].", "Example badge: [{result}].")
                    ),
                ),
            ),
            cases=badge_cases,
        ),
        Task(
            id="channel_default",
            traces=(
                (
                    User(
                        (
                            "What subtitle language is set as the default for channel {channel_id}?",
                            "Read the saved language preference for captions on {channel_id}.",
                        )
                    ),
                    Call("lookup_default_subtitle_language"),
                    Assistant(
                        (
                            "Default subtitle language: {result}.",
                            "The channel defaults to {result}.",
                        )
                    ),
                ),
            ),
            cases=channel_default_cases,
        ),
    ),
)


SIMULATIONS = {
    "media_caption_coverage": (prepare, resolve),
    "count_videos_with_caption_language": (direct_case, resolve_language_count),
    "list_caption_file_formats": (direct_case, resolve_file_formats),
    "preview_missing_caption_badge": (direct_case, resolve_badge),
    "lookup_default_subtitle_language": (direct_case, resolve_channel_default),
}
