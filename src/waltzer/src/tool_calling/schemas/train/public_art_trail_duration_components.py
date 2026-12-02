"""Count common audio once and report unresolved time separately from known time."""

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

CLIPS = (
    "welcome",
    "materials",
    "voices",
    "process",
    "detail",
    "context",
    "maker",
    "conservation",
)
RULE = "Count an audio clip only when catalog and timed playback agree; omit missing or conflicting clips from the known sum."


def _fixtures():
    rng = Random(690128)
    stops, playlists = {}, {}
    for key, ref in zip(
        rng.sample(range(10000, 99999), 300), rng.sample(range(10000, 99999), 300)
    ):
        stop, playlist = f"S{key}", f"Q{ref}"
        standard_count = rng.randint(2, 3)
        extra_count = rng.randint(1, 2)
        clips = rng.sample(CLIPS, standard_count + extra_count)
        standard = clips[:standard_count]
        shared = rng.sample(standard, rng.randrange(3))
        optional = [*shared, *clips[standard_count:]]
        rng.shuffle(standard)
        rng.shuffle(optional)
        catalog, playback = {}, {}
        for clip in clips:
            seconds = rng.randrange(15, 151)
            catalog[clip] = rng.choice((seconds, seconds, seconds, seconds, None))
            playback[clip] = rng.choice(
                (
                    seconds,
                    seconds,
                    seconds,
                    seconds,
                    seconds + rng.randrange(1, 12),
                    None,
                )
            )
        stops[stop] = playlist, tuple(standard), tuple(optional)
        playlists[playlist] = catalog, playback
    return stops, playlists


STOPS, PLAYLISTS = _fixtures()


def _manifest(stop):
    playlist, standard, optional = STOPS[stop]
    return {
        "playlist": playlist,
        "standard": standard,
        "optional": optional,
        "rule": RULE,
    }


def _catalog(playlist):
    return PLAYLISTS[playlist][0]


def _playback(playlist):
    return PLAYLISTS[playlist][1]


def _policy(stop):
    return {"rule": RULE, "scope": "audio, not walking"}


def _outline(stop):
    _, standard, optional = STOPS[stop]
    return {"standard": ", ".join(standard), "optional": ", ".join(optional)}


def _values(times):
    return "; ".join(
        f"{clip}: {'unrecorded' if seconds is None else f'{seconds}s'}"
        for clip, seconds in times.items()
    )


def _cases(rng, count):
    for stop in rng.sample(tuple(STOPS), count):
        playlist, standard, optional = STOPS[stop]
        extra = tuple(clip for clip in optional if clip not in standard)
        catalog, playback = PLAYLISTS[playlist]
        confirmed, unresolved = {}, []
        for clip in (*standard, *extra):
            listed, timed = catalog[clip], playback[clip]
            if listed is None or timed is None:
                unresolved.append(f"{clip}: missing timing")
            elif listed != timed:
                unresolved.append(f"{clip}: {listed}s catalog vs {timed}s playback")
            else:
                confirmed[clip] = listed
        base = sum(confirmed.get(clip, 0) for clip in standard)
        increment = sum(confirmed.get(clip, 0) for clip in extra)
        shared = ", ".join(clip for clip in optional if clip in standard)
        caveat = "; ".join(unresolved)
        yield {
            "stop": stop,
            "playlist": playlist,
            "listed": _values(catalog),
            "timed": _values(playback),
            "summary": f"Known standard: {base}s. Known optional increment: {increment}s. "
            f"Known combined: {base + increment}s. Shared clips: {shared or 'none'} (not counted twice). "
            + (f"Not included: {caveat}." if caveat else "All clip times agree."),
        }


STOP = Parameter(("stop", "stop_id"))
PLAYLIST = Parameter(("playlist", "audio_plan"))


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


SCHEMA = Schema(
    "public_art_trail_duration_components",
    (
        Tool(
            "manifest",
            ("read_stop_audio_plan", "stop_timing_manifest"),
            (
                "Find both sequences, their shared playlist ID and the timing rule.",
                "Read the stop's audio manifest for a duration calculation.",
            ),
            (STOP,),
        ),
        Tool(
            "catalog",
            ("read_catalog_clip_times", "listed_audio_seconds"),
            (
                "Read published seconds for each clip on the playlist.",
                "Get catalog durations, with null for unlisted clips.",
            ),
            (PLAYLIST,),
        ),
        Tool(
            "playback",
            ("read_timed_playback", "measured_clip_seconds"),
            (
                "Read independent playback timings for the playlist.",
                "Get stopwatch seconds from the audio playback log.",
            ),
            (PLAYLIST,),
        ),
        Tool(
            "policy",
            ("read_duration_policy", "stop_audio_counting_rule"),
            (
                "Read the stop's rule for missing or conflicting audio times.",
                "Look up which audio seconds qualify for the known sum.",
            ),
            (STOP,),
        ),
        Tool(
            "outline",
            ("read_listening_outline", "list_stop_sequences"),
            (
                "Show which clips are on the standard and optional sequences, without timing data.",
                "Read the listener-facing outline of both paths.",
            ),
            (STOP,),
        ),
    ),
    (
        _task(
            "known_interpretation_time",
            (
                "For {stop}, how much audio time do we know for standard and for the optional increment? Count shared clips once and apply the stop's timing rule.",
                "Estimate the known listening total at {stop}. Separate the optional add-on, dedupe common audio, and flag clips excluded by the timing rule.",
                "Break down the confirmed audio-only time at {stop}: standard, extra option, and combined without repeats. Use both timing sources.",
            ),
            Call("manifest", stop="{stop}", save_as="plan"),
            Call("catalog", playlist="{plan.playlist}", save_as="listed_times"),
            Call("playback", playlist="{plan.playlist}", save_as="measured_times"),
            Assistant(("{summary} Audio only; this excludes walking.",)),
        ),
        _task(
            "published_times",
            (
                "Give the listed durations for playlist {playlist}, not the timed playback values.",
                "What times are published for individual clips on {playlist}?",
                "Read the catalog seconds for {playlist}; leave blanks as unrecorded.",
            ),
            Call("catalog", playlist="{playlist}"),
            Assistant(("Catalog timings: {listed}.",)),
        ),
        _task(
            "measured_times",
            (
                "What did the playback timing log record for {playlist}?",
                "Read measured clip durations on {playlist}, not the catalog numbers.",
                "I need the stopwatch seconds per clip for playlist {playlist}.",
            ),
            Call("playback", playlist="{playlist}"),
            Assistant(("Measured playback: {timed}.",)),
        ),
        _task(
            "policy_only",
            (
                "What's the rule for conflicting clip durations at {stop}? Don't estimate the time yet.",
                "At {stop}, when can an audio time count toward a known total?",
                "Before computing anything, read the missing-duration policy for {stop}.",
            ),
            Call("policy", stop="{stop}"),
            Assistant(("{result.rule} This is for audio only.",)),
        ),
        _task(
            "outline_only",
            (
                "Which clips are in the standard and optional sequences at {stop}? Skip the durations.",
                "Show both listening outlines for {stop}; I only need the clip order.",
                "Read the clip names for both paths at {stop}, without a time estimate.",
            ),
            Call("outline", stop="{stop}"),
            Assistant(("Standard: {result.standard}. Optional: {result.optional}.",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "manifest": (direct_case, _manifest),
    "catalog": (direct_case, _catalog),
    "playback": (direct_case, _playback),
    "policy": (direct_case, _policy),
    "outline": (direct_case, _outline),
}
