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


THEMES = (
    "making",
    "people",
    "materials",
    "design",
    "trade",
    "ritual",
    "restoration",
    "landscape",
)
LANGUAGES = (
    "Arabic",
    "Dutch",
    "English",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Polish",
    "Portuguese",
    "Spanish",
    "Turkish",
)


def exits_for(stop):
    rng = Random(f"guide links:{stop}")
    themes = rng.sample(THEMES, rng.choice((2, 3)))
    clips = rng.sample(range(1000000, 10000000), len(themes))
    return {theme: f"A-{clip}" for theme, clip in zip(themes, clips)}


def published_seconds(segment, locale):
    rng = Random(f"editorial:{segment}:{locale}")
    return rng.randint(34, 128) if rng.randrange(5) >= 2 else None


# The kiosk snapshot can be missing a published clip or retain a withdrawn one.
def is_cached(segment, locale):
    available = published_seconds(segment, locale) is not None
    drifted = Random(f"kiosk snapshot:{segment}:{locale}").randrange(4) == 0
    return available != drifted


def saved_settings(profile):
    rng = Random(f"visitor card:{profile}")
    return rng.choice(THEMES), rng.choice(LANGUAGES)


def route(stop, theme):
    exits = exits_for(stop)
    if theme == "all":
        return {
            "choices": "; ".join(
                f"{name} → {segment}" for name, segment in exits.items()
            )
        }
    return {"next": exits[theme]}


def catalog(segment, locale):
    seconds = published_seconds(segment, locale)
    if seconds is None:
        return {"published": "no", "runtime": "No published recording."}
    return {"published": "yes", "runtime": f"{seconds} seconds."}


def queue(stop, segment, locale):
    if (
        segment not in exits_for(stop).values()
        or published_seconds(segment, locale) is None
    ):
        return "rejected"
    return "queued"


def preferences(profile):
    theme, locale = saved_settings(profile)
    return {"theme": theme, "locale": locale}


def cache(segment, locale):
    return {"cached": "yes" if is_cached(segment, locale) else "no"}


def cases(rng, count, published=None):
    for _ in range(count):
        while True:
            stop = f"G-{rng.randrange(1000000, 10000000)}"
            exits = exits_for(stop)
            theme = rng.choice(tuple(exits))
            segment = exits[theme]
            locale = rng.choice(LANGUAGES)
            available = published_seconds(segment, locale) is not None
            if published is None or published == available:
                break
        while True:
            profile = f"C-{rng.randrange(1000000, 10000000)}"
            if saved_settings(profile)[0] in exits:
                break
        yield {
            "stop": stop,
            "theme": theme,
            "segment": segment,
            "locale": locale,
            "profile": profile,
            "match": "agree" if available == is_cached(segment, locale) else "disagree",
        }


def playable_cases(rng, count):
    return cases(rng, count, published=True)


def missing_cases(rng, count):
    return cases(rng, count, published=False)


CHOOSE = User(
    (
        "I'm at {stop}. Queue the next {theme} segment in {locale} only if published. Don't skip ahead or switch languages.",
        "After {stop}, use the direct {theme} branch in {locale}. Add it to the queue only if that recording exists; otherwise stay put.",
        "Queue just the allowed {theme} follow-up to {stop} in {locale}. If its audio is missing, don't substitute another clip.",
    )
)
FIND_EXIT = Call("route", save_as="exits", stop="{stop}", theme="{theme}")
FIND_CLIP = Call("catalog", save_as="clip", segment="{exits.next}", locale="{locale}")


SCHEMA = Schema(
    id="museum_audio_guide_branch_choice",
    tools=(
        Tool(
            "route",
            ("guide_exits", "allowed_next_stops"),
            (
                "Read direct exits for a theme, or all exits.",
                "Get allowed successors by theme; use all to list them.",
            ),
            (Parameter(("stop", "current_stop")), Parameter(("theme", "branch_theme"))),
        ),
        Tool(
            "catalog",
            ("audio_catalog", "published_clip"),
            (
                "Check editorial audio availability and duration.",
                "Read publication status for a segment and language.",
            ),
            (Parameter(("segment", "clip_stop")), Parameter(("locale", "language"))),
        ),
        Tool(
            "queue",
            ("queue_guide_segment", "enqueue_audio"),
            (
                "Queue one published direct successor.",
                "Add audio for a legal next stop to the demo player.",
            ),
            (
                Parameter(("stop", "from_stop")),
                Parameter(("segment", "next_stop")),
                Parameter(("locale", "language")),
            ),
        ),
        Tool(
            "preferences",
            ("visitor_preferences", "read_guide_profile"),
            (
                "Read a visitor's saved theme and language.",
                "Look up guide preferences without starting playback.",
            ),
            (Parameter(("profile", "visitor_card")),),
        ),
        Tool(
            "cache",
            ("kiosk_audio_cache", "inspect_local_clip"),
            (
                "Check whether a clip is on the kiosk.",
                "Read local cache presence, not publication.",
            ),
            (Parameter(("segment", "clip_stop")), Parameter(("locale", "language"))),
        ),
    ),
    tasks=(
        Task(
            "queue_published",
            (
                (
                    CHOOSE,
                    FIND_EXIT,
                    FIND_CLIP,
                    Call(
                        "queue",
                        stop="{stop}",
                        segment="{exits.next}",
                        locale="{locale}",
                    ),
                    Assistant(("{exits.next} in {locale}: {result}.",)),
                ),
            ),
            playable_cases,
        ),
        Task(
            "withhold_missing",
            (
                (
                    CHOOSE,
                    FIND_EXIT,
                    FIND_CLIP,
                    Assistant(
                        (
                            "{exits.next} has no published {locale} audio. Nothing queued; stay at {stop}.",
                        )
                    ),
                ),
            ),
            missing_cases,
        ),
        Task(
            "exits_without_choice",
            (
                (
                    User(
                        (
                            "What can follow {stop}? I haven't picked a theme or language.",
                            "At {stop}, show my direct choices. I'm not ready to queue a clip.",
                            "List the branches out of {stop}; I'll decide which to play later.",
                        )
                    ),
                    Call("route", save_as="exits", stop="{stop}", theme="all"),
                    Assistant(("Direct branches: {exits.choices}. Nothing queued.",)),
                ),
            ),
            cases,
        ),
        Task(
            "saved_preferences",
            (
                (
                    User(
                        (
                            "Before leaving {stop}, what theme and language are saved on {profile}?",
                            "What's on my {profile} guide card? I'm at {stop}, but don't pick a route yet.",
                            "Read the guide preferences for {profile}; leave my playback at {stop}.",
                        )
                    ),
                    Call("preferences", profile="{profile}"),
                    Assistant(
                        ("{profile} has {result.theme} in {result.locale} saved.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "preview_saved_branch",
            (
                (
                    User(
                        (
                            "At {stop}, use my {profile} card to find the next clip. Check whether it's published, but don't queue it.",
                            "What direct branch does my saved {profile} preference give me after {stop}? Check its language recording without starting playback.",
                            "For {profile} at {stop}, preview the preferred successor and its runtime if available. Leave playback alone.",
                        )
                    ),
                    Call("preferences", save_as="saved", profile="{profile}"),
                    Call(
                        "route", save_as="exits", stop="{stop}", theme="{saved.theme}"
                    ),
                    Call("catalog", segment="{exits.next}", locale="{saved.locale}"),
                    Assistant(
                        (
                            "Next for {profile}: {exits.next}, {saved.locale}. {result.runtime} Nothing queued.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "duration_only",
            (
                (
                    User(
                        (
                            "How long is the {locale} recording for {segment}, if published?",
                            "Check whether {segment} has {locale} audio and give its runtime if so.",
                            "Look up the {locale} cut of {segment}; just the running time, no playback.",
                        )
                    ),
                    Call("catalog", segment="{segment}", locale="{locale}"),
                    Assistant(("{segment}, {locale}: {result.runtime}",)),
                ),
            ),
            cases,
        ),
        Task(
            "reconcile_catalog_and_kiosk",
            (
                (
                    User(
                        (
                            "For {segment} in {locale}, does the kiosk cache match the published catalog?",
                            "Compare editorial and kiosk availability for the {locale} cut of {segment}. Don't queue it.",
                            "Is the {locale} audio for {segment} present in both places, neither, or just one? Check catalog and kiosk.",
                        )
                    ),
                    Call(
                        "catalog",
                        save_as="clip",
                        segment="{segment}",
                        locale="{locale}",
                    ),
                    Call("cache", segment="{segment}", locale="{locale}"),
                    Assistant(
                        (
                            "Published: {clip.published}; cached: {result.cached}. They {match}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "kiosk_only",
            (
                (
                    User(
                        (
                            "Is {segment} in {locale} already stored on this kiosk?",
                            "Check the local copy of {segment} in {locale}, not the public catalog.",
                            "For offline use, does the kiosk cache contain {segment} in {locale}?",
                        )
                    ),
                    Call("cache", segment="{segment}", locale="{locale}"),
                    Assistant(("Cached on this kiosk: {result.cached}.",)),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "route": (direct_case, route),
    "catalog": (direct_case, catalog),
    "queue": (direct_case, queue),
    "preferences": (direct_case, preferences),
    "cache": (direct_case, cache),
}
