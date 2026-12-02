"""Check localized content by stop, type, language and guide release."""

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

TITLES = {
    "es": ("Olas", "Anillo", "Cauce", "Umbral", "Nudo", "Arco"),
    "fr": ("Vagues", "Anneau", "Lit", "Seuil", "Nœud", "Arche"),
    "de": ("Wellen", "Ring", "Flussbett", "Schwelle", "Knoten", "Bogen"),
}


def _asset(rng, locale, other, version, prior, completeness):
    return rng.choice(
        (
            ("full", locale, version),
            ("full", locale, version),
            (completeness, locale, version),
            ("full", other, version),
            ("full", locale, prior),
            None,
        )
    )


def _fixtures():
    rng = Random(381061)
    trails, guides = {}, {}
    editions = iter(rng.sample(range(10000, 99999), 580))
    for key, current, prior in zip(
        rng.sample(range(10000, 99999), 290), editions, editions
    ):
        trail, current, prior = f"T{key}", f"R{current}", f"R{prior}"
        stops = tuple(map(str, sorted(rng.sample(range(1, 27), 2))))
        title_indexes = rng.sample(range(6), len(stops))
        trails[trail] = current, stops
        for version, other_version in ((current, prior), (prior, current)):
            localized = {}
            for locale, names in TITLES.items():
                other = rng.choice(
                    tuple(language for language in TITLES if language != locale)
                )
                localized[locale] = {
                    stop: (
                        names[index],
                        _asset(
                            rng,
                            locale,
                            other,
                            version,
                            other_version,
                            rng.choice(("title only", "partial")),
                        ),
                        _asset(rng, locale, other, version, other_version, "partial"),
                        _asset(rng, locale, other, version, other_version, "partial"),
                        rng.choice(
                            (
                                ("full", locale, version),
                                ("full", locale, version),
                                ("full", other, version),
                                ("full", locale, other_version),
                                None,
                            )
                        ),
                    )
                    for stop, index in zip(stops, title_indexes)
                }
            guides[version] = localized
    return trails, guides


TRAILS, GUIDES = _fixtures()


def _release(trail):
    version, stops = TRAILS[trail]
    return {"version": version, "stops": stops}


def _describe(asset):
    return "none" if asset is None else " ".join(asset)


def _inventory(version, language):
    return {
        stop: f"text {_describe(text)}; audio {_describe(audio)}"
        for stop, (_, text, audio, _, _) in GUIDES[version][language].items()
    }


def _alternative(version, language, stop):
    return {"transcript": _describe(GUIDES[version][language][stop][3])}


def _played(version, language, stop):
    return {"playback": _describe(GUIDES[version][language][stop][4])}


def _title(version, language, stop):
    return {"title": GUIDES[version][language][stop][0]}


def _status(asset, language, version):
    if asset is None:
        return "missing"
    completeness, actual_language, actual_version = asset
    if actual_language != language:
        return f"wrong language ({actual_language})"
    if actual_version != version:
        return f"wrong release ({actual_version})"
    return completeness


def _cases(rng, count):
    for trail in rng.sample(tuple(TRAILS), count):
        version, stops = TRAILS[trail]
        language = rng.choice(tuple(TITLES))
        rows = GUIDES[version][language]
        stop = rng.choice(stops)
        _, text, audio, transcript, played = rows[stop]
        statuses = (
            f"{number}: text {_status(body, language, version)}, audio {_status(track, language, version)}"
            for number, (_, body, track, _, _) in rows.items()
        )
        listed, observed = (
            _status(audio, language, version),
            _status(played, language, version),
        )
        relation = (
            "Agree on full matched audio."
            if listed == observed == "full"
            else "Neither source confirms full matched audio."
            if listed == observed
            else "The inventory and playback do not agree; do not confirm coverage."
        )
        yield {
            "trail": trail,
            "version": version,
            "language": language,
            "stop": stop,
            "coverage": "; ".join(statuses),
            "text_status": _status(text, language, version),
            "audio_status": listed,
            "transcript_status": _status(transcript, language, version),
            "comparison": f"Inventory: {listed}. Playback: {observed}. {relation}",
        }


VERSION = Parameter(("version", "guide_release"))
LANGUAGE = Parameter(("language", "requested_locale"))
STOP = Parameter(("stop", "stop_number"))


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


SCHEMA = Schema(
    "public_art_trail_language_coverage_by_stop",
    (
        Tool(
            "release",
            ("find_live_guide_release", "published_trail_manifest"),
            (
                "Get the current guide release ID and stop numbers for a trail.",
                "Look up which edition is live and its stop roster.",
            ),
            (Parameter(("trail", "route_id")),),
        ),
        Tool(
            "inventory",
            ("read_localized_asset_matrix", "stop_media_coverage"),
            (
                "List text and audio per stop, including actual language, release and completeness.",
                "Read the release's localized media inventory, including fallback assets.",
            ),
            (VERSION, LANGUAGE),
        ),
        Tool(
            "alternative",
            ("read_accessible_transcript_status", "stop_transcript_options"),
            (
                "Read transcript language, release and completeness for one stop.",
                "Look up the accessible transcript separately from text and audio.",
            ),
            (VERSION, LANGUAGE, STOP),
        ),
        Tool(
            "played",
            ("read_listener_playback_test", "stop_audio_field_check"),
            (
                "Read the independent listener recording check for the selected stop and locale.",
                "Report the language and release the listener actually heard.",
            ),
            (VERSION, LANGUAGE, STOP),
        ),
        Tool(
            "title",
            ("read_localized_stop_title", "stop_heading_lookup"),
            (
                "Get the translated navigation title, not the stop body.",
                "Look up the heading shown in one language and release.",
            ),
            (VERSION, LANGUAGE, STOP),
        ),
    ),
    (
        _task(
            "current_stop_grid",
            (
                "For the live guide on {trail}, give {language} text and audio coverage separately at each stop, counting only matching assets.",
                "Check current {language} content on {trail} by stop and media type. Flag titles only, incomplete media and fallbacks.",
                "On {trail} today, which stop texts and recordings are complete in {language} for the actual guide release?",
            ),
            Call("release", trail="{trail}", save_as="guide"),
            Call("inventory", version="{guide.version}", language="{language}"),
            Assistant(("{guide.version}, {language}: {coverage}.",)),
        ),
        _task(
            "release_inventory",
            (
                "For release {version} in {language}, show text and audio availability separately for each stop.",
                "Read the inventory for {version}, {language}. Separate complete matches from partial, title-only or fallback entries.",
                "Which text and audio assets on {version} actually match its release and the {language} language? Break it down by stop.",
            ),
            Call("inventory", version="{version}", language="{language}"),
            Assistant(("{version}, {language}: {coverage}.",)),
        ),
        _task(
            "transcript_only",
            (
                "Is there a full {language} accessible transcript for {version} stop {stop}? Not audio.",
                "Look up the transcript alternative at stop {stop}, release {version}, in {language}; partial or fallback isn't a complete match.",
                "For stop {stop} on {version}, check the {language} transcript. Don't assume the recorded audio is covered.",
            ),
            Call(
                "alternative", version="{version}", language="{language}", stop="{stop}"
            ),
            Assistant(
                (
                    "Transcript: {transcript_status}. This says nothing about the audio track.",
                )
            ),
        ),
        _task(
            "compare_stop_formats",
            (
                "For {version} stop {stop}, check {language} text, audio, and accessible transcript separately.",
                "What formats actually match {language} at stop {stop} in {version}? Count the transcript only as a transcript.",
                "Read the texts and tracks for {version} stop {stop} in {language}, then check the accessible transcript as its own format.",
            ),
            Call(
                "inventory",
                version="{version}",
                language="{language}",
                save_as="catalog",
            ),
            Call(
                "alternative", version="{version}", language="{language}", stop="{stop}"
            ),
            Assistant(
                (
                    "Stop {stop}: text {text_status}; audio {audio_status}; accessible transcript {transcript_status}.",
                )
            ),
        ),
        _task(
            "verify_audio",
            (
                "Does a listener check agree with the catalog about {language} audio at {version} stop {stop}?",
                "Compare listed and played audio at stop {stop} in {version} for {language}, matching release and language.",
                "Verify {version} stop {stop}'s {language} audio against what a listener actually got; don't generalize to other stops.",
            ),
            Call(
                "inventory",
                version="{version}",
                language="{language}",
                save_as="catalog",
            ),
            Call("played", version="{version}", language="{language}", stop="{stop}"),
            Assistant(("{comparison}",)),
        ),
        _task(
            "title_only",
            (
                "What's the {language} menu title for stop {stop} on {version}? I can't approve a media update yet.",
                "Only show the translated heading of {version} stop {stop} in {language}, not the story.",
                "Give me the navigation label for {language}, release {version}, stop {stop}. Please leave the guide alone.",
            ),
            Call("title", version="{version}", language="{language}", stop="{stop}"),
            Assistant(("Menu title: {result.title}.",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "release": (direct_case, _release),
    "inventory": (direct_case, _inventory),
    "alternative": (direct_case, _alternative),
    "played": (direct_case, _played),
    "title": (direct_case, _title),
}
