"""Compare advertised runtime with attainable whole-minute manifest intervals."""

import random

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


_LISTINGS = {}
_MANIFESTS = {}


def _ranges(feature, short, policy, pause):
    low, high = feature[0] + short[0], feature[1] + short[1]
    if policy in ("included in feature", "none"):
        return ((low, high),)
    if policy == "unrecorded":
        return ()
    with_pause = (low + pause[0], high + pause[1])
    if policy == "required extra":
        return (with_pause,)
    if with_pause[0] <= high + 1:
        return ((low, with_pause[1]),)
    return ((low, high), with_pause)


def _populate():
    rng = random.Random(3514)
    refs = iter(map(str, rng.sample(range(1000, 9999), 1024)))
    for _ in range(512):
        listing, manifest = next(refs), next(refs)
        feature_low = rng.randint(64, 119)
        short_low = rng.randint(3, 14)
        feature = (feature_low, feature_low + rng.choice((0, 0, 1, 3, 5)))
        short = (short_low, short_low + rng.choice((0, 0, 2, 4)))
        policy = rng.choice(
            (
                "none",
                "included in feature",
                "required extra",
                "optional extra",
                "optional extra",
                "unrecorded",
            )
        )
        pause_low = rng.choice((2, 4, 7, 12, 15))
        pause = (
            (pause_low, pause_low + rng.choice((0, 3, 5)))
            if policy not in ("none", "unrecorded")
            else None
        )
        _MANIFESTS[manifest] = (feature, short, policy, pause)
        allowed = _ranges(feature, short, policy, pause)
        low, high = (
            (allowed[0][0], allowed[-1][1])
            if allowed
            else (feature_low + short_low, feature[-1] + short[-1])
        )
        printed_candidates = [
            low,
            high,
            (low + high) // 2,
            low - 1,
            high + rng.randint(1, 5),
        ]
        if len(allowed) == 2:
            printed_candidates.append(allowed[0][1] + 1)
        printed = rng.choice(printed_candidates)
        _LISTINGS[listing] = (printed, manifest)


_populate()


def _listing(listing):
    minutes, manifest = _LISTINGS[listing]
    return {"minutes": str(minutes), "manifest": manifest}


def _label(pair):
    low, high = pair
    return str(low) if low == high else f"{low}–{high}"


def _clips(manifest):
    feature, short, _, _ = _MANIFESTS[manifest]
    return {"feature": _label(feature), "short": _label(short)}


def _pause(manifest):
    _, _, policy, pause = _MANIFESTS[manifest]
    return {
        "policy": policy,
        "minutes": _label(pause) if pause is not None else "not stated",
    }


def _interval_text(allowed):
    return " or ".join(map(_label, allowed)) if allowed else "unknown"


def _total(manifest):
    return _interval_text(_ranges(*_MANIFESTS[manifest]))


def _attain(manifest, minutes):
    target = int(minutes)
    feature, short, policy, pause = _MANIFESTS[manifest]
    allowed = _ranges(feature, short, policy, pause)
    if not allowed:
        minimum = feature[0] + short[0]
        if target < minimum:
            finding = (
                f"unattainable because the clips alone take at least {minimum} min"
            )
        else:
            finding = "unverified because the intermission policy is missing"
    elif allowed == ((target, target),):
        finding = "the only possible runtime"
    elif any(low <= target <= high for low, high in allowed):
        finding = "possible but not guaranteed"
    else:
        finding = "unattainable"
    return {"intervals": _interval_text(allowed), "finding": finding}


def _cases(rng, count):
    for listing in rng.sample(tuple(_LISTINGS), count):
        printed, manifest = _LISTINGS[listing]
        allowed = _ranges(*_MANIFESTS[manifest])
        candidates = [printed + rng.randint(-4, 4)]
        if allowed:
            candidates.extend((allowed[0][0], allowed[-1][1]))
        else:
            feature, short, _, _ = _MANIFESTS[manifest]
            minimum = feature[0] + short[0]
            candidates.extend((minimum - 1, minimum))
        if len(allowed) == 2:
            candidates.append(allowed[0][1] + 1)
        yield {
            "listing": listing,
            "manifest": manifest,
            "target": str(rng.choice(candidates)),
        }


LISTING = Parameter(("listing", "event_line"))
MANIFEST = Parameter(("manifest", "cue_sheet"))
MINUTES = Parameter(("minutes", "claimed_runtime"))
READ_LISTING = Call("listing", listing="{listing}", save_as="ad")

SIMULATIONS = {
    "listing": (direct_case, _listing),
    "clips": (direct_case, _clips),
    "pause": (direct_case, _pause),
    "total": (direct_case, _total),
    "attain": (direct_case, _attain),
}

SCHEMA = Schema(
    id="cinema_listing_runtime_interval_consistency",
    offer_all_tools=True,
    tools=(
        Tool(
            "listing",
            ("read_advertised_runtime", "lookup_listing_duration"),
            (
                "Read the printed runtime and manifest ref.",
                "Find the listed minute count and linked cue sheet.",
            ),
            (LISTING,),
        ),
        Tool(
            "clips",
            ("read_manifest_clip_lengths", "inspect_film_durations"),
            (
                "Read the minute ranges of the feature and short.",
                "Show cue-sheet clip lengths before separate breaks.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "pause",
            ("read_intermission_terms", "inspect_manifest_break"),
            (
                "Read whether a break is included, extra, optional or missing.",
                "Find break policy and duration on the cue sheet.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "total",
            ("calculate_manifest_intervals", "compute_playback_ranges"),
            (
                "Compute all attainable runtime intervals, preserving gaps.",
                "Add clip and applicable break lengths into disjoint ranges.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "attain",
            ("test_exact_runtime", "check_manifest_minute"),
            (
                "Test whether a specific minute is required, possible or impossible.",
                "Check one target duration against the cue sheet's attainable minutes.",
            ),
            (MANIFEST, MINUTES),
        ),
    ),
    tasks=(
        Task(
            "verify_advertised_runtime",
            (
                (
                    User(
                        (
                            "Check listing {listing}'s printed runtime against its linked manifest. Is that duration forced, merely attainable, or impossible? Don't edit either.",
                            "Does the cue sheet support the advertised minute count on {listing}? Account for intermission and report any gaps or missing terms.",
                            "Compare the exact advertised runtime for {listing} with all attainable manifest intervals; don't assume everything between the extremes is possible.",
                        )
                    ),
                    READ_LISTING,
                    Call("attain", manifest="{ad.manifest}", minutes="{ad.minutes}"),
                    Assistant(
                        (
                            "Listing: {ad.minutes} min. Manifest: {result.intervals}. Advertised runtime is {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_advertisement",
            (
                (
                    User(
                        (
                            "What duration was printed on listing {listing}, and which cue sheet is linked? Don't verify it.",
                            "Pull the advertised runtime and manifest ref from {listing} only.",
                            "Read the listing entry {listing}; I need the posted minutes and the cue-sheet ID, not a calculation.",
                        )
                    ),
                    READ_LISTING,
                    Assistant(("Listing: {ad.minutes} min; cue sheet {ad.manifest}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_clip_terms",
            (
                (
                    User(
                        (
                            "What are the recorded feature and short lengths on manifest {manifest}? No whole-program total.",
                            "Show the underlying clip-length ranges on cue sheet {manifest} only.",
                            "Read individual film runtimes for manifest {manifest}, without adding separate breaks.",
                        )
                    ),
                    Call("clips", manifest="{manifest}"),
                    Assistant(
                        ("Feature {result.feature} min; short {result.short} min.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_pause_terms",
            (
                (
                    User(
                        (
                            "Read the break policy and length from manifest {manifest}; don't add durations.",
                            "Does cue sheet {manifest} record an included or separate intermission? Give the recorded policy and length.",
                            "Inspect just the intermission entry on {manifest}, including whether it is optional.",
                        )
                    ),
                    Call("pause", manifest="{manifest}"),
                    Assistant(
                        (
                            "Intermission policy: {result.policy}; minute field: {result.minutes}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compute_possible_intervals",
            (
                (
                    User(
                        (
                            "Compute every attainable runtime interval for manifest {manifest}; keep any gaps and don't read a listing.",
                            "What complete minute ranges can cue sheet {manifest} produce once intermission rules are applied?",
                            "Derive the program length set from {manifest}. Separate disjoint intervals rather than giving me a single envelope.",
                        )
                    ),
                    Call("total", manifest="{manifest}"),
                    Assistant(("Attainable whole-minute durations: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "test_proposed_duration",
            (
                (
                    User(
                        (
                            "Can manifest {manifest} actually run exactly {target} minutes? This is a proposed time, not a listing edit.",
                            "Test {target} minutes against cue sheet {manifest}; is it forced, just possible, or impossible?",
                            "For manifest {manifest}, does the requested {target}-minute total fall in a playable interval? Check the cue sheet alone.",
                        )
                    ),
                    Call("attain", manifest="{manifest}", minutes="{target}"),
                    Assistant(
                        (
                            "The {target}-minute target is {result.finding}. Manifest intervals: {result.intervals}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
