"""Record exact bilingual mappings without reading either transcript's text."""

from dataclasses import dataclass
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


_LANGUAGES = ("es", "fr", "cy", "pt")
_OUTLETS = ("exhibit", "web", "newsletter")


@dataclass(frozen=True)
class _Pair:
    language: str
    target: str
    review: str
    original: str
    translated: str
    reviewed_original: str
    reviewed_translation: str
    outlet: str
    licensed_outlet: str
    licensed_original: str
    licensed_translation: str
    status: str


def _records():
    rng = Random(43850)
    keys = iter(rng.sample(range(0x1000, 0x10000), 7500))
    for i in range(2500):
        source, target, review = (f"{next(keys):04X}" for _ in range(3))
        start, a, b = rng.randrange(11, 89), rng.randrange(3, 12), rng.randrange(3, 12)
        target_start = start + rng.randrange(-5, 8)
        original, translated = (
            f"{start}–{start + a}s",
            f"{target_start}–{target_start + b}s",
        )
        actual_original, actual_translation = original, translated
        outlet = rng.choice(_OUTLETS)
        licensed_outlet = outlet
        licensed_original, licensed_translation = original, translated
        branch = i % 6
        if branch == 1:
            target = review = ""
        elif branch == 2:
            if rng.choice((True, False)):
                actual_original = f"{start}–{start + a - 1}s"
            else:
                actual_translation = f"{target_start}–{target_start + b - 1}s"
        elif branch == 3:
            licensed_outlet = ""
        elif branch == 4:
            licensed_outlet = rng.choice(
                tuple(value for value in _OUTLETS if value != outlet)
            )
        elif branch == 5:
            if rng.choice((True, False)):
                licensed_original = f"{start + 1}–{start + a}s"
            else:
                licensed_translation = f"{target_start + 1}–{target_start + b}s"
        status = rng.choice(("not filed", "awaiting review", "older mapping filed"))
        yield (
            source,
            _Pair(
                rng.choice(_LANGUAGES),
                target,
                review,
                original,
                translated,
                actual_original,
                actual_translation,
                outlet,
                licensed_outlet,
                licensed_original,
                licensed_translation,
                status,
            ),
        )


_PAIRS = dict(_records())
_REVIEWS = {pair.review: pair for pair in _PAIRS.values() if pair.review}
_TARGETS = {pair.target: pair for pair in _PAIRS.values() if pair.target}


def _candidate(source, language):
    pair = _PAIRS[source]
    if pair.language != language or not pair.target:
        return {"status": "no mapping candidate"}
    return {
        "target": pair.target,
        "review": pair.review,
        "source_span": pair.original,
        "target_span": pair.translated,
    }


def _review(review):
    pair = _REVIEWS[review]
    return {
        "source_span": pair.reviewed_original,
        "target_span": pair.reviewed_translation,
    }


def _license(target):
    pair = _TARGETS[target]
    if not pair.licensed_outlet:
        return {"status": "no paired public-use release"}
    return {
        "outlet": pair.licensed_outlet,
        "source_span": pair.licensed_original,
        "target_span": pair.licensed_translation,
    }


def _status(source, language):
    pair = _PAIRS[source]
    return {"status": pair.status if pair.language == language else "not filed"}


def _issue(pair, outlet):
    if not pair.target:
        return "missing_alignment"
    if (pair.original, pair.translated) != (
        pair.reviewed_original,
        pair.reviewed_translation,
    ):
        return "shifted_alignment"
    if not pair.licensed_outlet:
        return "no_release"
    if pair.licensed_outlet != outlet:
        return "wrong_outlet"
    if (pair.licensed_original, pair.licensed_translation) != (
        pair.original,
        pair.translated,
    ):
        return "partial_release"
    return "verified"


def _register(source, language, target, outlet):
    pair = _PAIRS[source]
    if (
        pair.language != language
        or pair.target != target
        or _issue(pair, outlet) != "verified"
    ):
        return {"status": "not filed"}
    return {"status": "mapping filed"}


def _cases(rng, count, *, branch=None, linked=False):
    eligible = tuple(
        source
        for source, pair in _PAIRS.items()
        if (not linked or pair.target)
        and (branch is None or _issue(pair, pair.outlet) == branch)
    )
    for source in rng.sample(eligible, count):
        pair = _PAIRS[source]
        yield {
            "source": source,
            "language": pair.language,
            "review": pair.review,
            "target": pair.target,
            "outlet": pair.outlet,
        }


SOURCE = Parameter(("source", "source_anchor"))
LANGUAGE = Parameter(("language", "target_locale"))
AUDIT = Parameter(("review", "alignment_check_ref"))
TARGET = Parameter(("target", "translated_anchor"))
OUTLET = Parameter(("outlet", "publication_channel"))
CANDIDATE = Call(
    "candidate", source="{source}", language="{language}", save_as="proposed"
)
REVIEW = Call("review", review="{proposed.review}", save_as="measured")
LICENSE = Call("license", target="{proposed.target}", save_as="release")
REQUEST = User(
    (
        "File the {language} mapping for source {source} for {outlet} only if both spans match the bilingual review and the release covers both there. No transcript text.",
        "For {outlet}, map {source} to {language} and save only on exact review agreement and paired release. If blocked, tell me which check failed, without quoting.",
        "Can we file a {language} alignment for {source} in {outlet}? Only file if a reviewer confirms both exact spans and both have {outlet} clearance. Metadata only.",
    )
)


def _trace(branch):
    steps = (REQUEST, CANDIDATE)
    if branch == "missing_alignment":
        return (
            *steps,
            Assistant(
                ("No {language} alignment candidate for {source}. Nothing filed.",)
            ),
        )
    steps += (REVIEW,)
    if branch == "shifted_alignment":
        return (
            *steps,
            Assistant(
                (
                    "Candidate {proposed.source_span} → {proposed.target_span}; review {measured.source_span} → {measured.target_span}. Exact spans disagree; nothing filed.",
                )
            ),
        )
    steps += (LICENSE,)
    if branch == "no_release":
        return (
            *steps,
            Assistant(
                (
                    "Exact spans match, but there's {release.status} for {proposed.target}. Nothing filed.",
                )
            ),
        )
    if branch == "wrong_outlet":
        return (
            *steps,
            Assistant(
                (
                    "Exact spans match, but the paired release is for {release.outlet}, not {outlet}. Nothing filed.",
                )
            ),
        )
    if branch == "partial_release":
        return (
            *steps,
            Assistant(
                (
                    "Reviewed {measured.source_span} → {measured.target_span}; the {outlet} release covers {release.source_span} → {release.target_span}. Not an exact match, so nothing filed.",
                )
            ),
        )
    return (
        *steps,
        Call(
            "register",
            source="{source}",
            language="{language}",
            target="{proposed.target}",
            outlet="{outlet}",
        ),
        Assistant(
            (
                "{result.status}: {source} {proposed.source_span} → {language} {proposed.target} {proposed.target_span}, for {outlet} only.",
            )
        ),
    )


SIMULATIONS = {
    "candidate": (direct_case, _candidate),
    "review": (direct_case, _review),
    "license": (direct_case, _license),
    "status": (direct_case, _status),
    "register": (direct_case, _register),
}

SCHEMA = Schema(
    id="oral_story_excerpt_translation_alignment_gap",
    offer_all_tools=True,
    tools=(
        Tool(
            "candidate",
            ("find_candidate_pair", "read_bilingual_link"),
            (
                "Find candidate span bounds, target anchor and review ref.",
                "Look up proposed time ranges for a source and locale.",
            ),
            (SOURCE, LANGUAGE),
        ),
        Tool(
            "review",
            ("read_bilingual_review", "read_reviewed_bounds"),
            (
                "Read independently measured bounds for both languages.",
                "Get the reviewer's exact source and translation ranges.",
            ),
            (AUDIT,),
        ),
        Tool(
            "license",
            ("read_paired_release", "read_translation_license"),
            (
                "Read public-use clearance for both candidate spans by target anchor.",
                "Find where the linked bilingual spans may be published.",
            ),
            (TARGET,),
        ),
        Tool(
            "status",
            ("read_mapping_status", "read_filed_alignment"),
            (
                "Check existing filing status without saving anything.",
                "Get the registry state for a source and target locale.",
            ),
            (SOURCE, LANGUAGE),
        ),
        Tool(
            "register",
            ("file_verified_alignment", "save_cleared_mapping"),
            (
                "File an exact, reviewed pair for its authorized outlet.",
                "Save a source-to-target mapping after review and paired clearance.",
            ),
            (SOURCE, LANGUAGE, TARGET, OUTLET),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_trace(branch),), partial(_cases, branch=branch))
            for branch in (
                "missing_alignment",
                "shifted_alignment",
                "no_release",
                "wrong_outlet",
                "partial_release",
                "verified",
            )
        ),
        Task(
            "read_review_only",
            (
                (
                    User(
                        (
                            "Read the independently checked source and target time ranges on bilingual review {review}. No words from either transcript.",
                            "What exact timing did the reviewer log in {review} for each side? Just the review ledger.",
                            "Pull the measured bounds for both sides of review {review}; don't attach anything.",
                        )
                    ),
                    Call("review", review="{review}", save_as="measured"),
                    Assistant(
                        (
                            "Review {review}: source {measured.source_span}; translation {measured.target_span}.",
                        )
                    ),
                ),
            ),
            partial(_cases, linked=True),
        ),
        Task(
            "read_release_only",
            (
                (
                    User(
                        (
                            "Which outlet is named in the paired publication release for translated anchor {target}? Don't file the mapping.",
                            "Look up bilingual publication clearance on target {target}. Just the outlet and scope.",
                            "For target anchor {target}, tell me where both linked spans are cleared for use. No content.",
                        )
                    ),
                    Call("license", target="{target}", save_as="release"),
                    Assistant(
                        (
                            "For {release.outlet}: source {release.source_span}; translation {release.target_span}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="verified"),
        ),
        Task(
            "missing_outlet",
            (
                (
                    User(
                        (
                            "I may file the {language} mapping for {source} later. I haven't picked an outlet; check its filing status now.",
                            "Look up what's already filed for {source} in {language}. Don't save yet; the publication outlet is still undecided.",
                            "Before I choose an outlet, read the registry status for {source}'s {language} alignment. No update.",
                        )
                    ),
                    Call("status", source="{source}", language="{language}"),
                    Assistant(
                        (
                            "Registry status: {result.status}. Nothing changed; I'd need the intended outlet before filing.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
