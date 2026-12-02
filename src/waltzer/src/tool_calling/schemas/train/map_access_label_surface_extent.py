"""Bound unpaved evidence to its observed extent on an identified map segment."""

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


_COHORTS = (
    "full",
    "partial",
    "disjoint",
    "unknown_limits",
    "unknown_reference",
    "different_segment",
    "paved_observation",
)
_ORIGINS = {
    "Mill Cut": "trailhead gate",
    "Alder Bend": "bridge deck edge",
    "Old Wharf": "bollard row",
    "Meadow Link": "east stile",
    "Reed Bank": "first distance post",
    "Cinder Spur": "disused signal base",
}


def _fixtures():
    rng = Random(21909)
    size = 200
    labels = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    surveys = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    for cohort in _COHORTS:
        for index in rng.sample(range(size), size):
            segment, other_segment = rng.sample(tuple(_ORIGINS), 2)
            start = 30 + index
            length = rng.randint(18, 52)
            end = start + length
            trim = rng.randint(1, length // 2 - 1)
            extension = rng.randint(1, 23)
            low, high = start, end
            if cohort == "full":
                low -= rng.choice((0, extension))
                high += rng.choice((0, extension))
            elif cohort == "partial":
                low, high = rng.choice(
                    (
                        (start - extension, end - trim),
                        (start + trim, end + extension),
                        (start + trim, end - trim),
                    )
                )
            elif cohort == "disjoint":
                gap = rng.choice((0, extension))
                low, high = rng.choice(
                    (
                        (start - length - gap, start - gap),
                        (end + gap, end + length + gap),
                    )
                )
                low = max(0, low)
            claim = {
                "segment": segment,
                "start_m": start,
                "end_m": end,
                "surface": "unpaved",
                "survey": f"O{next(surveys)}",
            }
            observed = {
                "segment": other_segment if cohort == "different_segment" else segment,
                "start_m": low,
                "end_m": high,
                "surface": "paved" if cohort == "paved_observation" else "unpaved",
            }
            if cohort == "unknown_limits":
                rng.choice((claim, observed))[rng.choice(("start_m", "end_m"))] = None
            elif cohort == "unknown_reference":
                rng.choice((claim, observed))["segment"] = None
            method = rng.choice(
                ("distance wheel", "survey chain", "tape", "distance counter")
            )
            yield _outcome(claim, observed), f"U{next(labels)}", claim, observed, method


def _overlap(claim, observed):
    return max(claim["start_m"], observed["start_m"]), min(
        claim["end_m"], observed["end_m"]
    )


def _outcome(claim, observed):
    if claim["segment"] is None or observed["segment"] is None:
        return "unknown_reference"
    if claim["segment"] != observed["segment"]:
        return "different_segment"
    if any(
        record[bound] is None
        for record in (claim, observed)
        for bound in ("start_m", "end_m")
    ):
        return "unknown_limits"
    low, high = _overlap(claim, observed)
    if low >= high:
        return "disjoint"
    if observed["surface"] != claim["surface"]:
        return "paved_observation"
    return "full" if (low, high) == (claim["start_m"], claim["end_m"]) else "partial"


_ROWS = {row[1]: row for row in _fixtures()}
_SURVEY_ROWS = {row[2]["survey"]: row for row in _ROWS.values()}


def _label(label):
    return _ROWS[label][2]


def _survey(survey):
    return _SURVEY_ROWS[survey][3]


def _method(survey):
    return {"method": _SURVEY_ROWS[survey][4]}


def _origin(label):
    segment = _label(label)["segment"]
    if segment is None:
        return {"origin": "not identifiable: no segment is linked"}
    return {"origin": _ORIGINS[segment]}


def _reference(label):
    return {"segment": _ROWS[label][2]["segment"] or "not recorded"}


def _cases(rng, count, *, cohort=None):
    pool = [row for row in _ROWS.values() if cohort is None or row[0] == cohort]
    for outcome, label, claim, observed, *_ in rng.sample(pool, count):
        fields = {"label": label, "survey": claim["survey"]}
        if outcome == "partial":
            fields["overlap_start"], fields["overlap_end"] = _overlap(claim, observed)
        elif outcome == "unknown_limits":
            fields["missing_bound"] = next(
                f"{record_name}'s {word} mark"
                for record_name, record in (("label", claim), ("survey", observed))
                for word, key in (("start", "start_m"), ("end", "end_m"))
                if record[key] is None
            )
        yield fields


_LABEL = Parameter(("label", "label_ref"))
_SURVEY = Parameter(("survey", "field_ref"))
_CHECK = User(
    (
        "How much of the unpaved span on {label} does its survey support? Compare segment refs and metre bounds; don't classify the route.",
        "Check the unpaved label {label} against its linked observation. I want the extent of overlap, not a whole-route verdict.",
        "Does the filed surface observation cover all, some, or none of {label}'s marked section? Flag unknown overlap; don't edit the map.",
    )
)
_FINDINGS = {
    "full": "The unpaved survey covers the full labeled span from {claim.start_m} to {claim.end_m} m on {claim.segment}. That says nothing about the rest of the route.",
    "partial": "The survey supports unpaved surface only from {overlap_start} to {overlap_end} m of the {claim.start_m}–{claim.end_m} m labeled span on {claim.segment}.",
    "disjoint": "On {claim.segment}, the observed {seen.start_m}–{seen.end_m} m and labeled {claim.start_m}–{claim.end_m} m share no length. The survey doesn't support the labeled span.",
    "unknown_limits": "The segment refs match, but the {missing_bound} is missing. The interval overlap is unknown.",
    "unknown_reference": "At least one segment reference is missing. Even identical metre spans don't establish overlap without a common segment reference.",
    "different_segment": "The survey is on {seen.segment}, not {claim.segment}. It covers none of the referenced label segment; the matching metre marks are local to different segments.",
    "paved_observation": "The survey covers the full {claim.start_m}–{claim.end_m} m on {claim.segment}, but reports paved there, not unpaved. This conflicts with the label on that span only.",
}

SIMULATIONS = {
    "label": (direct_case, _label),
    "survey": (direct_case, _survey),
    "method": (direct_case, _method),
    "origin": (direct_case, _origin),
    "reference": (direct_case, _reference),
}

SCHEMA = Schema(
    id="map_access_label_surface_extent",
    offer_all_tools=True,
    tools=(
        Tool(
            "label",
            ("read_surface_claim", "label_span"),
            (
                "Read label surface, segment, metre interval and survey link.",
                "Look up the surface claim with its mapped metre bounds.",
            ),
            (_LABEL,),
        ),
        Tool(
            "survey",
            ("surface_transect", "read_surface_walk"),
            (
                "Read the surveyed segment, surface and metre interval.",
                "Get field surface evidence and its segment-local metre bounds.",
            ),
            (_SURVEY,),
        ),
        Tool(
            "method",
            ("transect_instrument", "distance_equipment"),
            (
                "Find the survey's distance measuring instrument.",
                "Read distance equipment recorded for the survey.",
            ),
            (_SURVEY,),
        ),
        Tool(
            "origin",
            ("segment_zero", "distance_datum"),
            (
                "Find the zero-metre landmark of the label's segment.",
                "Read the landmark used as the distance origin.",
            ),
            (_LABEL,),
        ),
        Tool(
            "reference",
            ("segment_for_label", "map_span_reference"),
            (
                "Check which segment reference the label links to.",
                "Read only the label-to-segment catalog link.",
            ),
            (_LABEL,),
        ),
    ),
    tasks=(
        *(
            Task(
                cohort,
                (
                    (
                        _CHECK,
                        Call("label", label="{label}", save_as="claim"),
                        Call("survey", survey="{claim.survey}", save_as="seen"),
                        Assistant((_FINDINGS[cohort],)),
                    ),
                ),
                partial(_cases, cohort=cohort),
            )
            for cohort in _COHORTS
        ),
        Task(
            "distance_origin",
            (
                (
                    User(
                        (
                            "Where does zero metres start on the segment behind {label}?",
                            "Find the physical landmark the map measures from on {label}'s segment.",
                            "I need the zero-distance marker for the segment on {label}, not the label's own starting distance.",
                        )
                    ),
                    Call("origin", label="{label}"),
                    Assistant(("Distance origin: {result.origin}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "segment_link",
            (
                (
                    User(
                        (
                            "Which segment ref is attached to {label}?",
                            "Read the catalog link for {label}. I'm checking the segment assignment, not its surface.",
                            "What mapped segment does {label} point to? Tell me if the ref is blank.",
                        )
                    ),
                    Call("reference", label="{label}"),
                    Assistant(("Segment reference: {result.segment}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "survey_equipment",
            (
                (
                    User(
                        (
                            "What did the field team use to measure distance on {survey}?",
                            "Look up the distance measuring equipment for surface survey {survey}.",
                            "Which instrument was logged for the metre readings on {survey}?",
                        )
                    ),
                    Call("method", survey="{survey}"),
                    Assistant(("The team used a {result.method}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
