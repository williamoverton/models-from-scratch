"""Compare the exact entrance dimension on a label with an independently filed survey."""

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
    "agree",
    "value_conflict",
    "other_feature",
    "other_entrance",
    "other_measure",
    "missing_value",
)
_DOORS = {
    "Quarry Hall": ("north", "courtyard", "garden"),
    "Bramble Library": ("north", "market", "arcade"),
    "Spruce Depot": ("north", "market", "canal"),
    "Hazel Court": ("north", "courtyard", "arcade", "garden"),
    "Fern Gallery": ("north", "canal", "garden"),
    "Birch Library": ("north", "market", "courtyard"),
}
_MEASURES = ("clear width", "frame width")


def _fixtures():
    rng = Random(62173)
    size = 200
    labels = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    surveys = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    for cohort in _COHORTS:
        for index in rng.sample(range(size), size):
            feature, other_feature = rng.sample(tuple(_DOORS), 2)
            doors = _DOORS[feature]
            entrance = rng.choice(
                [door for door in doors if door in _DOORS[other_feature]]
            )
            other_entrance = rng.choice([door for door in doors if door != entrance])
            measure, other_measure = rng.sample(_MEASURES, 2)
            # Distinct measured claims within either metric, irrespective of record keys.
            claim_mm = 780 + index
            seen_mm = claim_mm
            if cohort == "value_conflict":
                seen_mm += rng.choice((-32, -15, -6, 8, 21, 39))
            elif cohort == "missing_value":
                seen_mm = None
            label = {
                "feature": feature,
                "entrance": entrance,
                "measure": measure,
                "mm": claim_mm,
                "survey": f"S{next(surveys)}",
            }
            survey = {
                "feature": other_feature if cohort == "other_feature" else feature,
                "entrance": other_entrance if cohort == "other_entrance" else entrance,
                "measure": other_measure if cohort == "other_measure" else measure,
                "mm": seen_mm,
            }
            entrances = ", ".join(doors)
            method = rng.choice(
                ("rigid ruler", "laser measure", "steel tape", "folding rule")
            )
            source = rng.choice(
                ("facilities plan", "door schedule", "entry survey", "handover drawing")
            )
            yield (
                _outcome(label, survey),
                f"L{next(labels)}",
                label,
                survey,
                entrances,
                method,
                source,
            )


def _outcome(claim, survey):
    for field in ("feature", "entrance", "measure"):
        if claim[field] != survey[field]:
            return f"other_{field}"
    if survey["mm"] is None:
        return "missing_value"
    return "agree" if claim["mm"] == survey["mm"] else "value_conflict"


_ROWS = {row[1]: row for row in _fixtures()}
_SURVEY_ROWS = {row[2]["survey"]: row for row in _ROWS.values()}


def _label(label):
    return _ROWS[label][2]


def _survey(survey):
    return _SURVEY_ROWS[survey][3]


def _entrances(label):
    row = _ROWS[label]
    return {"feature": row[2]["feature"], "entrances": row[4]}


def _method(survey):
    return {"method": _SURVEY_ROWS[survey][5]}


def _source(label):
    return {"source": _ROWS[label][6]}


def _cases(rng, count, *, cohort=None):
    pool = [row for row in _ROWS.values() if cohort is None or row[0] == cohort]
    for _, label, claim, *_ in rng.sample(pool, count):
        yield {"label": label, "survey": claim["survey"]}


_LABEL = Parameter(("label", "label_ref"))
_SURVEY = Parameter(("survey", "survey_ref"))
_CLAIM = Call("label", label="{label}", save_as="claim")
_LOOK = User(
    (
        "Does the filed survey back the entrance measurement on {label}? Report just the measurement; leave the map alone.",
        "Check {label}'s claimed entrance dimension against its survey. Don't rate overall access or edit anything.",
        "Compare the saved dimension for {label} with its linked observation. I only need to know if that measurement is backed up.",
    )
)
_FINDINGS = {
    "agree": "The survey confirms {claim.mm} mm {claim.measure} at the {claim.entrance} entrance of {claim.feature}. That is not an overall access assessment.",
    "value_conflict": "At {claim.feature}'s {claim.entrance} entrance, the measured {claim.measure} is {seen.mm} mm, not the label's {claim.mm} mm. This discrepancy is for that measurement only.",
    "other_feature": "The survey is for {seen.feature}, not {claim.feature}. It doesn't verify the {claim.entrance} entrance measurement even though the number matches.",
    "other_entrance": "The survey measured the {seen.entrance} entrance, not the {claim.entrance} entrance of {claim.feature}. The matching number doesn't verify the label.",
    "other_measure": "The field record measures {seen.measure}, while the label claims {claim.measure}. The numbers match, but the claimed dimension is unverified.",
    "missing_value": "The survey targets {claim.feature}'s {claim.entrance} entrance and the right dimension, but it has no measured value to check against {claim.mm} mm.",
}

SIMULATIONS = {
    "label": (direct_case, _label),
    "survey": (direct_case, _survey),
    "entrances": (direct_case, _entrances),
    "method": (direct_case, _method),
    "source": (direct_case, _source),
}

SCHEMA = Schema(
    id="map_access_label_observation_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "label",
            ("read_door_label", "entrance_claim"),
            (
                "Read the label's dimension and survey link.",
                "Look up the mapped entrance measurement claim.",
            ),
            (_LABEL,),
        ),
        Tool(
            "survey",
            ("read_door_survey", "measured_opening"),
            (
                "Read the survey's target and measured dimension.",
                "Get the field observation from its survey ref.",
            ),
            (_SURVEY,),
        ),
        Tool(
            "entrances",
            ("list_mapped_doors", "feature_entrances"),
            (
                "List entrances on the label's mapped feature.",
                "Read the feature's entrance directory.",
            ),
            (_LABEL,),
        ),
        Tool(
            "method",
            ("survey_equipment", "measure_method"),
            (
                "Read the survey's measurement equipment.",
                "Get the instrument logged on a survey.",
            ),
            (_SURVEY,),
        ),
        Tool(
            "source",
            ("label_citation", "claim_provenance"),
            (
                "Read the source cited by a label.",
                "Get the reference named on the claim.",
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
                        _LOOK,
                        _CLAIM,
                        Call("survey", survey="{claim.survey}", save_as="seen"),
                        Assistant((_FINDINGS[cohort],)),
                    ),
                ),
                partial(_cases, cohort=cohort),
            )
            for cohort in _COHORTS
        ),
        Task(
            "claim_text",
            (
                (
                    User(
                        (
                            "What entrance dimension does {label} currently claim? Read the label, not the field notes.",
                            "Show the doorway measurement printed on {label}.",
                            "Give me {label}'s named entrance and the dimension it states.",
                        )
                    ),
                    _CLAIM,
                    Assistant(
                        (
                            "{claim.feature}, {claim.entrance} entrance: {claim.mm} mm {claim.measure}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "entrance_directory",
            (
                (
                    User(
                        (
                            "List all the mapped entrances of the feature behind {label}.",
                            "Which doors are in the map directory for the site labeled {label}?",
                            "For {label}, get the feature's entrance names. I don't need dimensions.",
                        )
                    ),
                    Call("entrances", label="{label}"),
                    Assistant(("{result.feature}: {result.entrances}.",)),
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
                            "What instrument did the team log on survey {survey}?",
                            "Check what they used to measure on {survey}, not the reading itself.",
                            "Which measurement equipment was recorded for {survey}?",
                        )
                    ),
                    Call("method", survey="{survey}"),
                    Assistant(("The survey lists a {result.method}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "label_provenance",
            (
                (
                    User(
                        (
                            "What's the cited source for the claim on {label}?",
                            "Look up the document that {label} cites for its claim.",
                            "Which reference is listed on entrance label {label}?",
                        )
                    ),
                    Call("source", label="{label}"),
                    Assistant(("The label cites the {result.source}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
