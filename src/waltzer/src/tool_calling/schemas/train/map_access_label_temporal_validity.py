"""Date a step-free entrance observation against the documented work at that entrance."""

from datetime import date, timedelta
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
    "predates",
    "postdates",
    "same_day",
    "no_effective_date",
    "unrelated_entrance",
    "unrelated_feature",
    "no_observation_date",
)
_DOORS = {
    "Ivy Baths": ("north", "canal", "garden"),
    "Ash Pavilion": ("north", "court", "garden", "plaza"),
    "Kestrel House": ("north", "court", "plaza"),
    "Ferry Arcade": ("north", "quay", "canal", "plaza"),
    "Slate Library": ("north", "court", "plaza"),
    "Elm Museum": ("north", "quay", "garden"),
}


def _fixtures():
    rng = Random(47519)
    size = 200
    labels = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    records = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    for cohort in _COHORTS:
        for index in rng.sample(range(size), size):
            feature, other_feature = rng.sample(tuple(_DOORS), 2)
            doors = _DOORS[feature]
            entrance = rng.choice(
                [door for door in doors if door in _DOORS[other_feature]]
            )
            other_entrance = rng.choice([door for door in doors if door != entrance])
            # At least one published date is unique by index in each cohort.
            change_day = date(2025, 1, 1) + timedelta(days=index)
            observed = change_day - timedelta(days=rng.randint(1, 110))
            if cohort == "postdates":
                observed = change_day + timedelta(days=rng.randint(1, 110))
            elif cohort == "same_day":
                observed = change_day
            elif cohort == "no_effective_date":
                observed = date(2024, 10, 1) + timedelta(days=index)
            label = {
                "site": feature,
                "entrance": entrance,
                "label": "step-free",
                "observed": None
                if cohort == "no_observation_date"
                else observed.isoformat(),
                "work": f"W{next(records)}",
            }
            work = {
                "site": other_feature if cohort == "unrelated_feature" else feature,
                "entrance": other_entrance
                if cohort == "unrelated_entrance"
                else entrance,
                "effective": None
                if cohort == "no_effective_date"
                else change_day.isoformat(),
                "change": rng.choice(
                    (
                        "ramp rebuilt",
                        "threshold replaced",
                        "landing rebuilt",
                        "entry regraded",
                    )
                ),
            }
            publisher = rng.choice(
                (
                    "Capital Works",
                    "Site Maintenance",
                    "Building Services",
                    "Access Projects",
                )
            )
            note = rng.choice(
                (
                    "scheduled walk-through",
                    "post-repair survey",
                    "routine map check",
                    "annual entry audit",
                )
            )
            directory = ", ".join(doors)
            yield (
                _outcome(label, work),
                f"M{next(labels)}",
                label,
                work,
                publisher,
                note,
                directory,
            )


def _outcome(label, work):
    if label["site"] != work["site"]:
        return "unrelated_feature"
    if label["entrance"] != work["entrance"]:
        return "unrelated_entrance"
    observed, effective = label["observed"], work["effective"]
    if effective is None:
        return "no_effective_date"
    if observed is None:
        return "no_observation_date"
    if observed == effective:  # ISO dates have day precision only.
        return "same_day"
    return "predates" if observed < effective else "postdates"


_ROWS = {row[1]: row for row in _fixtures()}
_WORK_ROWS = {row[2]["work"]: row for row in _ROWS.values()}


def _label(label):
    return _ROWS[label][2]


def _work(work):
    return _WORK_ROWS[work][3]


def _publisher(work):
    return {"publisher": _WORK_ROWS[work][4]}


def _survey_note(label):
    return {"occasion": _ROWS[label][5]}


def _directory(label):
    row = _ROWS[label]
    return {"site": row[2]["site"], "entrances": row[6]}


def _cases(rng, count, *, cohort=None):
    pool = [row for row in _ROWS.values() if cohort is None or row[0] == cohort]
    for _, label, claim, *_ in rng.sample(pool, count):
        yield {"label": label, "work": claim["work"]}


_LABEL = Parameter(("label", "map_ref"))
_WORK = Parameter(("work", "works_ref"))
_CHECK = User(
    (
        "Does the step-free observation on {label} predate the linked entrance work? Just check the record; no edits.",
        "Compare the observation behind {label} with its linked work record. Tell me whether those works make the observation out of date.",
        "For {label}, check whether the step-free survey came before an applicable entrance change. Leave the label as is.",
    )
)
_FINDINGS = {
    "predates": "The {label_rec.entrance} entrance was observed on {label_rec.observed}, before its change took effect on {work_rec.effective}. That observation needs a fresh check; it doesn't establish current access.",
    "postdates": "The {label_rec.entrance} entrance was observed on {label_rec.observed}, after the change effective {work_rec.effective}. That work doesn't make this observation stale.",
    "same_day": "Both records date to {work_rec.effective} at the {label_rec.entrance} entrance. With only day precision, I can't tell whether the survey came before the change.",
    "no_effective_date": "The work applies to the {label_rec.entrance} entrance, but it has no effective date to compare with the {label_rec.observed} observation. I can't establish which came first.",
    "unrelated_entrance": "The {work_rec.effective} work was at the {work_rec.entrance} entrance, not the {label_rec.entrance} entrance. That record doesn't make this observation stale.",
    "unrelated_feature": "The work concerns {work_rec.site}, not {label_rec.site}. Even with the same entrance name, it is not evidence that this observation is stale.",
    "no_observation_date": "The matching entrance work took effect on {work_rec.effective}, but the label's survey date is missing. I can't determine which came first.",
}

SIMULATIONS = {
    "label": (direct_case, _label),
    "work": (direct_case, _work),
    "publisher": (direct_case, _publisher),
    "survey_note": (direct_case, _survey_note),
    "directory": (direct_case, _directory),
}

SCHEMA = Schema(
    id="map_access_label_temporal_validity",
    offer_all_tools=True,
    tools=(
        Tool(
            "label",
            ("step_free_record", "read_access_label"),
            (
                "Read the observation date, entrance and work link.",
                "Get the label's scope and dated survey reference.",
            ),
            (_LABEL,),
        ),
        Tool(
            "work",
            ("entrance_work_log", "read_entrance_change"),
            (
                "Read entrance work scope and actual effective date.",
                "Get the affected entrance and effective day from a work record.",
            ),
            (_WORK,),
        ),
        Tool(
            "publisher",
            ("works_record_owner", "change_publisher"),
            (
                "Find the team that filed a work record.",
                "Read the issuing team on an entrance work log.",
            ),
            (_WORK,),
        ),
        Tool(
            "survey_note",
            ("survey_occasion", "observation_reason"),
            (
                "Get the reason for the label's survey visit.",
                "Read the visit type in the observation log.",
            ),
            (_LABEL,),
        ),
        Tool(
            "directory",
            ("mapped_entry_list", "lookup_site_doors"),
            (
                "List entrances at the label's site.",
                "Get the mapped entrance names, not their claims.",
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
                        Call("label", label="{label}", save_as="label_rec"),
                        Call("work", work="{label_rec.work}", save_as="work_rec"),
                        Assistant((_FINDINGS[cohort],)),
                    ),
                ),
                partial(_cases, cohort=cohort),
            )
            for cohort in _COHORTS
        ),
        Task(
            "issuer",
            (
                (
                    User(
                        (
                            "Which team filed the work record {work}?",
                            "Can you get the department responsible for issuing {work}?",
                            "Tell me who published entrance work log {work}.",
                        )
                    ),
                    Call("publisher", work="{work}"),
                    Assistant(("The record was issued by {result.publisher}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "visit_purpose",
            (
                (
                    User(
                        (
                            "Why did the surveyor visit the entrance behind {label}?",
                            "What kind of visit produced the observation on {label}?",
                            "Check the survey occasion for {label}; I don't need dates.",
                        )
                    ),
                    Call("survey_note", label="{label}"),
                    Assistant(("The occasion was a {result.occasion}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "site_directory",
            (
                (
                    User(
                        (
                            "What entrances does the map list for the site behind {label}?",
                            "Read the entrance directory for {label}'s site, without checking the work log.",
                            "Give me the door names mapped for the place on {label}.",
                        )
                    ),
                    Call("directory", label="{label}"),
                    Assistant(("{result.site}: {result.entrances}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
