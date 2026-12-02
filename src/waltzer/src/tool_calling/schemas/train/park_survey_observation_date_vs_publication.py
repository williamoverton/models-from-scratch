"""Distinguish field observation, metadata revision, and release dates in park records."""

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


def _records():
    rng = Random(62131)
    masks = [mask for mask in range(16) for _ in range(208)]
    rng.shuffle(masks)
    ids = iter(rng.sample(range(0x10000, 0x100000), len(masks) * 3))
    for mask in masks:
        bulletin, card, notebook = (f"{next(ids):05X}" for _ in range(3))
        edited = date(2016, 1, 1) + timedelta(days=rng.randrange(3600))
        observed = (
            edited if mask & 1 else edited - timedelta(days=rng.randrange(1, 360))
        )
        released = edited + timedelta(days=rng.randrange(1, 75))
        published_observation = (
            edited - timedelta(days=rng.randrange(1, 30)) if mask & 2 else edited
        )
        distribution = (
            released + timedelta(days=rng.choice((-3, -1, 1, 2, 5)))
            if mask & 8
            else released
        )
        recorded = observed.isoformat()[:7] if mask & 4 else observed.isoformat()
        yield (
            bulletin,
            (
                card,
                notebook,
                recorded,
                edited.isoformat(),
                released.isoformat(),
                published_observation.isoformat(),
                distribution.isoformat(),
            ),
        )


_BULLETINS = dict(_records())
_CARDS = {row[0]: bulletin for bulletin, row in _BULLETINS.items()}
_NOTEBOOKS = {row[1]: bulletin for bulletin, row in _BULLETINS.items()}


def _bulletin(bulletin):
    card, notebook, _, edited, released, shown, _ = _BULLETINS[bulletin]
    return {
        "card": card,
        "notebook": notebook,
        "revised": edited,
        "released": released,
        "shown_obs": shown,
    }


def _observation(notebook):
    recorded = _BULLETINS[_NOTEBOOKS[notebook]][2]
    return {
        "observed": recorded,
        "precision": "day" if len(recorded) == 10 else "month",
    }


def _reason(row):
    _, _, observed, edited, _, shown, _ = row
    issues = []
    if len(observed) != 10:
        issues.append("notebook gives only a month")
    elif observed >= edited:
        issues.append("field day does not precede revision")
    if shown != edited:
        issues.append("displayed observation is not the revision day")
    return "; ".join(issues)


def _preview(bulletin):
    row = _BULLETINS[bulletin]
    reason = _reason(row)
    if reason:
        return {
            "reason": reason,
            "notebook_obs": row[2],
            "shown_obs": row[5],
            "revised": row[3],
        }
    return {"from": row[5], "to": row[2]}


def _stage(card, notebook, field_day):
    bulletin = _CARDS[card]
    row = _BULLETINS[bulletin]
    if bulletin != _NOTEBOOKS[notebook] or field_day != row[2] or _reason(row):
        return {"status": "refused"}
    return {"status": "staged"}


def _distribution(bulletin):
    return {"released": _BULLETINS[bulletin][-1]}


def _cases(rng, count, *, eligible=None, agrees=None):
    pool = [
        {"bulletin": bulletin, "notebook": row[1], "reason": _reason(row)}
        for bulletin, row in _BULLETINS.items()
        if (eligible is None or eligible == (not _reason(row)))
        and (agrees is None or agrees == (row[4] == row[6]))
    ]
    return rng.sample(pool, count)


BULLETIN = Parameter(("bulletin", "survey_release"))
NOTEBOOK = Parameter(("notebook", "field_log_ref"))
PUBLIC = Call("bulletin", bulletin="{bulletin}", save_as="public")
FIELD = Call("observation", notebook="{public.notebook}", save_as="field")
DISTRIBUTION = Call("distribution", bulletin="{bulletin}", save_as="distribution")
TIMELINE = "Notebook observation: {field.observed} ({field.precision} precision); metadata revision: {public.revised}; release: {public.released}. The bulletin labels {public.shown_obs} as the observation. These dates do not establish current field conditions."
CORRECT = User(
    (
        "For bulletin {bulletin}, stage a correction only if its observation field shows the metadata revision day and the linked notebook gives an exact earlier field day. Don't publish it.",
        "Queue a draft date fix for {bulletin} only if the observation equals the revision date and the notebook records a day before it. Leave the release alone.",
        "Check {bulletin} for a revision date copied into the observation field. Stage the notebook's earlier exact day only if both facts are documented.",
    )
)
PREVIEW = User(
    (
        "Preview the revision-as-observation correction for {bulletin} if eligible; don't stage it.",
        "Show the draft date fix for {bulletin} or the reason it's unavailable. No changes.",
        "Run the date correction preview for {bulletin}, read-only. Don't queue anything.",
    )
)
VERIFY = User(
    (
        "Verify the posted release day for {bulletin} against the separate distribution log, without editing either.",
        "Do the bulletin {bulletin} and the distribution register agree on release day? No corrections.",
        "Compare the release date on {bulletin} with its recorded distribution date, not with a field or revision day.",
    )
)

SIMULATIONS = {
    "bulletin": (direct_case, _bulletin),
    "observation": (direct_case, _observation),
    "preview": (direct_case, _preview),
    "stage": (direct_case, _stage),
    "distribution": (direct_case, _distribution),
}

SCHEMA = Schema(
    id="park_survey_observation_date_vs_publication",
    offer_all_tools=True,
    tools=(
        Tool(
            "bulletin",
            ("read_survey_bulletin", "open_release_card"),
            (
                "Read bulletin dates and its linked field notebook reference.",
                "Get release, metadata revision and displayed observation dates.",
            ),
            (BULLETIN,),
        ),
        Tool(
            "observation",
            ("read_field_observation_date", "open_notebook_date"),
            (
                "Read notebook observation date and date precision.",
                "Get the recorded field date, not a publication date.",
            ),
            (NOTEBOOK,),
        ),
        Tool(
            "preview",
            ("preview_revision_date_fix", "draft_observation_date_fix"),
            (
                "Preview a fix for a revision date copied over an earlier exact field day.",
                "Check revision-as-observation correction eligibility without staging a fix.",
            ),
            (BULLETIN,),
        ),
        Tool(
            "stage",
            ("stage_observation_date_fix", "queue_field_day_correction"),
            (
                "Stage an evidence-linked correction of the bulletin observation field only.",
                "Queue a local field-date correction; leave publication and revision dates unchanged.",
            ),
            (
                Parameter(("card", "bulletin_card_ref")),
                NOTEBOOK,
                Parameter(("field_day", "observation_date")),
            ),
        ),
        Tool(
            "distribution",
            ("read_distribution_log", "open_release_register"),
            (
                "Read the release date independently recorded by distribution.",
                "Retrieve a bulletin's release day from the distribution register.",
            ),
            (BULLETIN,),
        ),
    ),
    tasks=(
        Task(
            "chronology",
            (
                (
                    User(
                        (
                            "For {bulletin}, separate when the survey was observed, when metadata was revised, and when it went out.",
                            "What dates are actually documented for the observation, edit, and release of {bulletin}? Don't use release as a field date.",
                            "Trace {bulletin}'s chronology back to the field notebook, without assuming anything about the park today.",
                        )
                    ),
                    PUBLIC,
                    FIELD,
                    Assistant((TIMELINE,)),
                ),
            ),
            _cases,
        ),
        Task(
            "stage_fix",
            (
                (
                    CORRECT,
                    PUBLIC,
                    FIELD,
                    Call(
                        "stage",
                        card="{public.card}",
                        notebook="{public.notebook}",
                        field_day="{field.observed}",
                    ),
                    Assistant(
                        (
                            "Correction {result.status}: replace observation {public.shown_obs} with {field.observed}. Release {public.released} was not changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "blocked_fix",
            (
                (
                    CORRECT,
                    PUBLIC,
                    FIELD,
                    Assistant(
                        (
                            "Nothing staged: {reason}. Notebook {field.observed}; displayed observation {public.shown_obs}; metadata revision {public.revised}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        *(
            Task(
                f"preview_{kind}",
                (
                    (
                        PREVIEW,
                        Call("preview", bulletin="{bulletin}"),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, eligible=eligible),
            )
            for kind, eligible, reply in (
                (
                    "draft",
                    True,
                    "Preview only: replace observation {result.from} with notebook day {result.to}.",
                ),
                (
                    "ineligible",
                    False,
                    "No draft: {result.reason}. Notebook {result.notebook_obs}; shown observation {result.shown_obs}; revision {result.revised}.",
                ),
            )
        ),
        *(
            Task(
                f"release_{kind}",
                ((VERIFY, PUBLIC, DISTRIBUTION, Assistant((reply,))),),
                partial(_cases, agrees=agrees),
            )
            for kind, agrees, reply in (
                (
                    "agrees",
                    True,
                    "Both the bulletin and distribution log record release on {public.released}.",
                ),
                (
                    "disagrees",
                    False,
                    "The bulletin says release {public.released}; distribution records {distribution.released}. The records disagree.",
                ),
            )
        ),
        Task(
            "notebook_only",
            (
                (
                    User(
                        (
                            "What's the actual field observation date and date precision in {notebook}?",
                            "Check notebook {notebook} for the recorded survey date. Don't fill in an unspecified day.",
                            "Read observation timing from field record {notebook}, not publication metadata.",
                        )
                    ),
                    Call("observation", notebook="{notebook}"),
                    Assistant(
                        (
                            "Notebook observation: {result.observed} ({result.precision} precision). This is historical, not a statement about current conditions.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "distribution_only",
            (
                (
                    User(
                        (
                            "When did the distribution log say {bulletin} was released? Just read that register.",
                            "Show only the recorded distribution day for {bulletin}, not observation or edit dates.",
                            "Pull {bulletin}'s release day from the distribution record; don't reconcile it.",
                        )
                    ),
                    DISTRIBUTION,
                    Assistant(
                        ("The distribution register records {distribution.released}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
