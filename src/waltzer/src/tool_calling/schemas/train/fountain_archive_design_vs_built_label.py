"""Attribute exact fountain feature claims without treating a proposal as observation."""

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


_STATES = ("observed", "dedication", "proposed", "unattested")
_FEATURES = (
    "bronze rim",
    "stone rim",
    "shell spout",
    "reed spout",
    "four-jet ring",
    "six-jet ring",
    "tile apron",
    "cobbled apron",
    "round basin",
    "octagonal basin",
    "lion mask",
    "fish mask",
)
_PLACES = (
    "East Court",
    "Spindle Green",
    "Market Steps",
    "Pear Walk",
    "Mill Square",
    "Quay Court",
)


def _fixtures():
    rng = Random(827471)
    states = list(_STATES) * 256
    rng.shuffle(states)
    weeks = rng.sample(range(5200), len(states))
    for state, week in zip(states, weeks):
        label, visit, receipt = (
            f"{value:011x}" for value in rng.sample(range(1 << 44), 3)
        )
        place, other_place = rng.sample(_PLACES, 2)
        feature, *others = rng.sample(_FEATURES, 4)
        wrong_site = state != "observed" and rng.choice((True, False))
        plan = (
            feature
            if state == "proposed"
            or (state in ("observed", "dedication") and rng.randrange(2))
            else others[0]
        )
        plaque = (
            feature
            if state == "dedication" or (state == "observed" and rng.randrange(2))
            else others[1]
        )
        surveyed = (
            feature
            if state == "observed" or (wrong_site and rng.randrange(2))
            else others[2]
        )
        base = date(1870, 1, 1) + timedelta(weeks=week)

        def dated(after):
            return (base + timedelta(days=after + rng.randrange(7))).isoformat()

        yield (
            label,
            (
                state,
                {"site": place, "claim": feature, "field_report": visit},
                {"date": dated(0), "proposed": plan},
                {"date": dated(1120), "dedication_text": plaque},
                {
                    "site": other_place if wrong_site else place,
                    "date": dated(3815),
                    "seen": surveyed,
                },
                receipt,
            ),
        )


_LABELS = dict(_fixtures())
_VISITS = {
    label["field_report"]: survey for _, label, _, _, survey, _ in _LABELS.values()
}


def _label(label):
    return _LABELS[label][1]


def _plan(label):
    return _LABELS[label][2]


def _dedication(label):
    return _LABELS[label][3]


def _survey(report):
    return _VISITS[report]


def _tag(label, source):
    _, draft, _, _, survey, receipt = _LABELS[label]
    if source != draft["field_report"] or (survey["site"], survey["seen"]) != (
        draft["site"],
        draft["claim"],
    ):
        return {"status": "not filed"}
    return {"receipt": receipt}


def _cases(rng, count, *, state=None):
    pool = [key for key, row in _LABELS.items() if state is None or row[0] == state]
    for key in rng.sample(pool, count):
        yield {"label": key, "report": _LABELS[key][1]["field_report"]}


_PLAN = Call("plan", label="{label}", save_as="plan")
_DEDICATION = Call("dedication", label="{label}", save_as="plaque")
_REVIEW = User(
    (
        "Audit label {label} against the plan, dedication, and field report. Tag it only if the report actually saw that feature at the label site; otherwise prefer dedication over plan and leave it alone.",
        "For {label}, compare all three sources. File an observed tag only for the exact feature at the right site. If not observed, say whether dedication or design (in that order) supports it; don't edit.",
        "Check the draft claim on {label} using design, dedication and field notes. Save an observed tag only with an exact site and feature match; otherwise just attribute it to the dedication, the proposal, or neither.",
    )
)


def _review(state):
    steps = (
        Call("label", label="{label}", save_as="draft"),
        _PLAN,
        _DEDICATION,
        Call("survey", report="{draft.field_report}", save_as="survey"),
    )
    if state == "observed":
        steps += (
            Call(
                "tag", label="{label}", source="{draft.field_report}", save_as="filed"
            ),
        )
        reply = "The field report of {survey.date} independently saw the {draft.claim} at {draft.site}. Observed tag filed: {filed.receipt}."
    elif state == "dedication":
        reply = "The {plaque.date} dedication names the {draft.claim}, but the report saw {survey.seen} at {survey.site}. Dedication claim, not independently observed; no edit."
    elif state == "proposed":
        reply = "The {plan.date} plan proposed the {draft.claim}; the dedication and the reported sighting ({survey.seen} at {survey.site}) don't substantiate it there. No edit."
    else:
        reply = "None of these sources attests to the {draft.claim} at {draft.site}. The report saw {survey.seen} at {survey.site}. No tag filed."
    return Task(
        state, ((_REVIEW, *steps, Assistant((reply,))),), partial(_cases, state=state)
    )


def _read(task_id, prompts, call, reply):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), _cases)


_LABEL = Parameter(("label", "draft_ref"))
_REPORT = Parameter(("report", "inspection_ref"))
SCHEMA = Schema(
    "fountain_archive_design_vs_built_label",
    (
        Tool(
            "label",
            ("read_feature_label", "open_caption_draft"),
            (
                "Read a draft's exact feature, site and field report key.",
                "Open the archival label and its inspection cross-reference.",
            ),
            (_LABEL,),
        ),
        Tool(
            "plan",
            ("read_fountain_design", "open_proposal_sheet"),
            (
                "Read the proposed feature for a label.",
                "Find the design sheet's feature and date.",
            ),
            (_LABEL,),
        ),
        Tool(
            "dedication",
            ("read_dedication", "open_plaque_transcript"),
            (
                "Read the dedication wording and date.",
                "Look up a label's dedication transcript, not an inspection.",
            ),
            (_LABEL,),
        ),
        Tool(
            "survey",
            ("read_site_report", "open_field_notes"),
            (
                "Use the field report key to read the site and feature actually seen.",
                "Fetch a dated firsthand site observation.",
            ),
            (_REPORT,),
        ),
        Tool(
            "tag",
            ("file_observed_tag", "record_built_evidence"),
            (
                "Save an observed tag with the supporting field report ID.",
                "File a local label classification backed by firsthand evidence.",
            ),
            (_LABEL, Parameter(("source", "field_report"))),
        ),
    ),
    (
        *(_review(state) for state in _STATES),
        _read(
            "design_text",
            (
                "What was proposed on the design sheet for {label}?",
                "Find the planned feature for {label}.",
                "Give me the feature from the proposal and its date for {label}.",
            ),
            _PLAN,
            "The {plan.date} design proposes a {plan.proposed}.",
        ),
        _read(
            "dedication_text",
            (
                "What does the dedication say for {label}?",
                "Transcribe the feature from the dedication for {label}.",
                "Look up the dedication date and named feature on {label}.",
            ),
            _DEDICATION,
            "The {plaque.date} dedication names a {plaque.dedication_text}.",
        ),
        _read(
            "field_observation",
            (
                "What was actually seen in field report {report}?",
                "Read site report {report} for the date and feature.",
                "Give me the firsthand observation from {report}.",
            ),
            Call("survey", report="{report}"),
            "On {result.date}, a {result.seen} was seen at {result.site}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("label", _label),
        ("plan", _plan),
        ("dedication", _dedication),
        ("survey", _survey),
        ("tag", _tag),
    )
}
