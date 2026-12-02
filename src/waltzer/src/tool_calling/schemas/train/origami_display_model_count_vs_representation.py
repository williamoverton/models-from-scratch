"""Count confirmed physical models separately from their representations."""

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


def _fixtures():
    rng = Random(9317)
    rows = {}
    for case, survey, check in zip(
        rng.sample(range(100, 900), 32),
        rng.sample(range(1000, 9900), 32),
        rng.sample(range(1000, 9900), 32),
    ):
        refs = [f"M{n}" for n in rng.sample(range(10, 99), 5)]
        planned = rng.sample(refs, rng.randint(1, 3))
        reserve = [ref for ref in refs if ref not in planned]
        physical = planned.copy()
        if len(physical) > 1 and rng.randrange(4) == 0:
            physical.remove(rng.choice(physical))
        if rng.randrange(5) == 0:
            physical.append(rng.choice(reserve))
        roster = planned.copy()
        if rng.randrange(5) == 0:
            roster.remove(rng.choice(roster))
        if rng.randrange(5) == 0:
            roster.append(rng.choice(reserve))
        mirror, print_source = rng.choices(physical + [None], k=2)
        obscured = rng.choice(("rear shape", "side outline", None, None))
        sightings = physical + rng.choices(physical, k=rng.randint(0, 2))
        rng.shuffle(sightings)
        rows[f"C{case}"] = (
            f"V{survey}",
            f"A{check}",
            sightings,
            mirror,
            print_source,
            obscured,
            sorted(roster),
        )
    return rows


CASES = _fixtures()
SURVEYS = {row[0]: row for row in CASES.values()}
AUDITS = {row[1]: row for row in CASES.values()}


def _cases(rng, count):
    for case in rng.choices(tuple(CASES), k=count):
        yield {"case": case}


def _display_refs(refs):
    return ", ".join(refs) or "none"


def _survey(case):
    survey, _, sightings, _, _, obscured, _ = CASES[case]
    return {
        "tagged_sightings": sightings,
        "unclassified": obscured or "none",
        "survey": survey,
    }


def _representations(case):
    _, _, _, mirror, print_source, *_ = CASES[case]
    return {
        "mirror_source": mirror or "unresolved",
        "print_source": print_source or "unresolved",
    }


def _roster(case):
    return {"listed": _display_refs(CASES[case][-1])}


def _count(survey):
    _, audit, sightings, _, _, obscured, _ = SURVEYS[survey]
    seen = sorted(set(sightings))
    qualifier = (
        f"at least {len(seen)}; {obscured} unclassified" if obscured else str(len(seen))
    )
    return {"count": qualifier, "confirmed": _display_refs(seen), "audit": audit}


def _audit(audit):
    _, _, sightings, _, _, obscured, roster = AUDITS[audit]
    seen = set(sightings)
    listed = set(roster)
    if seen != listed:
        verdict = "Recorded sets differ."
    elif obscured:
        verdict = "Confirmed sets match, but the survey is incomplete."
    else:
        verdict = "Confirmed physical set matches the roster."
    return {
        "verdict": verdict,
        "survey_only": _display_refs(sorted(seen - listed)),
        "roster_only": _display_refs(sorted(listed - seen)),
    }


CASE = Parameter(("case", "display_case"))
SCHEMA = Schema(
    id="origami_display_model_count_vs_representation",
    tools=(
        Tool(
            "survey",
            ("read_case_survey", "get_physical_sightings"),
            (
                "Read physical registered-tag sightings, occlusion and survey reference.",
                "Retrieve the floor survey, including repeated views.",
            ),
            (CASE,),
        ),
        Tool(
            "representations",
            ("read_representation_sources", "trace_display_images"),
            (
                "Read identified source models for the mirror and printed silhouette.",
                "Look up links from representations, leaving unknown origins open.",
            ),
            (CASE,),
        ),
        Tool(
            "roster",
            ("read_registrar_roster", "list_expected_models"),
            (
                "Read the independent expected-model roster by case.",
                "List registrar entries, not observed objects.",
            ),
            (CASE,),
        ),
        Tool(
            "count",
            ("count_confirmed_models", "tally_physical_display"),
            (
                "Count distinct tagged physical models, excluding images; use a survey reference.",
                "Deduplicate confirmed objects and flag an incomplete count by survey.",
            ),
            (Parameter(("survey", "survey_ref")),),
        ),
        Tool(
            "audit",
            ("audit_display_roster", "compare_model_sets"),
            (
                "Compare confirmed survey IDs with the independently kept roster by audit reference.",
                "Report observed-only and registrar-only IDs using the tally's audit reference.",
            ),
            (Parameter(("audit", "audit_ref")),),
        ),
    ),
    tasks=(
        Task(
            "survey_notes",
            (
                (
                    User(
                        (
                            "For {case}, list the floor sightings including repeats and anything unclear.",
                            "What registered-tag sightings are actually in the case survey for {case}?",
                            "Read the physical survey notes for {case}, not the registrar list.",
                        )
                    ),
                    Call("survey"),
                    Assistant(
                        (
                            "Sightings: {result.tagged_sightings}. Unclassified: {result.unclassified}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "image_links",
            (
                (
                    User(
                        (
                            "Which models do the mirror and printed silhouette in {case} represent?",
                            "Trace the two representations at {case} to source models if known.",
                            "Read the origin links for the reflected and printed views in {case}.",
                        )
                    ),
                    Call("representations"),
                    Assistant(
                        (
                            "Mirror source: {result.mirror_source}. Print source: {result.print_source}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "registrar_list",
            (
                (
                    User(
                        (
                            "Give me only the independent registration roster for {case}.",
                            "What does the registrar list for {case}, regardless of what the survey saw?",
                            "List the models expected in display case {case} according to the roster.",
                        )
                    ),
                    Call("roster"),
                    Assistant(("The roster lists {result.listed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_total",
            (
                (
                    User(
                        (
                            "How many registered physical models were confirmed in {case}? Don't count images.",
                            "Deduplicate the real models in {case}, flagging anything obscured.",
                            "Give me the physical count for {case}, not a count of views or silhouettes.",
                        )
                    ),
                    Call("survey", save_as="scene"),
                    Call("count", survey="{scene.survey}"),
                    Assistant(
                        (
                            "Physical tally: {result.count}. Confirmed IDs: {result.confirmed}. Reflections and prints are not counted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_total",
            (
                (
                    User(
                        (
                            "Check whether {case}'s physical tally matches the independent roster by ID.",
                            "Reconcile the observed registered models in {case} with the registrar list.",
                            "Does the survey for {case} agree with the roster? Report exceptions and uncertainty.",
                        )
                    ),
                    Call("survey", save_as="scene"),
                    Call("count", save_as="tally", survey="{scene.survey}"),
                    Call("audit", audit="{tally.audit}"),
                    Assistant(
                        (
                            "{result.verdict} Physical tally: {tally.count}. Survey only: {result.survey_only}. Roster only: {result.roster_only}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "survey": (direct_case, _survey),
    "representations": (direct_case, _representations),
    "roster": (direct_case, _roster),
    "count": (direct_case, _count),
    "audit": (direct_case, _audit),
}
