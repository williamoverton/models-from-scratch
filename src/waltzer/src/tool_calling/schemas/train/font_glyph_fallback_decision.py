"""Diagnose whole-run shaping before changing one run's font assignment."""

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


SAMPLES = (
    ("A\u0301neas", "Latin", "mark"),
    ("office", "Latin", "liga"),
    ("شَمس", "Arabic", "mark"),
    ("العربية", "Arabic", "curs"),
    ("(한글)", "Hangul", "locl"),
    ("१२३", "Devanagari", "tnum"),
)
FACES = ("Alder Sans", "Fen Serif", "Mica Text", "Reed UI", "Tern Book", "Grove Mono")


@dataclass(frozen=True)
class Run:
    text: str
    script: str
    feature: str
    primary: str
    candidate: str
    primary_state: str
    candidate_state: str
    permitted: bool
    approval: str
    captured_face: str
    captured_feature: bool
    captured_notdef: bool


def _fixtures():
    rng = Random(86511)
    rows = {}
    for number in rng.sample(range(10000, 99999), 480):
        primary, candidate = rng.sample(FACES, 2)
        state = rng.choice(("ready", "ready", "missing glyph", "feature absent"))
        approval = rng.choice((primary, candidate))
        rows[f"G{number}"] = Run(
            *rng.choice(SAMPLES),
            primary,
            candidate,
            rng.choice(("ready", "missing glyph", "feature absent")),
            state,
            rng.choice((True, True, False)),
            approval,
            rng.choice((approval, approval, approval, primary, candidate)),
            rng.choice((True, True, True, False)),
            rng.choice((False, False, False, True)),
        )
    return rows


RUNS = _fixtures()


def _observation(state):
    return {
        "coverage": "complete" if state != "missing glyph" else "incomplete",
        "shaping": (
            "not tested"
            if state == "missing glyph"
            else "passed"
            if state == "ready"
            else "failed"
        ),
    }


def shape(run):
    row = RUNS[run]
    return {
        "feature": row.feature,
        "primary": row.primary,
        "candidate": row.candidate,
        "current": _observation(row.primary_state),
        "alternate": _observation(row.candidate_state),
    }


def policy(run):
    row = RUNS[run]
    return {"face": row.candidate, "allowed": row.permitted}


def source(run):
    row = RUNS[run]
    return {"text": row.text, "script": row.script, "required": row.feature}


def _can_assign(row):
    return (
        row.primary_state != "ready"
        and row.candidate_state == "ready"
        and row.permitted
    )


def assign(run, face):
    row = RUNS[run]
    if face != row.candidate or not _can_assign(row):
        raise ValueError(
            "a run override requires a needed, qualified, permitted replacement"
        )
    return {"face": face, "scope": "this run"}


def audit(run):
    row = RUNS[run]
    problems = []
    if row.captured_face != row.approval:
        problems.append(f"approved {row.approval}, rendered {row.captured_face}")
    if row.captured_notdef:
        problems.append("render contains .notdef")
    if not row.captured_feature:
        problems.append(f"render lacks {row.feature} shaping")
    return {
        "finding": "; ".join(problems)
        if problems
        else f"render matches {row.approval} with {row.feature} and no .notdef"
    }


def cases(rng, count, *, assignable=None):
    refs = [
        ref
        for ref, row in RUNS.items()
        if assignable is None or _can_assign(row) == assignable
    ]
    for ref in rng.choices(refs, k=count):
        yield {"run": ref}


RUN = Parameter(("run", "run_ref"))
PROBE = Call("shape", save_as="probe", run="{run}")
POLICY = Call("policy", save_as="policy", run="{run}")
CONDITIONAL = User(
    (
        "Fix {run} only if the current font fails and its candidate both shapes the whole run and is allowed. Change only this run.",
        "For {run}, switch to the proposed fallback only if the current font fails coverage or shaping and the replacement passes both and is permitted.",
        "Use the fallback on {run} only if needed, approved for this run, and good for every glyph and the required feature. Otherwise leave it alone.",
    )
)
DIAGNOSIS = (
    "{probe.primary}: {probe.current.coverage} coverage, required shaping {probe.current.shaping}. "
    "{probe.candidate}: {probe.alternate.coverage} coverage, required shaping {probe.alternate.shaping}."
)

SCHEMA = Schema(
    id="font_glyph_fallback_decision",
    offer_all_tools=True,
    tools=(
        Tool(
            "shape",
            ("probe_run_shaping", "check_font_coverage"),
            (
                "Compare current and candidate glyph coverage and required shaping.",
                "Measure coverage and the required feature for both faces.",
            ),
            (RUN,),
        ),
        Tool(
            "policy",
            ("read_run_fallback_policy", "lookup_allowed_fallback"),
            (
                "Read whether this run permits its proposed fallback.",
                "Get run-level permission for the candidate face.",
            ),
            (RUN,),
        ),
        Tool(
            "source",
            ("read_font_run_source", "lookup_shaping_input"),
            (
                "Read exact text, script, and required shaping feature.",
                "Get the original text run and shaping requirement.",
            ),
            (RUN,),
        ),
        Tool(
            "assign",
            ("assign_run_font", "set_run_font_override"),
            (
                "Apply a verified fallback to one run only.",
                "Set this run's font to the approved face.",
            ),
            (RUN, Parameter(("face", "font_family"))),
        ),
        Tool(
            "audit",
            ("audit_rendered_run", "verify_font_proof"),
            (
                "Compare a captured render with its approved face and shaping requirements.",
                "Check saved proof for font, missing glyphs, and shaping mismatches.",
            ),
            (RUN,),
        ),
    ),
    tasks=(
        Task(
            "authorized_override",
            (
                (
                    CONDITIONAL,
                    PROBE,
                    POLICY,
                    Call("assign", run="{run}", face="{probe.candidate}"),
                    Assistant(
                        ("Assigned {result.face} to {result.scope} only. " + DIAGNOSIS,)
                    ),
                ),
            ),
            partial(cases, assignable=True),
        ),
        Task(
            "keep_assignment",
            (
                (
                    CONDITIONAL,
                    PROBE,
                    POLICY,
                    Assistant(
                        (
                            DIAGNOSIS
                            + " Fallback permitted: {policy.allowed}. No change.",
                        )
                    ),
                ),
            ),
            partial(cases, assignable=False),
        ),
        Task(
            "diagnose_shaping",
            (
                (
                    User(
                        (
                            "Compare coverage and required feature support in the two fonts for {run}. Don't update it.",
                            "For {run}, tell me whether each face can both cover the text and shape it correctly.",
                            "Diagnose {run}: separate missing glyphs from shaping feature failure. No edits.",
                        )
                    ),
                    PROBE,
                    Assistant(("Required feature: {probe.feature}. " + DIAGNOSIS,)),
                ),
            ),
            cases,
        ),
        Task(
            "permission_only",
            (
                (
                    User(
                        (
                            "Is the proposed fallback allowed on {run}? Read policy only.",
                            "Before I decide about {run}, check whether the candidate face is permitted. Don't switch it.",
                            "Tell me the fallback permission for {run}; I don't need a glyph test.",
                        )
                    ),
                    POLICY,
                    Assistant(("{policy.face} permitted on {run}: {policy.allowed}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "exact_source",
            (
                (
                    User(
                        (
                            "Read the exact source text, script, and feature requirement for {run}.",
                            "What text and script go into {run}, and which feature must the font support?",
                            "Give me the shaping input for {run}, not the chosen font.",
                        )
                    ),
                    Call("source", run="{run}"),
                    Assistant(
                        (
                            "‘{result.text}’ is {result.script}; it requires {result.required}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "check_proof",
            (
                (
                    User(
                        (
                            "Audit the saved proof for {run} against its approved face and shaping requirements.",
                            "Did {run} render in the approved font with the required shaping and no missing glyphs? Check the captured proof.",
                            "Verify the actual render of {run}, not just the font assignment. Flag any mismatch.",
                        )
                    ),
                    Call("audit", run="{run}"),
                    Assistant(("Proof check: {result.finding}.",)),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "shape": (direct_case, shape),
    "policy": (direct_case, policy),
    "source": (direct_case, source),
    "assign": (direct_case, assign),
    "audit": (direct_case, audit),
}
