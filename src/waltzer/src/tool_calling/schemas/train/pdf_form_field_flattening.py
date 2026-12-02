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


FIELDS = (
    ("room", ("Ash", "Elm", "Oak", "Cedar", "Maple")),
    ("shift", ("AM", "PM", "night", "full day")),
    ("layout", ("rows", "circle", "boardroom", "cabaret")),
    ("count", ("8", "12", "25", "30", "48", "60")),
    ("program", ("orientation", "workshop", "rehearsal", "drop-in")),
    ("sign_in", ("desk", "door", "online", "not needed")),
    ("equipment", ("projector", "whiteboard", "laptop", "none")),
    ("access", ("ramp", "lift", "step-free entrance", "standard")),
    ("refreshments", ("water", "tea", "boxed lunch", "none")),
    ("day", ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")),
    ("contact", ("front desk", "floor lead", "event host", "booking office")),
    ("cleanup", ("venue staff", "event crew", "attendees", "custodian")),
)


def _catalog():
    rng = Random(523174)
    outcomes = ("ready", "stale values", "live widgets", "both") * 240
    versions = iter(rng.sample(range(1000, 10000), 3 * len(outcomes)))
    forms, captures = {}, {}
    for outcome in outcomes:
        master, draft, copy = (f"F{next(versions)}" for _ in range(3))
        fields = rng.sample(FIELDS, rng.randrange(2, 8))
        values = tuple((name, rng.choice(options)) for name, options in fields)
        appearances = list(values)
        # A stale appearance can show an older answer or an empty field.
        if outcome in ("stale values", "both"):
            for i in rng.sample(
                range(len(fields)), rng.randint(1, min(3, len(fields)))
            ):
                name, options = fields[i]
                old_values = [value for value in options if value != values[i][1]]
                appearances[i] = (name, rng.choice([*old_values, "blank"]))
        widgets = (
            rng.randint(1, len(fields)) if outcome in ("live widgets", "both") else 0
        )
        forms[master] = (values, draft, copy)
        captures[draft] = (tuple(appearances), widgets)
    return forms, captures


FORMS, CAPTURES = _catalog()


def _summary(values):
    return ", ".join(f"{name}={value}" for name, value in values)


def inspect_master(master):
    values, _, _ = FORMS[master]
    return {"stored": _summary(values), "widgets": len(values)}


def stage_proof(master):
    return {"proof": FORMS[master][1]}


def inspect_proof(proof):
    visible, widgets = CAPTURES[proof]
    return {"visible": _summary(visible), "widgets": widgets}


def blank_copy(master):
    return {"copy": FORMS[master][2], "fields": len(FORMS[master][0])}


def export_responses(master):
    values = FORMS[master][0]
    return {
        "header": ",".join(name for name, _ in values),
        "row": ",".join(value for _, value in values),
    }


def cases(rng, count, kind):
    candidates = []
    for master, (stored, proof, _) in FORMS.items():
        visible, widgets = CAPTURES[proof]
        outcome = "match" if visible == stored and not widgets else "mismatch"
        if kind in ("any", outcome):
            candidates.append((master, proof))
    for master, proof in rng.sample(candidates, count):
        yield {"master": master, "proof_id": proof}


MASTER = Call("inspect_master", save_as="source", master="{master}")
STATIC = User(
    (
        "Stage a flattened proof of {master}. Check its visible values and make sure no fields are live before I use it. Keep the master untouched.",
        "I need a static filled proof from {master}, not a fillable PDF. Stage a copy, then check it against stored answers and confirm zero widgets.",
        "Make a static proof copy of {master}. Verify both the printed answers and the absence of widgets; don't touch the original.",
    )
)
STAGE = Call("stage_proof", save_as="draft", master="{master}")
CHECK = Call("inspect_proof", save_as="capture", proof="{draft.proof}")


def _task(task_id, kind, *trace):
    return Task(task_id, (trace,), partial(cases, kind=kind))


SCHEMA = Schema(
    "pdf_form_field_flattening",
    (
        Tool(
            "inspect_master",
            ("read_form_state", "inspect_pdf_fields"),
            (
                "Read master values and widget count.",
                "Inspect filled master without changing it.",
            ),
            (Parameter(("master", "form")),),
        ),
        Tool(
            "stage_proof",
            ("stage_flat_proof", "flatten_copy"),
            (
                "Stage a static proof from form appearances.",
                "Flatten a separate proof; keep the master.",
            ),
            (Parameter(("master", "form")),),
        ),
        Tool(
            "inspect_proof",
            ("read_rendered_proof", "check_proof_page"),
            (
                "Read proof appearance and remaining widgets.",
                "Inspect rendered values and live fields.",
            ),
            (Parameter(("proof", "draft")),),
        ),
        Tool(
            "blank_copy",
            ("copy_fillable_blank", "make_empty_form"),
            ("Create blank fillable copy.", "Copy widgets to an empty derivative."),
            (Parameter(("master", "form")),),
        ),
        Tool(
            "export_responses",
            ("responses_csv", "read_answer_row"),
            (
                "Export separate response CSV.",
                "Read answers as CSV without editing PDF.",
            ),
            (Parameter(("master", "form")),),
        ),
    ),
    (
        _task(
            "stage_verified_static",
            "match",
            STATIC,
            MASTER,
            STAGE,
            CHECK,
            Assistant(
                (
                    "Proof {draft.proof} is ready: {capture.visible} matches the master, and no widgets remain. The master was untouched.",
                )
            ),
        ),
        _task(
            "stage_failed_verification",
            "mismatch",
            STATIC,
            MASTER,
            STAGE,
            CHECK,
            Assistant(
                (
                    "Don't use staged proof {draft.proof}. It shows {capture.visible} with {capture.widgets} live widgets; expected {source.stored} with zero. The master was untouched.",
                )
            ),
        ),
        _task(
            "create_fillable_derivative",
            "any",
            User(
                (
                    "Make a separate blank fillable copy of {master} for the next person; preserve the master.",
                    "Duplicate {master} with working fields but no saved answers. Keep the original unchanged.",
                    "I need an empty derivative of {master} that people can still type into, not a flattened proof.",
                )
            ),
            Call("blank_copy", master="{master}"),
            Assistant(
                (
                    "Blank fillable copy {result.copy} has {result.fields} fields. The master was untouched.",
                )
            ),
        ),
        _task(
            "export_answers_only",
            "any",
            User(
                (
                    "Export answers from {master} as a separate CSV, without creating or changing any PDF.",
                    "Give me the CSV header and one response row from {master}. Leave the form alone.",
                    "I only need a CSV of the stored values in {master}, not a proof or a copy.",
                )
            ),
            Call("export_responses", master="{master}"),
            Assistant(
                (
                    "CSV header: {result.header}\nResponse: {result.row}\nNo PDF changes.",
                )
            ),
        ),
        _task(
            "inspect_current_proof",
            "any",
            User(
                (
                    "What does staged proof {proof_id} visibly show, and are any widgets still live? Just inspect it.",
                    "Read the rendered values and live widget count on proof {proof_id}. Don't create anything.",
                    "Check proof {proof_id} as it stands: displayed answers and remaining controls, please.",
                )
            ),
            Call("inspect_proof", proof="{proof_id}"),
            Assistant(
                ("Rendered values: {result.visible}. Live widgets: {result.widgets}.",)
            ),
        ),
        _task(
            "inspect_ambiguous_request",
            "any",
            User(
                (
                    "Can you prep {master} for handoff? First tell me whether it has editable fields.",
                    "Check {master} for live form fields; I'm not sure what format I need to hand over yet.",
                    "Before we choose a handoff format for {master}, see whether it still has fillable controls.",
                )
            ),
            MASTER,
            Assistant(
                (
                    "{master} has {source.widgets} fillable fields. Nothing changed. Do you need a static proof, a blank fillable copy, or just the answers?",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    fn.__name__: (direct_case, fn)
    for fn in (inspect_master, stage_proof, inspect_proof, blank_copy, export_responses)
}
