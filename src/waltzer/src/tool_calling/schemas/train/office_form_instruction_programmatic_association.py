"""Bind field instructions as descriptions without borrowing or replacing a field name."""

from functools import partial
from itertools import product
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


LABELS = (
    "Invoice",
    "Booking",
    "Delivery",
    "Request",
    "Project",
    "Payment",
    "Transfer",
    "Return",
    "Claim",
    "Permit",
    "Grant",
    "Voucher",
    "Receipt",
    "Order",
    "Service",
)
PREFIXES = (
    "AR",
    "CN",
    "GD",
    "WP",
    "PK",
    "TR",
    "JE",
    "ST",
    "QT",
    "ZH",
    "XL",
    "RB",
    "VN",
    "FB",
    "KE",
)
AREAS = dict(
    zip(
        PREFIXES,
        (
            "Intake",
            "Review",
            "Dispatch",
            "Archive",
            "Accounts",
            "Changes",
            "Feedback",
            "Follow-up",
            "Approval",
            "Processing",
            "Receiving",
            "Renewal",
            "Support",
            "Tracking",
            "Confirmation",
        ),
        strict=True,
    )
)


def _fixtures():
    rng = Random(56123)
    worlds = list(product(LABELS, PREFIXES, ("ready", "current", "shared", "hidden")))
    rng.shuffle(worlds)
    captures = Random("form instruction captures").sample(range(1 << 24), len(worlds))
    for number, (label, prefix, state) in enumerate(worlds):
        field = f"F{number:03d}"
        area = AREAS[prefix]
        label_text = f"{label} reference"
        name = f"{label_text} — {area}"
        neighbor = (
            f"{rng.choice([value for value in LABELS if value != label])} reference"
        )
        neighbor_ref = f"F{rng.randrange(1000, 9000)}"
        target, shared, other, distractor = (
            f"N{n:02d}" for n in rng.sample(range(10, 99), 4)
        )
        wording = (
            f"Prefix {prefix} plus {rng.randint(3, 8)} digits.",
            "Copy the reference as printed.",
            f"Use prefix {prefix}, no spaces.",
            f"Enter {prefix} in capitals.",
        )
        notes = dict(
            zip(
                (target, shared, other, distractor),
                rng.sample(wording, len(wording)),
                strict=True,
            )
        )
        shown = [
            (ref, notes[ref])
            for ref in (other, shared, distractor if state == "hidden" else target)
        ]
        rng.shuffle(shown)
        owners = [
            (target, "both" if state == "shared" else field),
            (shared, "both"),
            (other, neighbor_ref),
        ]
        rng.shuffle(owners)
        old = target if state == "current" else rng.choice(("none", shared, other))
        if state in ("shared", "hidden"):
            old = rng.choice((old, target))
        spoken, out_ref = rng.choice(
            ((name, target),) * 3 + ((name, old), (neighbor, target))
        )
        mismatch = []
        if spoken != name:
            mismatch.append(f"name is {spoken!r}, expected {name!r}")
        if out_ref != target:
            mismatch.append(f"instruction is {out_ref}, expected {target}")
        proof = (
            f"Export mismatch: {'; '.join(mismatch)}."
            if mismatch
            else f"Export confirms {name!r} is still the name and {target} is its instruction."
        )
        reason = (
            f"The visible candidates are shared or assigned to the other field. Which note is for {name} alone?"
            if state == "shared"
            else f"The note approved for {name} ({target}) isn't visible here. Can you confirm the instruction to use?"
            if state == "hidden"
            else f"{target} is already attached to {name}."
        )
        yield (
            field,
            {
                "key": (label, prefix),
                "state": state,
                "name": name,
                "label": label_text,
                "area": area,
                "neighbor": neighbor,
                "neighbor_ref": neighbor_ref,
                "shown": shown,
                "owners": owners,
                "target": target,
                "old": old,
                "proof": proof,
                "reason": reason,
                "capture": f"{captures[number]:06x}" if state == "ready" else None,
                "spoken": spoken,
                "out_ref": out_ref,
            },
        )


FIELDS = dict(_fixtures())


def _visible(field):
    record = FIELDS[field]
    return {
        "label": record["label"],
        "beside": [record["neighbor_ref"], record["neighbor"]],
        "visible_notes": record["shown"],
    }


def _properties(field):
    record = FIELDS[field]
    return {"name": record["name"], "instruction": record["old"]}


def _ownership(field):
    record = FIELDS[field]
    return {"form_section": record["area"], "note_owners": record["owners"]}


def _bind(field, note):
    record = FIELDS[field]
    eligible = (note, field) in record["owners"] and any(
        ref == note for ref, _ in record["shown"]
    )
    if not eligible or note == record["old"]:
        raise ValueError(
            "Expected a new, visible instruction approved for this field alone"
        )
    return {"capture": record["capture"]}


def _export(field, capture):
    record = FIELDS[field]
    if record["capture"] is None or capture != record["capture"]:
        raise ValueError("Capture belongs to another field")
    return {"spoken_name": record["spoken"], "instruction_ref": record["out_ref"]}


def _cases(rng, count, *, states):
    pool = {}
    for field, record in FIELDS.items():
        if not states or record["state"] in states:
            pool.setdefault(record["key"], []).append(field)
    for key in rng.sample(tuple(pool), count):
        field = rng.choice(pool[key])
        record = FIELDS[field]
        yield {
            "field": field,
            "target": record["target"],
            "reason": record["reason"],
            "proof": record["proof"],
        }


FIELD = Parameter(("field", "control_key"))
VISIBLE = Call("visible", field="{field}", save_as="page")
PROPERTIES = Call("properties", field="{field}", save_as="props")
OWNERSHIP = Call("ownership", field="{field}", save_as="owners")
EVIDENCE = (VISIBLE, OWNERSHIP, PROPERTIES)
APPLY = User(
    (
        "Attach a needed instruction to {field} only if it's visible and approved for that field alone. Keep its name and verify in the reader export.",
        "Fix only {field}'s instruction association if a visible note is assigned solely to it and isn't already linked. Preserve the name; check the export.",
        "Link the approved single-field instruction on {field} if visible and needed. Don't rename the field or edit its neighbor. Verify both properties in the export.",
    )
)
PREVIEW = User(
    (
        "Suggest a change to {field}'s instruction link only if needed and supported by visible text approved for it alone. Don't write.",
        "Read-only check of {field}: what note would you attach, if any, given visibility, assignment and the current link? Preserve its name.",
        "Preview an instruction repair on {field} if a visible note is approved just for it and isn't already linked. No edits.",
    )
)


def _task(id, steps, *states):
    return Task(id, (steps,), partial(_cases, states=states))


SCHEMA = Schema(
    "office_form_instruction_programmatic_association",
    (
        Tool(
            "visible",
            ("read_form_labels_notes", "inspect_visible_field_text"),
            (
                "Read labels and nearby visible note IDs and text.",
                "Get the printed controls and instructions.",
            ),
            (FIELD,),
        ),
        Tool(
            "properties",
            ("read_accessible_field", "inspect_field_associations"),
            (
                "Read the accessible name and attached instruction ref.",
                "Get stored name and description link.",
            ),
            (FIELD,),
        ),
        Tool(
            "ownership",
            ("read_instruction_assignments", "inspect_note_owners"),
            (
                "Read approved note owners; both means shared.",
                "Get note-to-field assignments, including shared notes.",
            ),
            (FIELD,),
        ),
        Tool(
            "bind",
            ("set_field_instruction", "write_description_association"),
            (
                "Attach a note as the instruction of one field; leave its name alone.",
                "Set only the selected control's description reference.",
            ),
            (FIELD, Parameter(("note", "instruction_ref"))),
        ),
        Tool(
            "export",
            ("read_control_export", "inspect_spoken_control"),
            (
                "Read exported name and instruction reference for an edit capture.",
                "Inspect the reader capture of one changed field.",
            ),
            (FIELD, Parameter(("capture", "snapshot"))),
        ),
    ),
    (
        _task(
            "visible-form-context",
            (
                User(
                    (
                        "Which instructions are visible beside {field}?",
                        "Read the notes printed near {field}, not its accessibility settings.",
                        "What text does the page show around {field}?",
                    )
                ),
                VISIBLE,
                Assistant(
                    (
                        "Beside {page.label} and {page.beside}, visible notes are {page.visible_notes}.",
                    )
                ),
            ),
        ),
        _task(
            "current-association",
            (
                User(
                    (
                        "What name and instruction are currently attached to {field}?",
                        "Read {field}'s accessibility properties, without changing anything.",
                        "What's the screen-reader name and which instruction ref is stored for {field}?",
                    )
                ),
                PROPERTIES,
                Assistant(
                    ("Name: {props.name}; instruction reference: {props.instruction}.",)
                ),
            ),
        ),
        _task(
            "instruction-ownership",
            (
                User(
                    (
                        "Which notes are approved for each field around {field}?",
                        "Check the instruction assignments near {field}, including any shared notes.",
                        "Read the assignment record for notes near {field}; no edits.",
                    )
                ),
                OWNERSHIP,
                Assistant(("Approved owners by note: {owners.note_owners}.",)),
            ),
        ),
        _task(
            "attach-needed-instruction",
            (
                APPLY,
                *EVIDENCE,
                Call("bind", field="{field}", note="{target}", save_as="edit"),
                Call(
                    "export",
                    field="{field}",
                    capture="{edit.capture}",
                    save_as="reader",
                ),
                Assistant(("{proof}",)),
            ),
            "ready",
        ),
        *(
            _task(
                f"attach-{state}",
                (APPLY, *EVIDENCE, Assistant(("No edit. {reason}",))),
                state,
            )
            for state in ("current", "shared", "hidden")
        ),
        _task(
            "preview-new-association",
            (
                PREVIEW,
                *EVIDENCE,
                Assistant(
                    (
                        "I'd attach {target} as the instruction and leave the name {props.name} alone. No edit.",
                    )
                ),
            ),
            "ready",
        ),
        _task(
            "preview-current",
            (PREVIEW, *EVIDENCE, Assistant(("No edit proposed. {reason}",))),
            "current",
        ),
        _task(
            "preview-no-eligible-note",
            (PREVIEW, *EVIDENCE, Assistant(("No edit proposed. {reason}",))),
            "shared",
            "hidden",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "visible": (direct_case, _visible),
    "properties": (direct_case, _properties),
    "ownership": (direct_case, _ownership),
    "bind": (direct_case, _bind),
    "export": (direct_case, _export),
}
