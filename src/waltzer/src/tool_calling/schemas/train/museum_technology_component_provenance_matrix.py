"""Assign provenance only from evidence for the exact displayed component."""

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

OBJECTS = (
    "ticket printer",
    "label press",
    "card sorter",
    "page counter",
    "slide viewer",
)
PARTS = ("tray", "side cover", "knob", "guide", "badge", "base panel")


def _fixtures():
    rng = Random(281404)
    refs = iter(rng.sample(range(10000, 99000), 3600))
    objects, intake, treatment, hold_cases = {}, {}, {}, []
    for _ in range(1200):
        obj, accession, work = (f"MP{next(refs)}" for _ in range(3))
        parts, accession_rows, work_rows, near_only = {}, {}, {}, []
        names = rng.sample(PARTS, 3)
        for name, stem in zip(names, rng.sample(range(10, 100), len(names))):
            digit, other_digit = rng.sample(range(10), 2)
            exact, near = f"C{stem}{digit}", f"C{stem}{other_digit}"
            parts[exact] = name
            if rng.choice((True, False)):
                accession_rows[exact] = "original"
            if rng.choice((True, False)):
                accession_rows[near] = "original"
            recorded = rng.choice(
                (None, None, "original", "replacement", "reproduction")
            )
            if recorded:
                work_rows[exact] = recorded
            if rng.choice((True, False)):
                work_rows[near] = rng.choice(("replacement", "reproduction"))
                if not recorded:
                    near_only.append((exact, near))
        objects[obj] = (rng.choice(OBJECTS), parts, accession, work)
        intake[accession], treatment[work] = accession_rows, work_rows
        hold_cases.extend(
            {"obj": obj, "mark": exact, "near": near, "work": work}
            for exact, near in near_only
        )
    return objects, intake, treatment, hold_cases


INVENTORY, INTAKE, TREATMENT, HOLD_CASES = _fixtures()


def _cases(rng, count):
    for obj in rng.sample(tuple(INVENTORY), count):
        _, parts, accession, work = INVENTORY[obj]
        yield {
            "obj": obj,
            "mark": rng.choice(tuple(parts)),
            "intake": accession,
            "work": work,
        }


def _hold_cases(rng, count):
    yield from rng.sample(HOLD_CASES, count)


def _inventory(obj):
    kind, parts, accession, work = INVENTORY[obj]
    return {
        "kind": kind,
        "components": "; ".join(f"{mark} {name}" for mark, name in parts.items()),
        "intake": accession,
        "treatment": work,
    }


def _entries(rows):
    return (
        "; ".join(f"{mark}: {status}" for mark, status in rows.items())
        or "no provenance entries"
    )


def _intake(intake):
    return {"entries": _entries(INTAKE[intake])}


def _treatment(work):
    return {"entries": _entries(TREATMENT[work])}


def _classify(intake_status, treatment_status):
    if intake_status and treatment_status and intake_status != treatment_status:
        return "unknown (sources conflict)"
    return intake_status or treatment_status or "unknown (no exact entry)"


def _matrix(obj, intake, work):
    _, parts, expected_intake, expected_work = INVENTORY[obj]
    if (intake, work) != (expected_intake, expected_work):
        return {"rows": "Source references do not match the exhibit inventory."}
    rows = []
    for mark, name in parts.items():
        i_status, t_status = INTAKE[intake].get(mark), TREATMENT[work].get(mark)
        status = _classify(i_status, t_status)
        sources = " and ".join(
            source
            for source, value in (("intake", i_status), ("treatment", t_status))
            if value
        )
        rows.append(f"{mark} {name}: {status}" + (f" [{sources}]" if sources else ""))
    return {"rows": "; ".join(rows)}


def _check(mark, intake, work):
    i_status, t_status = INTAKE[intake].get(mark), TREATMENT[work].get(mark)
    return {
        "intake": i_status or "no exact entry",
        "treatment": t_status or "no exact entry",
        "status": _classify(i_status, t_status),
    }


def _task(task_id, prompts, *calls, reply, cases=_cases):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), cases)


SCHEMA = Schema(
    "museum_technology_component_provenance_matrix",
    (
        Tool(
            "inventory",
            ("read_fitted_components", "exhibit_parts_index"),
            (
                "Read fitted component marks and linked source refs.",
                "List installed parts and evidence links.",
            ),
            (Parameter(("obj", "exhibit_ref")),),
        ),
        Tool(
            "intake",
            ("read_component_intake", "accession_fit_evidence"),
            (
                "Read intake evidence of original factory fit by mark.",
                "Get accession ledger entries tied to component marks.",
            ),
            (Parameter(("intake", "accession_ref")),),
        ),
        Tool(
            "treatment",
            ("read_treatment_ledger", "component_work_history"),
            (
                "Read treatment provenance entries by mark.",
                "Get conservation log classifications for individual parts.",
            ),
            (Parameter(("work", "treatment_ref")),),
        ),
        Tool(
            "matrix",
            ("build_provenance_matrix", "classify_fitted_components"),
            (
                "Classify an exhibit's parts from its two exact-mark sources.",
                "Draft a sourced matrix of fitted component origins.",
            ),
            (
                Parameter(("obj", "exhibit_ref")),
                Parameter(("intake", "accession_ref")),
                Parameter(("work", "treatment_ref")),
            ),
        ),
        Tool(
            "check",
            ("compare_component_evidence", "verify_component_origin"),
            (
                "Compare intake and treatment for one exact mark.",
                "Check whether two ledgers support the same origin for a part.",
            ),
            (
                Parameter(("mark", "component_mark")),
                Parameter(("intake", "accession_ref")),
                Parameter(("work", "treatment_ref")),
            ),
        ),
    ),
    (
        _task(
            "installed_parts",
            (
                "Which parts are fitted to exhibit {obj}? I need their marks, not origin classifications.",
                "List the physical component marks recorded on {obj}, without asserting provenance.",
                "Read the parts inventory for {obj} and give me the names and exact marks.",
            ),
            Call("inventory", obj="{obj}"),
            reply="Fitted to the {result.kind}: {result.components}.",
        ),
        _task(
            "read_intake",
            (
                "Read accession ledger {intake} for {obj}. Which marked parts does it record as factory originals?",
                "From intake record {intake}, report the marked entries as filed. Don't map them to fitted parts.",
                "I need only the factory-fit evidence in intake ledger {intake}, with exact marks.",
            ),
            Call("intake", intake="{intake}"),
            reply="Intake ledger: {result.entries}.",
        ),
        _task(
            "read_treatment",
            (
                "Pull the marked origins in treatment ledger {work} for {obj}, not a reconciled matrix.",
                "Read conservation record {work}. Include each component mark beside its recorded status.",
                "What component provenance does the workshop ledger {work} actually record?",
            ),
            Call("treatment", work="{work}"),
            reply="Treatment ledger: {result.entries}.",
        ),
        _task(
            "classify_all",
            (
                "Draft a provenance matrix for the fitted parts of {obj} from its linked intake and treatment ledgers. Exact marks only.",
                "For every installed part of {obj}, distinguish original, replacement, reproduction and unknown using the linked records.",
                "Use {obj}'s inventory and both linked ledgers to classify each part. Leave conflicts unresolved.",
            ),
            Call("inventory", save_as="inventory", obj="{obj}"),
            Call(
                "matrix",
                obj="{obj}",
                intake="{inventory.intake}",
                work="{inventory.treatment}",
            ),
            reply="Draft matrix (exact marks only): {result.rows}.",
        ),
        _task(
            "verify_one",
            (
                "For {obj}, reconcile the linked intake and treatment evidence for exact mark {mark}. No edits.",
                "Do the two linked ledgers agree about component {mark} on {obj}? Ignore entries with similar marks.",
                "Check both sources for the provenance of {obj} component {mark}, and tell me whether the evidence conflicts.",
            ),
            Call("inventory", save_as="inventory", obj="{obj}"),
            Call(
                "check",
                mark="{mark}",
                intake="{inventory.intake}",
                work="{inventory.treatment}",
            ),
            reply="{mark}: intake says {result.intake}; treatment says {result.treatment}. Status: {result.status}.",
        ),
        _task(
            "hold_near_match_edit",
            (
                "An origin edit for {obj} part {mark} cites only mark {near} in {work}. Read the ledger; don't edit.",
                "Read ledger {work} for {obj}. The proposal for {mark} cites {near}, not an exact mark; no edit approved.",
                "Read {work}, but don't transfer the entry for {near} to {obj} component {mark}.",
            ),
            Call("treatment", work="{work}"),
            cases=_hold_cases,
            reply="Treatment ledger: {result.entries}. {near} is not {mark}; no change made.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "inventory": (direct_case, _inventory),
    "intake": (direct_case, _intake),
    "treatment": (direct_case, _treatment),
    "matrix": (direct_case, _matrix),
    "check": (direct_case, _check),
}
