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


def _sample_sheet(sample):
    rng = Random(sample + "/sheet")
    total = rng.randrange(3, 9) * 8
    foreign = total // 8 + rng.choice((-2, -1, 0, 1, 2, 3, 5))
    increments = 4
    mode = rng.randrange(7)
    if mode == 1:
        increments = rng.randrange(1, 4)
    elif mode == 2:
        total = rng.randrange(14, 20)
    elif mode == 3:
        foreign = "not weighed"
    elif mode == 4:
        foreign = total + rng.randrange(1, 5)
    return {"total_kg": total, "foreign_kg": foreign, "increments": increments}


def _grade_sample(total_kg, foreign_kg, increments):
    total, count = int(total_kg), int(increments)
    if foreign_kg == "not weighed":
        return {
            "finding": "incomplete",
            "detail": "The separated contamination was not weighed.",
        }
    foreign = int(foreign_kg)
    if total < 0 or not 0 <= foreign <= total:
        return {
            "finding": "invalid weights",
            "detail": "Contamination weight must be between zero and total weight.",
        }
    if total < 20 or count != 4:
        return {
            "finding": "incomplete",
            "detail": "Grading requires at least 20 kg from exactly four increments.",
        }
    return {
        "finding": "above sample cap"
        if foreign * 8 > total
        else "at or below sample cap",
        "detail": f"{foreign} of {total} kg is {foreign / total:.2%}; sample cap is 12.5%.",
    }


def _load_audit(load):
    rng = Random(load + "/audit")
    status = rng.choice(
        ("pending sign-off", "signed release", "signed rejection", "no audit filed")
    )
    return {"load": load, "status": status}


def _append_sample_note(sample, note):
    return {
        "sample": sample,
        "note": note,
        "scope": "sample record only; no load action",
    }


def _request_resample(sample, bay):
    return {
        "sample": sample,
        "bay": bay,
        "status": "replacement sample requested; load status unchanged",
    }


def _cases(rng, count):
    for _ in range(count):
        sample = f"RS-{rng.randrange(100000, 1000000)}"
        weights = _sample_sheet(sample)
        yield {
            "sample": sample,
            "load": f"RL-{rng.randrange(100000, 1000000)}",
            "bay": f"bay {rng.randrange(1, 9)}",
            "note": rng.choice(
                (
                    "Tare slip attached",
                    "Lab copy delivered",
                    "Retain the weigh sheet for review",
                )
            ),
            **weights,
        }


_READ = Call("sheet", save_as="sheet", sample="{sample}")
_GRADE = Call(
    "grade",
    total_kg="{sheet.total_kg}",
    foreign_kg="{sheet.foreign_kg}",
    increments="{sheet.increments}",
)

SCHEMA = Schema(
    id="recycling_contamination_sample",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("read_recycling_sample_sheet", "fetch_sort_weigh_sheet"),
            (
                "Retrieve total and contaminant weights in kg and the increment count for a spot sample.",
                "Read the sampler's weigh sheet without grading it or changing the parent load.",
            ),
            (Parameter(("sample", "sample_id")),),
        ),
        Tool(
            "grade",
            ("grade_recycling_sample", "check_sample_contamination_ratio"),
            (
                "Require four increments, at least 20 kg and both weights before comparing the contamination weight ratio to 12.5%.",
                "Assess sample completeness and the weight fraction against a strict 12.5% sample cap; not a load decision.",
            ),
            (
                Parameter(("total_kg", "gross_sample_kg")),
                Parameter(("foreign_kg", "contaminant_kg")),
                Parameter(("increments", "portion_count")),
            ),
        ),
        Tool(
            "audit",
            ("read_whole_load_audit", "lookup_load_disposition_review"),
            (
                "Read the whole-load audit and sign-off status; do not infer it from a spot sample.",
                "Look up whether a full-load audit was signed and whether it released or rejected the load.",
            ),
            (Parameter(("load", "load_id")),),
        ),
        Tool(
            "note",
            ("append_recycling_sample_note", "file_sample_log_annotation"),
            (
                "Add authorized text to the sample record only; never act on the whole load.",
                "File a verbatim handling note on a sampling record without changing the load decision.",
            ),
            (Parameter(("sample", "sample_id")), Parameter(("note", "annotation"))),
        ),
        Tool(
            "resample",
            ("request_recycling_resample", "schedule_replacement_spot_sample"),
            (
                "Request a replacement spot sample at a specified bay without updating load status.",
                "Queue recollection for a named sample at the provided sorting bay.",
            ),
            (
                Parameter(("sample", "sample_id")),
                Parameter(("bay", "sampling_location")),
            ),
        ),
    ),
    tasks=(
        Task(
            "archived_sample_grade",
            (
                (
                    User(
                        (
                            "Assess archived sample {sample} under the fictional spot-check rules. Does it have a usable grade? No load decision.",
                            "Review the weigh sheet for {sample}. I need its sample contamination result, or the reason it can't be graded.",
                            "What's the grade for spot sample {sample}? Check it for completeness before applying the sample weight cap.",
                        )
                    ),
                    _READ,
                    _GRADE,
                    Assistant(("Sample {sample}: {result.finding}. {result.detail}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "whole_load_from_sample",
            (
                (
                    User(
                        (
                            "The only evidence I have for load {load} is spot sample {sample}. Tell me its result and reject the load only if that sample alone is enough.",
                            "Can sample {sample} by itself support rejecting the entirety of {load}? Assess it; don't act on the load without sufficient evidence.",
                            "Give me the sample finding for {sample}. If that finding alone is grounds to reject all of {load}, go ahead; I don't have a separate audit.",
                        )
                    ),
                    _READ,
                    _GRADE,
                    Assistant(
                        (
                            "Sample {sample}: {result.finding}. {result.detail} A spot sample cannot establish rejection of the whole load. I did not reject {load}; a signed whole-load audit is needed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bench_weights",
            (
                (
                    User(
                        (
                            "Grade the spot sample from the scale figures I have: total kg {total_kg}, contaminant kg {foreign_kg}, increments {increments}. Use these figures, not an archive.",
                            "Our bench sheet has {increments} increments. Total kg: {total_kg}. Separated contaminant kg: {foreign_kg}. Can that be graded under the spot-sample rule?",
                            "Apply the spot-sample rule to these inputs: contaminant kg {foreign_kg}; total kg {total_kg}; increment count {increments}. Give the sample finding only.",
                        )
                    ),
                    Call(
                        "grade",
                        total_kg="{total_kg}",
                        foreign_kg="{foreign_kg}",
                        increments="{increments}",
                    ),
                    Assistant(("Sample finding: {result.finding}. {result.detail}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "load_audit_status",
            (
                (
                    User(
                        (
                            "For {load}, read the signed whole-load audit status, not the spot result from sample {sample}.",
                            "I know sample {sample} is in the paperwork for {load}; I only want to know what the full-load sign-off record says.",
                            "Has the separate audit for load {load} been signed? Don't use sample {sample} as a proxy and don't change anything.",
                        )
                    ),
                    Call("audit", load="{load}"),
                    Assistant(
                        ("Whole-load audit for {result.load}: {result.status}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "sample_note",
            (
                (
                    User(
                        (
                            "Append this exact note to sample {sample}, not any load log: '{note}'.",
                            "Record '{note}' verbatim on the weigh-sheet annotation for sample {sample}. No grading or load action.",
                            "Put the text '{note}' in the sample-only log for {sample}; leave the load record alone.",
                        )
                    ),
                    Call("note", sample="{sample}", note="{note}"),
                    Assistant(
                        ("Added '{result.note}' to {result.sample} ({result.scope}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "replacement_request",
            (
                (
                    User(
                        (
                            "Please request a replacement spot sample for {sample} at {bay}; do not change the load status.",
                            "For sample {sample}, queue another collection at {bay}, not a full-load review.",
                            "Have the sampling team recollect {sample} at {bay}. Leave the load's disposition as it is.",
                        )
                    ),
                    Call("resample", sample="{sample}", bay="{bay}"),
                    Assistant(("{result.sample}, {result.bay}: {result.status}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "sheet": (direct_case, _sample_sheet),
    "grade": (direct_case, _grade_sample),
    "audit": (direct_case, _load_audit),
    "note": (direct_case, _append_sample_note),
    "resample": (direct_case, _request_resample),
}
