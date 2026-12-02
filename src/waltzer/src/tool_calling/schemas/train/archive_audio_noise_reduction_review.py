from functools import partial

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


ARTIFACTS = ("metallic warble", "speech tails chopped", "pumping between words")


def _assess(noise_dbfs, ceiling_dbfs, listening):
    above = int(noise_dbfs) - int(ceiling_dbfs)
    if listening == "not assessed":
        return {"finding": "listening evidence is missing"}
    if listening != "none heard":
        return {"finding": f"audible artifact: {listening}"}
    if above <= 0:
        return {
            "finding": "sampled noise meets the ceiling and no artifacts were heard"
        }
    return {
        "finding": f"noise exceeds the ceiling by {above} dB; no artifacts were heard",
        "trial_db": max(2, min(4, above)),
    }


def _lineage(derivative):
    return {
        "reference_master": f"{derivative.removeprefix('AD-')}-PCM",
        "master_status": "protected",
    }


def _trial(derivative, additional_db):
    return {
        "trial_copy": f"{derivative}-trial",
        "additional_db": int(additional_db),
        "master_changed": False,
    }


def _listening_plan(derivative, reference_master, listening):
    focus = {
        "metallic warble": "sustained vowels",
        "speech tails chopped": "word endings",
        "pumping between words": "speech and pause transitions",
    }[listening]
    return {
        "comparison": f"{derivative} vs {reference_master}, level matched",
        "focus": focus,
    }


def _delivery(integrated_lufs, target_lufs, tolerance_lu):
    error = int(integrated_lufs) - int(target_lufs)
    return {
        "difference_lu": error,
        "within_spec": "yes" if abs(error) <= int(tolerance_lu) else "no",
    }


def _cases(rng, count, mode):
    for _ in range(count):
        ceiling = rng.randrange(-58, -41)
        excess = rng.randrange(1, 9) if mode == "trial" else rng.randrange(-7, 1)
        listening = "none heard"
        if mode == "artifact":
            excess = rng.randrange(-7, 9)
            listening = rng.choice(ARTIFACTS)
        elif mode == "unassessed":
            excess = rng.randrange(-7, 9)
            listening = "not assessed"
        target = rng.choice((-23, -18, -16))
        yield {
            "derivative": f"AD-{rng.randrange(10000, 99999)}",
            "noise_dbfs": str(ceiling + excess),
            "ceiling_dbfs": str(ceiling),
            "listening": listening,
            "integrated_lufs": str(target + rng.randrange(-4, 5)),
            "target_lufs": str(target),
            "tolerance_lu": str(rng.choice((1, 2))),
        }


REVIEW = User(
    (
        "Assess archive derivative {derivative}. Pause RMS {noise_dbfs} dBFS; ceiling {ceiling_dbfs} dBFS. Artifacts: {listening}. Stage a test copy only if noise exceeds the ceiling and listening is clean. If artifacts are heard, plan a comparison to the master. Otherwise report what the evidence supports. Never change the master.",
        "For {derivative}, noise in pauses is {noise_dbfs} dBFS RMS (limit {ceiling_dbfs} dBFS); listening note: {listening}. A derivative-only denoise trial is authorized for excessive noise with no audible artifacts. For artifacts, plan a master comparison instead. If neither applies, report status. Preserve the master.",
        "Triage {derivative} for noise reduction, not delivery mastering. Measured pause floor {noise_dbfs} dBFS RMS, maximum {ceiling_dbfs} dBFS; artifacts: {listening}. Make a separate trial only for an over-limit, artifact-free sample. Plan an A/B with the protected master if there are artifacts; otherwise just report.",
    )
)
DERIVATIVE = Parameter(("derivative", "listening_copy"))
LISTENING = Parameter(("listening", "artifact_note"))
ASSESS_ARGS = {
    "noise_dbfs": "{noise_dbfs}",
    "ceiling_dbfs": "{ceiling_dbfs}",
    "listening": "{listening}",
}

SCHEMA = Schema(
    id="archive_audio_noise_reduction_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "assess",
            ("assess_archival_noise", "review_denoise_evidence"),
            (
                "Read pause RMS and ceiling in dBFS and a listening note; for over-limit clean audio, recommend extra trial attenuation in dB.",
                "Assess measured noise and listening evidence before trialing restoration; does not change audio or judge delivery loudness.",
            ),
            (
                Parameter(("noise_dbfs", "pause_rms_dbfs")),
                Parameter(("ceiling_dbfs", "noise_limit_dbfs")),
                LISTENING,
            ),
        ),
        Tool(
            "lineage",
            ("read_audio_lineage", "lookup_preservation_master"),
            (
                "Find the protected PCM reference for an archive derivative; read only.",
                "Look up which immutable preservation master a listening copy came from.",
            ),
            (DERIVATIVE,),
        ),
        Tool(
            "trial",
            ("stage_denoise_trial", "render_noise_test_copy"),
            (
                "Stage a separate derivative trial with the recommended additional attenuation in dB; preserve original and master.",
                "Create a denoise preview from the derivative using a positive additional reduction in dB. Does not master or promote it.",
            ),
            (DERIVATIVE, Parameter(("additional_db", "extra_reduction_db"))),
        ),
        Tool(
            "listen",
            ("plan_reference_listen", "scope_artifact_comparison"),
            (
                "Plan a level-matched comparison between a derivative and its protected master focused on the reported artifact.",
                "Suggest where to listen for the named artifact in a derivative-versus-reference A/B. Does not render audio.",
            ),
            (
                DERIVATIVE,
                Parameter(("reference_master", "preservation_ref")),
                LISTENING,
            ),
        ),
        Tool(
            "delivery",
            ("check_delivery_loudness", "compare_integrated_lufs"),
            (
                "Compare integrated programme LUFS with a specified LUFS target and inclusive tolerance in LU; report only.",
                "Check delivery loudness from measured integrated LUFS, target and allowed LU deviation, not noise or artifacts.",
            ),
            (
                Parameter(("integrated_lufs", "measured_lufs")),
                Parameter(("target_lufs", "delivery_target_lufs")),
                Parameter(("tolerance_lu", "allowed_delta_lu")),
            ),
        ),
    ),
    tasks=(
        Task(
            "noise_review_a",
            (
                (
                    REVIEW,
                    Call("assess", save_as="assessment", **ASSESS_ARGS),
                    Call(
                        "trial",
                        derivative="{derivative}",
                        additional_db="{assessment.trial_db}",
                    ),
                    Assistant(
                        (
                            "{assessment.finding}. Staged {result.trial_copy} with {result.additional_db} dB additional reduction. Check noise and artifacts before adopting it. Master untouched.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="trial"),
        ),
        Task(
            "noise_review_b",
            (
                (
                    REVIEW,
                    Call("assess", save_as="assessment", **ASSESS_ARGS),
                    Call(
                        "lineage", save_as="lineage_record", derivative="{derivative}"
                    ),
                    Call(
                        "listen",
                        derivative="{derivative}",
                        reference_master="{lineage_record.reference_master}",
                        listening="{listening}",
                    ),
                    Assistant(
                        (
                            "{assessment.finding}. Compare {result.comparison}; focus on {result.focus}. No trial or master change.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="artifact"),
        ),
        Task(
            "noise_review_c",
            (
                (
                    REVIEW,
                    Call("assess", **ASSESS_ARGS),
                    Assistant(
                        (
                            "The {result.finding}. Keep the derivative and master as they are.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="within"),
        ),
        Task(
            "noise_review_d",
            (
                (
                    REVIEW,
                    Call("assess", **ASSESS_ARGS),
                    Assistant(
                        (
                            "The {result.finding}. Listen to speech and pauses for processing artifacts before authorizing a trial. No files changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="unassessed"),
        ),
        Task(
            "read_record",
            (
                (
                    User(
                        (
                            "Which preservation master is the parent of {derivative}? I only need the reference for my notes.",
                            "For {derivative}, look up the protected PCM source without running another audio process.",
                            "Read {derivative}'s archive lineage and tell me which master should stay immutable.",
                        )
                    ),
                    Call("lineage", derivative="{derivative}"),
                    Assistant(
                        (
                            "Reference master: {result.reference_master} ({result.master_status}). Nothing changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="within"),
        ),
        Task(
            "delivery_review",
            (
                (
                    User(
                        (
                            "Check delivery loudness for {derivative}: integrated {integrated_lufs} LUFS, target {target_lufs} LUFS, tolerance ±{tolerance_lu} LU. No audio changes.",
                            "For the delivery copy of {derivative}, does {integrated_lufs} LUFS integrated meet {target_lufs} LUFS within {tolerance_lu} LU? This isn't a noise review.",
                            "Compare {derivative}'s integrated measurement of {integrated_lufs} LUFS against {target_lufs} LUFS with a {tolerance_lu} LU tolerance. Report only.",
                        )
                    ),
                    Call(
                        "delivery",
                        integrated_lufs="{integrated_lufs}",
                        target_lufs="{target_lufs}",
                        tolerance_lu="{tolerance_lu}",
                    ),
                    Assistant(
                        (
                            "Measured minus target: {result.difference_lu} LU. Within delivery spec: {result.within_spec}. No audio changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="within"),
        ),
    ),
)

SIMULATIONS = {
    "assess": (direct_case, _assess),
    "lineage": (direct_case, _lineage),
    "trial": (direct_case, _trial),
    "listen": (direct_case, _listening_plan),
    "delivery": (direct_case, _delivery),
}
