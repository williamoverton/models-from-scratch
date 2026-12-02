"""Record attempted non-detections with their conditions, not as missing objects."""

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


def _build_nights():
    rng = Random(20137)
    outcomes = ["not_attempted", "detected", "none", "wrong_frame"] * 200
    rng.shuffle(outcomes)
    codes = iter(map(str, rng.sample(range(1000, 10000), len(outcomes) * 7)))
    visits, reductions, weather, archive = {}, {}, {}, {}
    for outcome in outcomes:
        visit, frame, job, report, nearby, history, target = (
            next(codes) for _ in range(7)
        )
        band = rng.choice(("g", "r", "i", "z"))
        seconds = rng.choice((30, 60, 90, 120, 180, 240, 300))
        reason = None
        if outcome == "not_attempted":
            reason = rng.choice(
                (
                    "dome stayed closed",
                    "target below elevation limit",
                    "tracking fault",
                    "schedule overran",
                )
            )
        else:
            solved_frame = nearby if outcome == "wrong_frame" else frame
            signal = (
                rng.choice(("detected", "none"))
                if outcome == "wrong_frame"
                else outcome
            )
            magnitude = (
                rng.randint(145, 207) if signal == "detected" else rng.randint(170, 225)
            )
            reductions[job] = solved_frame, signal, magnitude / 10
            sky = rng.choice(
                ("clear", "thin haze", "bright moon", "patchy cloud", "twilight")
            )
            weather[frame] = sky, rng.randint(8, 35) / 10
        visits[visit] = (
            target,
            frame if reason is None else None,
            job,
            band,
            seconds,
            report,
            reason,
        )
        archive[visit] = rng.choice(
            (f"previous-visit report {history}", "nothing filed for this target")
        )
    return visits, reductions, weather, archive


VISITS, REDUCTIONS, WEATHER, ARCHIVE = _build_nights()


def _attempt(visit):
    target, frame, job, band, seconds, _, reason = VISITS[visit]
    if frame is None:
        return {
            "target": target,
            "status": "scheduled only; no exposure taken",
            "reason": reason,
        }
    return {
        "target": target,
        "status": "attempted",
        "frame": frame,
        "reduction": job,
        "band": band,
        "seconds": seconds,
    }


def _reduction(job):
    frame, signal, magnitude = REDUCTIONS[job]
    if signal == "detected":
        return {"frame": frame, "signal": signal, "magnitude": magnitude}
    return {"frame": frame, "signal": signal, "limit": magnitude}


def _conditions(frame):
    sky, seeing = WEATHER[frame]
    return {"sky": sky, "seeing_arcsec": seeing}


def _history(visit):
    return {"index": ARCHIVE[visit]}


def _outcome(visit):
    attempt = _attempt(visit)
    if "frame" not in attempt:
        return "not_attempted"
    evidence = _reduction(attempt["reduction"])
    return (
        evidence["signal"] if evidence["frame"] == attempt["frame"] else "wrong_frame"
    )


def _file(visit, frame, job):
    target, expected_frame, expected_job, band, seconds, report, _ = VISITS[visit]
    if (frame, job) != (expected_frame, expected_job) or _outcome(visit) != "none":
        return {"error": "No verified non-detection for this visit"}
    sky, seeing = WEATHER[frame]
    return {
        "report": report,
        "recorded": f"target {target}, {seconds}s {band}, {sky}, {seeing} arcsec seeing, "
        f"limit {REDUCTIONS[job][2]} mag",
    }


def _cases(rng, count, outcome=None, attempted=False):
    pool = tuple(
        visit
        for visit in VISITS
        if (not attempted or VISITS[visit][1] is not None)
        and (outcome is None or _outcome(visit) == outcome)
    )
    for visit in rng.sample(pool, count):
        target, frame, job, *_ = VISITS[visit]
        yield {"visit": visit, "target": target, "frame": frame, "job": job}


VISIT = Parameter(("visit", "visit_key"))
FRAME = Parameter(("frame", "exposure_id"))
JOB = Parameter(("job", "reduction_key"))
ATTEMPT = Call("attempt", visit="{visit}", save_as="log")
VERIFY = (
    User(
        (
            "For visit {visit}, file a non-detection only if the reduction matches the attempted exposure and shows no target signal. Keep the band, exposure time, limit and sky conditions.",
            "Can we log a negative result for {visit}? File it, with conditions and sensitivity, only if an exposure was taken and its own reduction shows no detection.",
            "Record a non-detection for {visit} only with matching exposure evidence. Include how it was observed, the sky and seeing, and the limiting magnitude. Don't file otherwise.",
        )
    ),
    ATTEMPT,
)
WITH_REDUCTION = VERIFY + (Call("reduction", job="{log.reduction}", save_as="scan"),)

SCHEMA = Schema(
    "astronomy_observation_negative_report",
    tools=(
        Tool(
            "attempt",
            ("read_telescope_attempt", "visit_exposure_log"),
            (
                "Read whether a visit took an exposure; find its reduction key.",
                "Read the pointing log for target, exposure settings and reduction reference.",
            ),
            (VISIT,),
        ),
        Tool(
            "reduction",
            ("read_detection_reduction", "exposure_signal_scan"),
            (
                "Read independently processed frame ID, signal and limiting magnitude if undetected.",
                "Look up the reduction's actual exposure and target signal result.",
            ),
            (JOB,),
        ),
        Tool(
            "conditions",
            ("read_exposure_conditions", "observer_sky_note"),
            (
                "Look up actual sky and seeing conditions by exposure.",
                "Read the observer's conditions at capture.",
            ),
            (FRAME,),
        ),
        Tool(
            "history",
            ("read_observation_report_index", "target_reporting_history"),
            (
                "Find earlier reports on the visit's target without filing one.",
                "Read the target's existing report index.",
            ),
            (VISIT,),
        ),
        Tool(
            "file",
            ("file_attempted_non_detection", "save_negative_observation"),
            (
                "File a verified attempted non-detection with its exposure conditions.",
                "Record a negative observation only from matching no-signal evidence.",
            ),
            (VISIT, FRAME, JOB),
        ),
    ),
    tasks=(
        Task(
            "attempt_only",
            (
                (
                    User(
                        (
                            "Did the telescope actually take an exposure for visit {visit}? Just check the attempt log.",
                            "Read the pointing log for {visit}. Was this target attempted or only on the schedule? Don't file anything.",
                            "Was {visit} carried out? I don't need a detection result or a new report.",
                        )
                    ),
                    ATTEMPT,
                    Assistant(("Pointing log for {visit}: {log.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "signal_only",
            (
                (
                    User(
                        (
                            "What target signal does reduction {job} report? Don't infer it from the schedule or file anything.",
                            "Read the detection result in reduction {job}, including the exposure it processed.",
                            "Check {job} for a target signal. I need the reduction's own result, not a new observation report.",
                        )
                    ),
                    Call("reduction", job="{job}"),
                    Assistant(
                        (
                            "Reduction {job} processed exposure {result.frame}; target signal: {result.signal}.",
                        )
                    ),
                ),
            ),
            partial(_cases, attempted=True),
        ),
        Task(
            "conditions_only",
            (
                (
                    User(
                        (
                            "What were the sky and seeing conditions when exposure {frame} was taken?",
                            "Read the observer's conditions for {frame}, not whether the target was detected.",
                            "Look up the actual sky note for {frame}. No report or signal assessment, please.",
                        )
                    ),
                    Call("conditions", frame="{frame}"),
                    Assistant(
                        (
                            "Conditions for {frame}: {result.sky}, seeing {result.seeing_arcsec} arcsec.",
                        )
                    ),
                ),
            ),
            partial(_cases, attempted=True),
        ),
        Task(
            "history_only",
            (
                (
                    User(
                        (
                            "Before deciding whether to file anything for visit {visit}, check whether its target has an earlier report. No changes.",
                            "Look up earlier reports on the target of {visit}. Don't treat that as a report for this visit.",
                            "Can you check the report index for {visit}'s target? Don't create a record.",
                        )
                    ),
                    Call("history", visit="{visit}"),
                    Assistant(("Earlier report index: {result.index}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_verified_negative",
            (
                WITH_REDUCTION
                + (
                    Call("conditions", frame="{log.frame}", save_as="sky"),
                    Call(
                        "file",
                        visit="{visit}",
                        frame="{log.frame}",
                        job="{log.reduction}",
                    ),
                    Assistant(
                        (
                            "Filed {result.report} as attempted but not detected, with the band, exposure time, sky, seeing, and {scan.limit} mag limit. The result doesn't establish that the target was absent.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="none"),
        ),
        Task(
            "target_detected",
            (
                WITH_REDUCTION
                + (
                    Assistant(
                        (
                            "The target was detected in the logged exposure {log.frame}. I didn't file a non-detection.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="detected"),
        ),
        Task(
            "target_not_attempted",
            (
                VERIFY
                + (
                    Assistant(
                        (
                            "{visit} was scheduled only ({log.reason}); no exposure was taken. That's not a non-detection, so I didn't file one.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="not_attempted"),
        ),
        Task(
            "reduction_mismatch",
            (
                WITH_REDUCTION
                + (
                    Assistant(
                        (
                            "The log cites exposure {log.frame}, but the reduction processed {scan.frame}. Detection status for the attempted exposure is unverified. I didn't file a report.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="wrong_frame"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "attempt": (direct_case, _attempt),
    "reduction": (direct_case, _reduction),
    "conditions": (direct_case, _conditions),
    "history": (direct_case, _history),
    "file": (direct_case, _file),
}
