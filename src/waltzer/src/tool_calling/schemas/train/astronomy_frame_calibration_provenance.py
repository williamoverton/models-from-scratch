"""Plan dark calibration without guessing the type of an unlabeled frame."""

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


SETTINGS = (
    ("Mira", "Vela", "Lynx", "Cygnus"),
    (1, 2, 3),
    (30, 45, 60, 90, 120, 180, 240),
    (-20, -15, -10, -5, 0),
    (50, 75, 100, 125, 150, 200),
)


def _different_settings(rng, settings, field):
    alternative = rng.choice(
        tuple(value for value in SETTINGS[field] if value != settings[field])
    )
    return (*settings[:field], alternative, *settings[field + 1 :])


def _build_archive():
    rng = Random(59371)
    statuses = [
        "eligible",
        "no_match",
        "wrong_type",
        "unrecorded",
        "conflict",
        "wrong_frame",
    ] * 200
    rng.shuffle(statuses)
    codes = iter(map(str, rng.sample(range(1000, 10000), len(statuses) * 7)))
    runs, logs, prior_plans = {}, {}, {}
    for status in statuses:
        run, frame, spare, ref, plan, prior, nearby = (next(codes) for _ in range(7))
        science = tuple(rng.choice(values) for values in SETTINGS)
        candidate_field, spare_field = rng.sample(range(len(SETTINGS)), 2)
        candidate = (
            _different_settings(rng, science, candidate_field)
            if status == "no_match"
            else science
        )
        other = _different_settings(rng, science, spare_field)
        logged_kind = {"wrong_type": "light", "unrecorded": "not recorded"}.get(
            status, "dark"
        )
        logged_settings = (
            _different_settings(rng, candidate, candidate_field)
            if status == "conflict"
            else candidate
        )
        logged_frame = nearby if status == "wrong_frame" else frame
        logs[ref] = logged_frame, logged_kind, logged_settings
        runs[run] = science, frame, candidate, spare, other, ref, plan
        if status == "eligible" and rng.choice((True, False)):
            prior_plans[run] = prior, frame, ref
    return runs, logs, prior_plans


RUNS, LOGS, PRIOR_PLANS = _build_archive()


def _settings(values):
    camera, binning, seconds, temp, gain = values
    return f"{camera}, bin {binning}, {seconds}s, {temp}C, gain {gain}"


def _headers(run):
    science, frame, candidate, spare, other, _, _ = RUNS[run]
    headers = "; ".join(
        f"{key}: {_settings(settings)}"
        for key, settings in sorted(((frame, candidate), (spare, other)))
    )
    return {"science": _settings(science), "unlabeled": headers}


def _match(run):
    science, frame, candidate, _, _, ref, _ = RUNS[run]
    if candidate != science:
        return {"needed": _settings(science), "candidate": "none"}
    return {"needed": _settings(science), "candidate": frame, "log": ref}


def _log(ref):
    frame, kind, settings = LOGS[ref]
    result = {"frame": frame, "capture": kind}
    if kind != "not recorded":
        result["logged"] = _settings(settings)
    return result


def _eligible(run):
    science, frame, candidate, _, _, ref, _ = RUNS[run]
    return candidate == science and LOGS[ref] == (frame, "dark", candidate)


def _save(run, frame, ref):
    row = RUNS[run]
    if (frame, ref) != (row[1], row[5]) or not _eligible(run):
        return {"error": "Dark provenance not established"}
    return {"plan": row[6], "images_modified": False}


def _saved(run):
    if run not in PRIOR_PLANS:
        return {"entry": "no saved plan"}
    plan, frame, ref = PRIOR_PLANS[run]
    return {"entry": f"plan {plan} names dark {frame} (log {ref})"}


def _cases(rng, count, outcome=None):
    def classify(run):
        if _match(run)["candidate"] == "none":
            return "no_match"
        if _eligible(run):
            return "eligible"
        frame, kind, _ = LOGS[RUNS[run][5]]
        return "wrong_frame" if frame != RUNS[run][1] else kind

    pool = tuple(run for run in RUNS if outcome is None or classify(run) == outcome)
    for run in rng.sample(pool, count):
        yield {"run": run, "ref": RUNS[run][5]}


RUN = Parameter(("run", "science_run"))
REF = Parameter(("ref", "capture_note"))
MATCH = Call("match", run="{run}", save_as="match")
CONFIRM = (
    User(
        (
            "Save a dark calibration plan for {run} only if an exact metadata match is independently logged as a dark with the same settings. Leave the images alone.",
            "For {run}, check both header compatibility and the capture log. Save the plan only if they support the same dark; don't run calibration.",
            "I'd like a plan, not modified files, for {run}. Use a matching frame only if the capture log confirms both the dark capture and its settings.",
        )
    ),
    MATCH,
)
WITH_LOG = CONFIRM + (Call("log", ref="{match.log}", save_as="note"),)

SCHEMA = Schema(
    "astronomy_frame_calibration_provenance",
    tools=(
        Tool(
            "headers",
            ("read_calibration_headers", "frame_metadata"),
            (
                "Read science and unlabeled calibration headers.",
                "List the recorded camera settings without classifying frames.",
            ),
            (RUN,),
        ),
        Tool(
            "match",
            ("find_dark_setting_matches", "calibration_candidates"),
            (
                "Find exact camera setting matches and their log references; labels are unverified.",
                "Compare science settings to unlabeled frames. Return the candidate's capture note key.",
            ),
            (RUN,),
        ),
        Tool(
            "log",
            ("read_capture_registration", "lookup_camera_log"),
            (
                "Read independently logged frame type and settings by note key.",
                "Look up the operator's capture record.",
            ),
            (REF,),
        ),
        Tool(
            "save",
            ("save_dark_plan", "store_calibration_recipe"),
            (
                "Save a verified dark calibration plan only; never process images.",
                "Record the run's planned dark and its provenance note.",
            ),
            (RUN, Parameter(("frame", "dark_frame")), REF),
        ),
        Tool(
            "saved",
            ("read_saved_dark_plan", "find_calibration_recipe"),
            (
                "Read the run's existing plan index entry.",
                "Look up a previously saved calibration recipe without changing it.",
            ),
            (RUN,),
        ),
    ),
    tasks=(
        Task(
            "raw_metadata",
            (
                (
                    User(
                        (
                            "Which settings do the headers actually show for the science and unlabeled frames in {run}?",
                            "Read the raw calibration metadata for {run}; leave the frame types unlabeled.",
                            "I need the header values for {run}, not a recipe or a guess at the unlabeled frames.",
                        )
                    ),
                    Call("headers", run="{run}"),
                    Assistant(
                        ("Science: {result.science}. Unlabeled: {result.unlabeled}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "candidate_only",
            (
                (
                    User(
                        (
                            "Which unlabeled frame exactly matches the science settings in {run}? Don't classify it or save a plan.",
                            "Screen {run} by header settings only and tell me the candidate, if any.",
                            "For {run}, I just want the metadata match, not an assumption about what kind of exposure it was.",
                        )
                    ),
                    MATCH,
                    Assistant(
                        (
                            "Exact settings match: {match.candidate}. This lookup does not establish capture type.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "operator_log",
            (
                (
                    User(
                        (
                            "For {run}, what capture type did the operator record in note {ref}?",
                            "Check log entry {ref} for {run}; I only need the logged capture type.",
                            "Read the capture classification on {ref} for {run}, not the camera's unlabeled headers.",
                        )
                    ),
                    Call("log", ref="{ref}"),
                    Assistant(
                        (
                            "Capture type in the operator log for frame {result.frame}: {result.capture}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "existing_plan",
            (
                (
                    User(
                        (
                            "Someone mentioned saving a dark plan for {run}. Is there one in the existing index? Don't create one.",
                            "Before deciding on a new plan for {run}, look up what's already saved. No changes.",
                            "Check the saved calibration recipe for {run}, if any. Don't prepare a replacement.",
                        )
                    ),
                    Call("saved", run="{run}"),
                    Assistant(("Plan index: {result.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "save_verified",
            (
                WITH_LOG
                + (
                    Call("save", run="{run}", frame="{note.frame}", ref="{match.log}"),
                    Assistant(
                        (
                            "Saved plan {result.plan} with dark {note.frame}; the headers and operator log agree. No images changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="eligible"),
        ),
        Task(
            "no_compatible_frame",
            (
                CONFIRM
                + (
                    Assistant(
                        (
                            "No unlabeled frame matches {match.needed}. I didn't save a plan or change any images.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="no_match"),
        ),
        Task(
            "logged_light",
            (
                WITH_LOG
                + (
                    Assistant(
                        (
                            "Frame {note.frame} matches the settings, but the log says it was a light. Nothing was saved.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="light"),
        ),
        Task(
            "missing_classification",
            (
                WITH_LOG
                + (
                    Assistant(
                        (
                            "Frame {note.frame} matches the settings, but the log has no capture type for it. Nothing was saved.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="not recorded"),
        ),
        Task(
            "conflicting_settings",
            (
                WITH_LOG
                + (
                    Assistant(
                        (
                            "No plan saved: the log calls {note.frame} a dark but records {note.logged}; the matching headers say {match.needed}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="dark"),
        ),
        Task(
            "capture_note_for_different_frame",
            (
                WITH_LOG
                + (
                    Assistant(
                        (
                            "Frame {match.candidate} matches the headers, but the log names dark {note.frame}. Matching settings don't verify the exposure. No plan saved.",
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
    "headers": (direct_case, _headers),
    "match": (direct_case, _match),
    "log": (direct_case, _log),
    "save": (direct_case, _save),
    "saved": (direct_case, _saved),
}
