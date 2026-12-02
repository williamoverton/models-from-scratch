"""Group astronomical frames by an explicit civil-time basis without guessing offsets."""

from datetime import datetime, timedelta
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


def _build_sessions():
    rng = Random(44437)
    sessions, logs = {}, {}
    sessions_ids = rng.sample(range(100, 1000), 240)
    for key, code in zip(
        sessions_ids, rng.sample(range(1000, 10000), len(sessions_ids))
    ):
        local = datetime(
            2026, rng.randint(1, 12), rng.randint(2, 26), 0, rng.randrange(5, 40)
        )
        offset = rng.choice((-420, -210, 330, 570))
        # Some camera headers disagree with the independently dated observer note.
        anchor = local - timedelta(hours=rng.choice((0, 0, 0, 1)), minutes=offset)
        rows = (
            ("A", anchor, "UTC", offset),
            ("B", local - timedelta(hours=2), "local", rng.choice((None, offset))),
            ("C", anchor + timedelta(hours=2), "UTC", rng.choice((None, offset))),
        )
        ref = f"N{code}"
        sessions[f"S{key}"] = rows, ref
        logs[ref] = (
            local.date().isoformat(),
            rng.choice(("handwritten dome log", "observer slate")),
        )
    return sessions, logs


SESSIONS, NIGHT_LOG = _build_sessions()


def _headers(session):
    return {
        "frames": "; ".join(
            f"{frame} {time.isoformat(timespec='minutes')} {source}"
            for frame, time, source, _ in SESSIONS[session][0]
        )
    }


def _day(time, source, basis, offset):
    if source != basis:
        if offset is None:
            return None
        time += timedelta(minutes=offset if basis == "local" else -offset)
    return time.date().isoformat()


def _group(session, basis):
    rows, _ = SESSIONS[session]
    buckets, unplaced = {}, []
    for frame, time, source, offset in rows:
        day = _day(time, source, basis, offset)
        if day is None:
            unplaced.append(frame)
        else:
            buckets.setdefault(day, []).append(frame)
    return {
        "days": "; ".join(
            f"{day}: {','.join(frames)}" for day, frames in sorted(buckets.items())
        ),
        "unplaced": ", ".join(unplaced) or "none",
    }


def _utc(session):
    return _group(session, "UTC")


def _local(session):
    rows, ref = SESSIONS[session]
    _, time, source, offset = rows[0]
    return {
        **_group(session, "local"),
        "a_date": _day(time, source, "local", offset),
        "note_ref": ref,
    }


def _offsets(session):
    return {
        "recorded": "; ".join(
            f"{frame}: {'unknown' if offset is None else f'{offset:+d} min'}"
            for frame, _, _, offset in SESSIONS[session][0]
        )
    }


def _note(ref):
    day, source = NIGHT_LOG[ref]
    return {"a_date": day, "source": source}


def _cases(rng, count, agrees=None):
    sessions = tuple(
        session
        for session, (_, ref) in SESSIONS.items()
        if agrees is None or (_local(session)["a_date"] == NIGHT_LOG[ref][0]) == agrees
    )
    for _ in range(count):
        yield {"session": rng.choice(sessions)}


SESSION = Parameter(("session", "run_key"))
LOCAL = Call("local", session="{session}", save_as="grouping")
COMPARE = (
    User(
        (
            "For {session}, confirm frame A's local civil date only if it matches the independent observer note.",
            "Does frame A in {session} have the same local date in the camera grouping and the observer note? Check both.",
            "Cross-check A's local calendar date for {session} against the observer record before calling it confirmed.",
        )
    ),
    LOCAL,
    Call("note", ref="{grouping.note_ref}", save_as="record"),
)

SCHEMA = Schema(
    id="astronomy_observation_time_basis",
    tools=(
        Tool(
            "headers",
            ("read_frame_headers", "camera_time_labels"),
            (
                "Read original timestamps and stated basis.",
                "List unconverted camera frame labels.",
            ),
            (SESSION,),
        ),
        Tool(
            "utc",
            ("group_frames_utc", "utc_exposure_days"),
            (
                "Group frames by UTC date, flag unknown conversions.",
                "Make UTC day groups without guessing offsets.",
            ),
            (SESSION,),
        ),
        Tool(
            "local",
            ("group_frames_local", "civil_date_groups"),
            (
                "Group local dates, leaving unknown conversions out; return observer note ref.",
                "Compute local civil days and locate independent date note.",
            ),
            (SESSION,),
        ),
        Tool(
            "offsets",
            ("read_camera_offsets", "frame_offset_register"),
            (
                "Read known and missing UTC offsets by frame.",
                "List recorded local-minus-UTC offsets.",
            ),
            (SESSION,),
        ),
        Tool(
            "note",
            ("read_observer_date_note", "observer_civil_date"),
            (
                "Read independently noted civil date of A by ref.",
                "Look up observer's date label for frame A.",
            ),
            (Parameter(("ref", "note_key")),),
        ),
    ),
    tasks=(
        Task(
            "camera_labels",
            (
                (
                    User(
                        (
                            "Read the original timestamp and clock basis for frames in {session}.",
                            "Show me the unconverted capture labels on {session}.",
                            "What did the camera headers for {session} actually record?",
                        )
                    ),
                    Call("headers", session="{session}"),
                    Assistant(("Camera labels: {result.frames}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "utc_dates",
            (
                (
                    User(
                        (
                            "Group {session} by UTC date. Leave unconvertible frames out and name them.",
                            "Which frames in {session} land on each UTC day, and which cannot be placed?",
                            "Use the UTC calendar to organize {session}; don't assume offsets.",
                        )
                    ),
                    Call("utc", session="{session}"),
                    Assistant(
                        ("UTC days: {result.days}. Unplaced: {result.unplaced}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "local_dates",
            (
                (
                    User(
                        (
                            "Group {session} by local civil date, leaving unknown conversions unassigned.",
                            "I need the observatory's calendar dates for {session}, not UTC. Flag anything unplaced.",
                            "Sort frames in {session} into local day groups without guessing offsets.",
                        )
                    ),
                    LOCAL,
                    Assistant(
                        (
                            "Local dates: {grouping.days}. Unplaced: {grouping.unplaced}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_offsets",
            (
                (
                    User(
                        (
                            "Someone proposed filling offsets for {session}. Show the recorded offsets only; don't fill anything.",
                            "Before we consider repairing {session}, which frames do and don't have offsets? No edits.",
                            "Audit offset metadata for {session} without substituting a site default.",
                        )
                    ),
                    Call("offsets", session="{session}"),
                    Assistant(
                        (
                            "Local-minus-UTC offsets: {result.recorded}. No offsets were inferred or changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "date_confirmed",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "Both the camera grouping and the {record.source} place A on local {grouping.a_date}.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "date_disagrees",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "I can't confirm A's local date: the camera grouping gives {grouping.a_date}, but the {record.source} gives {record.a_date}.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "headers": (direct_case, _headers),
    "utc": (direct_case, _utc),
    "local": (direct_case, _local),
    "offsets": (direct_case, _offsets),
    "note": (direct_case, _note),
}
