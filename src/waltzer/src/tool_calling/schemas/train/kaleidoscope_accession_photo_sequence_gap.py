"""Separate camera captures, later retakes, and undocumented accession intervals."""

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


def _records():
    rng = Random(70841)
    records = {}
    for number in rng.sample(range(1000, 9900), 144):
        slot = rng.choice(("before mount", "after cleaning", "at intake"))
        start = rng.randrange(8 * 60, 15 * 60)
        width = rng.choice((9, 14, 21))
        end = start + width
        first, middle, last, retake = (f"P{n}" for n in rng.sample(range(100, 990), 4))
        log = rng.choice(("no exposure", "exposed"))
        has_frame = rng.choice((True, False))
        # (frame, capture minute, file-update minute, original frame)
        frames = [
            (first, start, end + 62, ""),
            (last, end, end + 9, ""),
            (retake, end + 17, end + 18, first),
        ]
        if has_frame:
            minute = rng.randrange(start + 1, end)
            frames.append((middle, minute, end + 3, ""))
        rng.shuffle(frames)
        records[f"AC{number}"] = (slot, start, end, log, tuple(frames), retake)
    return records


RECORDS = _records()


def _time(minute):
    return f"{minute // 60:02}:{minute % 60:02}"


def _timeline(accession):
    frames = sorted(RECORDS[accession][4], key=lambda row: row[1])
    return {
        "captures": ", ".join(
            f"{frame} {_time(capture)}" for frame, capture, _, _ in frames
        )
    }


def _file(accession, frame):
    for name, capture, updated, original in RECORDS[accession][4]:
        if name == frame:
            return {
                "capture": _time(capture),
                "file_update": _time(updated),
                "retake_of": original or "none",
            }
    return {"record": "not found"}


def _register(accession):
    slot, start, end, log, _, _ = RECORDS[accession]
    return {
        "slot": slot,
        "open_interval": f"{_time(start)}–{_time(end)}",
        "camera_log": log,
    }


def _roll(accession, slot):
    actual, start, end, _, frames, _ = RECORDS[accession]
    if slot != actual:
        return {"status": "no matching slot"}
    interior = sorted(
        (capture, frame) for frame, capture, _, _ in frames if start < capture < end
    )
    return {
        "interior": ", ".join(f"{frame} {_time(t)}" for t, frame in interior) or "none"
    }


def _flag(accession, slot):
    register = _register(accession)
    if (
        register["camera_log"] != "no exposure"
        or _roll(accession, slot).get("interior") != "none"
    ):
        return {"flag": "refused"}
    return {"flag": "photo gap only", "interval": register["open_interval"]}


def _outcome(accession):
    register = _register(accession)
    empty = _roll(accession, register["slot"])["interior"] == "none"
    no_exposure = register["camera_log"] == "no exposure"
    return (
        "gap"
        if empty and no_exposure
        else "covered"
        if not empty and not no_exposure
        else "conflict"
    )


def _cases(rng, count, *, outcome=None):
    pool = [key for key in RECORDS if outcome is None or _outcome(key) == outcome]
    for accession in rng.choices(pool, k=count):
        slot, _, _, _, frames, retake = RECORDS[accession]
        yield {
            "accession": accession,
            "slot": slot,
            "frame": rng.choice((retake, rng.choice(frames)[0])),
        }


FLAG = User(
    (
        "For {accession}, flag the logged interval as a photo gap only if the camera log and accession roll agree there was no exposure. Leave condition alone.",
        "Check {accession}'s camera register and roll. Mark a missing photo interval only on agreement; don't infer condition.",
        "Add a photo-gap flag for {accession} if both the log and the roll support it. No condition changes.",
    )
)


def _review(outcome, answer):
    steps = (
        FLAG,
        Call("register", accession="{accession}", save_as="log"),
        Call("roll", accession="{accession}", slot="{log.slot}", save_as="evidence"),
    )
    if outcome == "gap":
        steps += (Call("flag", accession="{accession}", slot="{log.slot}"),)
    return Task(
        outcome, ((*steps, Assistant((answer,))),), partial(_cases, outcome=outcome)
    )


def _read(name, prompts, call, answer):
    return Task(name, ((User(prompts), call, Assistant((answer,))),), _cases)


ACCESSION = Parameter(("accession", "record"))
SLOT = Parameter(("slot", "shoot_slot"))

SCHEMA = Schema(
    id="kaleidoscope_accession_photo_sequence_gap",
    tools=(
        Tool(
            "timeline",
            ("capture_order", "accession_timeline"),
            (
                "List accession images in capture order.",
                "Sort exposures by camera time.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "file",
            ("inspect_frame_times", "photo_metadata"),
            (
                "Read capture, file update, and retake parent.",
                "Find original frame and timestamps for a photo.",
            ),
            (ACCESSION, Parameter(("frame", "image"))),
        ),
        Tool(
            "register",
            ("camera_register", "logged_photo_slot"),
            (
                "Read the logged slot, interval, and exposure claim.",
                "Show the scheduled interval and camera log.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "roll",
            ("scan_accession_roll", "slot_exposures"),
            (
                "Independently list photos strictly inside a slot.",
                "Find roll exposures between the slot boundaries.",
            ),
            (ACCESSION, SLOT),
        ),
        Tool(
            "flag",
            ("flag_photo_gap", "note_missing_interval"),
            (
                "Record an agreed photo coverage gap, not condition.",
                "Flag a verified unphotographed slot.",
            ),
            (ACCESSION, SLOT),
        ),
    ),
    tasks=(
        _read(
            "capture_order",
            (
                "Put {accession}'s photos in camera capture order, not file order.",
                "Give the actual exposure chronology for {accession}.",
                "Sequence the accession photos for {accession} by when they were shot.",
            ),
            Call("timeline", accession="{accession}"),
            "Capture order: {result.captures}.",
        ),
        _read(
            "retake_metadata",
            (
                "Is {frame} a retake in {accession}? Separate shooting and file-update times.",
                "Read the retake parent and both timestamps for {accession} frame {frame}.",
                "For {frame} on {accession}, show the camera time, file time, and any original frame.",
            ),
            Call("file", accession="{accession}", frame="{frame}"),
            "Capture {result.capture}; file update {result.file_update}; retake of: {result.retake_of}.",
        ),
        _read(
            "roll_only",
            (
                "On {accession}'s roll, what frames fall strictly inside the {slot} slot?",
                "Look between the boundaries of {accession}'s {slot} slot for accession photos.",
                "List interior exposures for {accession}, slot {slot}, excluding the endpoints.",
            ),
            Call("roll", accession="{accession}", slot="{slot}"),
            "Interior photos: {result.interior}.",
        ),
        _read(
            "missing_authority",
            (
                "For {accession}, pull the scheduled interval and log entry. Don't flag anything yet.",
                "I haven't approved a gap flag for {accession}; just read the log and slot.",
                "Show the camera register for {accession} before we decide on a gap flag.",
            ),
            Call("register", accession="{accession}"),
            "{result.slot}, {result.open_interval}: log says {result.camera_log}. Nothing changed.",
        ),
        _review(
            "gap",
            "Flagged {result.interval} as a photo gap only. No condition finding.",
        ),
        _review(
            "covered",
            "No flag: the log and roll show an exposure inside the interval ({evidence.interior}).",
        ),
        _review(
            "conflict",
            "No flag: the log says {log.camera_log}, but interior roll photos are {evidence.interior}. No condition inference.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("timeline", _timeline),
        ("file", _file),
        ("register", _register),
        ("roll", _roll),
        ("flag", _flag),
    )
}
