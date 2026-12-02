"""Find shared exhibition attendance windows without issuing invitations."""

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

ARTISTS = ("Ari", "Bea", "Cato", "Devi", "Eli", "Fia", "Gus", "Hana")


def _fixtures():
    rng = Random(341907)
    ids = iter(rng.sample(range(1000, 10000), 3 * 512))
    shows, diaries, desk = {}, {}, {}
    for _ in range(512):
        show, sheet, log = (f"{next(ids)}" for _ in range(3))
        a, b, guest = rng.sample(ARTISTS, 3)
        start = rng.randint(8, 12)
        required = (a, b) if rng.randrange(4) else None
        entries = {
            a: ((start, start + 2), (start + 4, start + 7)),
            b: rng.choice(
                (
                    ((start + 1, start + 3), (start + 5, start + 8)),
                    ((start + 2, start + 4), (start + 7, start + 8)),
                    ((start, start + 1),),
                    (),
                )
            ),
            guest: rng.choice((((start + 2, start + 3),), None, ())),
        }
        missing = rng.randrange(6)
        if missing in (0, 1):
            entries[a] = None
        if missing in (0, 2):
            entries[b] = None
        # The desk transcribed its own copy; its entry for one artist may differ.
        observed = {
            **entries,
            b: rng.choice((entries[b], entries[b], None, ((start + 1, start + 2),))),
        }
        shows[show] = sheet, log, required, guest
        diaries[sheet] = entries
        desk[log] = sheet, observed
    return shows, diaries, desk


SHOWS, DIARIES, DESK = _fixtures()


def _cases(rng, count):
    for show in rng.sample(tuple(SHOWS), count):
        sheet, log, _, _ = SHOWS[show]
        yield {"show": show, "sheet": sheet, "log": log}


def _verification_cases(rng, count):
    logs = tuple(DESK)
    for case in _cases(rng, count):
        if rng.randrange(4) == 0:
            case["log"] = rng.choice([log for log in logs if log != case["log"]])
        yield case


def _slots(windows):
    if windows is None:
        return "not recorded"
    return ", ".join(f"{lo:02d}:00–{hi:02d}:00" for lo, hi in windows) or "none"


def _attendance(show):
    sheet, _, required, guest = SHOWS[show]
    return {
        "sheet": sheet,
        "required": ", ".join(required) if required else "not recorded",
        "optional": guest,
    }


def _diary(sheet):
    return {
        "windows": "; ".join(
            f"{artist}: {_slots(windows)}" for artist, windows in DIARIES[sheet].items()
        )
    }


def _desk(log):
    _, entries = DESK[log]
    return {
        "windows": "; ".join(
            f"{artist}: {_slots(windows)}" for artist, windows in entries.items()
        )
    }


def _intersection(show, sheet):
    expected, _, required, _ = SHOWS[show]
    if sheet != expected:
        return {"finding": "That diary is not linked to this exhibition."}
    if required is None:
        return {
            "finding": "The matching required-attendance list is unavailable. No common window can be certified."
        }
    entries = DIARIES[sheet]
    known = [entries[artist] for artist in required if entries.get(artist) is not None]
    missing = [artist for artist in required if entries.get(artist) is None]
    if not known:
        return {
            "finding": "No required artist supplied windows; common availability is unknown."
        }
    windows = list(known[0])
    for other in known[1:]:
        windows = [
            (max(a, c), min(b, d))
            for a, b in windows
            for c, d in other
            if max(a, c) < min(b, d)
        ]
    if not windows:
        finding = "No common positive-length interval; the recorded required artists already rule it out."
    elif missing:
        finding = f"Known-only candidate windows: {_slots(windows)}. Unconfirmed for {', '.join(missing)}."
    else:
        finding = f"All common windows: {_slots(windows)}."
    return {"finding": finding}


def _reconcile(sheet, log):
    source_sheet, observed = DESK[log]
    if source_sheet != sheet:
        return {
            "comparison": "This desk log is linked to a different diary; no transcription comparison is valid."
        }
    declared = DIARIES[sheet]
    changes = []
    for artist in sorted(declared.keys() | observed.keys()):
        first, second = declared.get(artist), observed.get(artist)
        if first != second:
            changes.append(f"{artist}: diary {_slots(first)}, desk {_slots(second)}")
        elif first is None:
            changes.append(f"{artist}: missing from both")
    return {
        "comparison": "; ".join(changes) if changes else "All recorded windows agree."
    }


def _task(name, prompts, *calls, reply, cases=_cases):
    return Task(name, ((User(prompts), *calls, Assistant((reply,))),), cases)


SCHEMA = Schema(
    "gallery_exhibition_artist_availability_intersection",
    (
        Tool(
            "attendance",
            ("read_attendance", "show_required_artists"),
            (
                "Read required and optional artists and diary reference.",
                "Find an exhibition's attendance list and diary key.",
            ),
            (Parameter(("show", "exhibition")),),
        ),
        Tool(
            "diary",
            ("read_diary", "artist_windows"),
            (
                "Read artist availability from a diary sheet.",
                "List original windows by artist.",
            ),
            (Parameter(("sheet", "diary_id")),),
        ),
        Tool(
            "desk",
            ("read_desk_log", "desk_windows"),
            (
                "Read the desk's separately recorded availability.",
                "List windows from the desk copy.",
            ),
            (Parameter(("log", "desk_id")),),
        ),
        Tool(
            "intersection",
            ("common_windows", "intersect_attendance"),
            (
                "Find overlapping required-artist windows for a show and diary.",
                "Compute all shared windows; distinguish missing entries.",
            ),
            (Parameter(("show", "exhibition")), Parameter(("sheet", "diary_id"))),
        ),
        Tool(
            "reconcile",
            ("compare_window_sources", "check_desk_copy"),
            (
                "Compare diary and independent desk windows.",
                "Find differences or missing entries between availability sources.",
            ),
            (Parameter(("sheet", "diary_id")), Parameter(("log", "desk_id"))),
        ),
    ),
    (
        _task(
            "plan",
            (
                "For exhibition {show}, find every window all required artists can attend. Ignore optional guests; no invites.",
                "Read the attendance brief for {show}, then work out all possible shared times. Note any gaps in the records.",
                "Which intervals can the required artists for {show} all make? If the records are incomplete, give only what they support.",
            ),
            Call("attendance", show="{show}", save_as="brief"),
            Call("intersection", show="{show}", sheet="{brief.sheet}"),
            reply="{result.finding} No invites sent.",
        ),
        _task(
            "diary_only",
            (
                "Read all artists' original windows in sheet {sheet}, not the show intersection.",
                "What hours are on diary {sheet}, including any missing artist entries?",
                "Give me the availability as recorded in {sheet}; don't combine the entries.",
            ),
            Call("diary", sheet="{sheet}"),
            reply="Original diary: {result.windows}.",
        ),
        _task(
            "desk_only",
            (
                "Show me the desk's own availability entries in log {log}.",
                "Read the desk copy {log}; I don't need the artists' original sheet.",
                "What windows did the desk write down in {log}?",
            ),
            Call("desk", log="{log}"),
            reply="Desk log: {result.windows}.",
        ),
        _task(
            "verify",
            (
                "Does diary {sheet} agree with the desk copy {log}? Flag disagreements and missing evidence.",
                "Compare availability from sheet {sheet} with log {log}; don't silently fill blanks.",
                "Audit the desk transcription {log} against the source windows in {sheet}.",
            ),
            Call("reconcile", sheet="{sheet}", log="{log}"),
            reply="Source check: {result.comparison}",
            cases=_verification_cases,
        ),
        _task(
            "attendance_only",
            (
                "Who has to attend {show}? Keep the optional guest separate. Nobody has approved a time or invitations.",
                "Just check the required and optional names for {show}; nothing should go out.",
                "For {show}, pull the attendance brief only. The schedule isn't approved.",
            ),
            Call("attendance", show="{show}"),
            reply="Required: {result.required}. Optional: {result.optional}. No invites sent.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "attendance": (direct_case, _attendance),
    "diary": (direct_case, _diary),
    "desk": (direct_case, _desk),
    "intersection": (direct_case, _intersection),
    "reconcile": (direct_case, _reconcile),
}
