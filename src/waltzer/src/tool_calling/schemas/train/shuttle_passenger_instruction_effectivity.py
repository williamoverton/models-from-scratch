"""Resolve archived passenger text by explicit session and effective date."""

from datetime import date, timedelta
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


_VENUES = (
    "Alder",
    "Ash",
    "Birch",
    "Cedar",
    "Elm",
    "Fir",
    "Hazel",
    "Holly",
    "Larch",
    "Maple",
    "Oak",
    "Pine",
    "Rowan",
    "Willow",
)
_PROGRAMS = (
    "awards",
    "book fair",
    "concert",
    "conference",
    "craft fair",
    "exhibition",
    "family day",
    "film weekend",
    "lecture",
    "open house",
    "orientation",
    "reunion",
    "science fair",
    "workshops",
)
_SESSIONS = (
    "early",
    "late",
    "matinee",
    "evening",
    "first sitting",
    "second sitting",
    "member",
    "guest",
)
_OUTCOMES = (
    "match",
    "no_session",
    "no_date",
    "date_gap",
    "overlap",
    "proof_only",
    "cover_conflict",
)


def _fixtures():
    rng = Random(93845)
    specs = list(product(_VENUES, _PROGRAMS, _OUTCOMES))
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x10000, 0x100000), len(specs) * 4))
    folders, covers = {}, {}
    for venue, program, outcome in specs:
        folder, notice, sibling, old = (f"{next(codes):05x}" for _ in range(4))
        session, other = rng.sample(_SESSIONS, 2)
        day = date(2032, 1, 1) + timedelta(days=rng.randrange(366))
        if outcome == "date_gap":
            low, high = rng.choice(((1, 3), (-5, -1)))
        else:
            low, high = rng.choice(((0, 3), (-2, 0), (-3, 5)))
        start, end = ((day + timedelta(days=n)).isoformat() for n in (low, high))
        near_end = min(-1, low - 1)
        near_start = max(1, high + 1)
        past, future = (near_end - 4, near_end), (near_start, near_start + 4)
        decoy_session = rng.choice((session, other))
        decoy_window = rng.choice((past, future))
        if outcome == "overlap":
            decoy_session, decoy_window = session, (-10, 8)
        elif decoy_session == other and rng.getrandbits(1):
            decoy_window = (-10, 8)
        decoy_state = (
            "proof" if outcome != "overlap" and rng.randrange(3) == 0 else "issued"
        )
        old_window = future if decoy_window == past else past
        old_state = "proof" if rng.randrange(3) == 0 else "issued"
        decoy_start, decoy_end = (
            (day + timedelta(days=n)).isoformat() for n in decoy_window
        )
        old_start, old_end = ((day + timedelta(days=n)).isoformat() for n in old_window)
        state = "proof" if outcome == "proof_only" else "issued"
        rows = [
            (notice, session, start, end, state),
            (sibling, decoy_session, decoy_start, decoy_end, decoy_state),
            (old, session, old_start, old_end, old_state),
        ]
        rng.shuffle(rows)
        for ref, tag, lo, hi, status in rows:
            if ref == notice and outcome == "cover_conflict":
                shifted_start = (day + timedelta(days=low - 2)).isoformat()
                tag, lo, hi, status = rng.choice(
                    (
                        (other, lo, hi, status),
                        (tag, shifted_start, hi, status),
                        (tag, lo, hi, "proof"),
                    )
                )
            covers[ref] = {"session": tag, "from": lo, "through": hi, "state": status}
        folders[folder] = {
            "series": f"{venue} {program}",
            "session": "not specified" if outcome == "no_session" else session,
            "date": "not specified" if outcome == "no_date" else day.isoformat(),
            "notice": notice,
            "session_names": f"{session}, {other}",
            "posted_dates": {
                session: f"{day.isoformat()}, {(day + timedelta(days=rng.randrange(1, 6))).isoformat()}",
                other: (day + timedelta(days=rng.randrange(-4, 5))).isoformat(),
            },
            "proof": ", ".join(
                ref for ref, _, _, _, status in rows if status == "proof"
            )
            or "none",
            "rows": rows,
            "outcome": outcome,
        }
    return folders, covers


_FOLDERS, _COVERS = _fixtures()


def _index(folder):
    return {
        "columns": "notice, session, from, through, state",
        "entries": _FOLDERS[folder]["rows"],
    }


def _cover(notice):
    return _COVERS[notice]


def _sessions(folder):
    return {"session_names": _FOLDERS[folder]["session_names"]}


def _proof(folder):
    return {"open_proofs": _FOLDERS[folder]["proof"]}


def _dates(folder, session):
    row = _FOLDERS[folder]
    return {"posted_dates": row["posted_dates"].get(session, "none recorded")}


def _cases(rng, count, outcome=None):
    pool = [
        (folder, row)
        for folder, row in _FOLDERS.items()
        if outcome is None or row["outcome"] == outcome
    ]
    for folder, row in rng.sample(pool, count):
        yield {key: row[key] for key in ("series", "session", "date", "notice")} | {
            "folder": folder
        }


FOLDER = Parameter(("folder", "notice_collection"))
NOTICE = Parameter(("notice", "notice_ref"))
SESSION = Parameter(("session", "program_session"))
INDEX = Call("index", folder="{folder}", save_as="idx")
COVER = Call("cover", notice="{notice}", save_as="file")
CHOOSE = User(
    (
        "For {series} folder {folder}, session {session}, date {date}: which notice applies? Confirm only a unique issued entry with matching filed cover details.",
        "Find the effective passenger notice in {folder} ({series}). Session given: {session}; date: {date}. Require one issued match and check its cover before naming it.",
        "Check {series} / {folder} on {date}, session {session}. Identify a notice only if the index has one issued match and the deposited cover agrees.",
    )
)


def _task(task_id, prompt, reply, *calls, outcome=None):
    return Task(
        task_id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="shuttle_passenger_instruction_effectivity",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("read_notice_effective_index", "list_notice_validity_rows"),
            (
                "List notice rows with session, inclusive dates and issue state.",
                "Read indexed notice validity and publication metadata.",
            ),
            (FOLDER,),
        ),
        Tool(
            "cover",
            ("read_deposited_notice_cover", "inspect_filed_notice_scope"),
            (
                "Read the filed cover's session, dates and issue state by ID.",
                "Inspect archived cover metadata for one exact notice.",
            ),
            (NOTICE,),
        ),
        Tool(
            "sessions",
            ("read_program_sessions", "list_named_sessions"),
            (
                "Read session headings from the folder's program listing.",
                "List session names without selecting any notice.",
            ),
            (FOLDER,),
        ),
        Tool(
            "proof",
            ("read_notice_proof_register", "find_open_notice_proofs"),
            (
                "Identify open proof copies for a notice folder.",
                "Read the editorial proof register, not the issued index.",
            ),
            (FOLDER,),
        ),
        Tool(
            "dates",
            ("read_session_dates", "list_printed_session_dates"),
            (
                "List the dates printed for a named session in the program.",
                "Read session date options, not notice validity.",
            ),
            (FOLDER, SESSION),
        ),
    ),
    tasks=(
        _task(
            "match",
            CHOOSE,
            "Notice {notice} applies to {session} on {date}. The index and filed cover agree ({file.from} through {file.through}, inclusive).",
            INDEX,
            COVER,
            outcome="match",
        ),
        _task(
            "no_session",
            CHOOSE,
            "Which session should I use for {date}: {result.session_names}? No notice selected.",
            Call("sessions", folder="{folder}"),
            outcome="no_session",
        ),
        _task(
            "no_date",
            CHOOSE,
            "Which date for {session}: {result.posted_dates}? No notice selected.",
            Call("dates", folder="{folder}", session="{session}"),
            outcome="no_date",
        ),
        _task(
            "date_gap",
            CHOOSE,
            "No issued notice in the index covers {date} for {session}. I won't substitute an adjacent date or another session.",
            INDEX,
            outcome="date_gap",
        ),
        _task(
            "overlap",
            CHOOSE,
            "Two issued notices overlap on {date} for {session}. The index doesn't establish a unique choice; please confirm which issue supersedes the other.",
            INDEX,
            outcome="overlap",
        ),
        _task(
            "proof_only",
            CHOOSE,
            "The only matching entry for {session} on {date} is marked proof. I can't confirm an issued notice.",
            INDEX,
            outcome="proof_only",
        ),
        _task(
            "cover_conflict",
            CHOOSE,
            "The index candidate {notice} isn't confirmed: its filed cover says {file.session}, {file.from} through {file.through}, {file.state}. No notice selected.",
            INDEX,
            COVER,
            outcome="cover_conflict",
        ),
        _task(
            "read_cover",
            User(
                (
                    "Read the cover of notice {notice}; don't choose a notice for a date.",
                    "What session, dates, and issue state are printed on {notice}'s filed cover?",
                    "Give me only the filed scope for notice {notice}, not a recommendation.",
                )
            ),
            "Cover: {file.session}, {file.from}–{file.through} inclusive; {file.state}.",
            COVER,
        ),
        _task(
            "session_names",
            User(
                (
                    "List the named sessions for {series} in {folder}; don't choose a notice yet.",
                    "What session headings does folder {folder} use for {series}? No date lookup.",
                    "I need the program's session names from {folder}, not the notice dates.",
                )
            ),
            "Program sessions: {result.session_names}.",
            Call("sessions", folder="{folder}"),
        ),
        _task(
            "open_proof",
            User(
                (
                    "Read the open proof register for {series} folder {folder}; no published notice lookup.",
                    "Any notice proof still open in folder {folder}? Check the proof register only.",
                    "For {folder} ({series}), list any open editorial proofs.",
                )
            ),
            "Open proofs: {result.open_proofs}.",
            Call("proof", folder="{folder}"),
        ),
    ),
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "cover": (direct_case, _cover),
    "sessions": (direct_case, _sessions),
    "proof": (direct_case, _proof),
    "dates": (direct_case, _dates),
}
