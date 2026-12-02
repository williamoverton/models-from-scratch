"""Reconcile attendance only when independent evidence supports a correction."""

from functools import partial
from hashlib import sha256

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


def _evidence(session, learner):
    roster, kiosk, instructor, minutes, stamp = sha256(
        f"{session}/{learner}".encode()
    ).digest()[:5]
    return roster, kiosk, instructor, minutes, stamp


def _roster(session, learner):
    roster, _, _, _, _ = _evidence(session, learner)
    return {
        "entry": f"{session}/{learner}",
        "stored": ("absent", "late", "present")[roster % 3],
    }


def _checkin(session, learner):
    _, kiosk, _, minutes, _ = _evidence(session, learner)
    if kiosk % 4 == 0:
        return {"kiosk": "no event"}
    return {
        "kiosk": (
            "verified entry",
            "shared badge, identity unverified",
            "verified entry",
        )[kiosk % 4 - 1],
        "time": f"09:{minutes % 10:02d}",
    }


def _instructor(session, learner):
    _, _, instructor, _, stamp = _evidence(session, learner)
    if instructor % 4 == 0:
        return {"mark": "not filed"}
    return {
        "mark": "absent" if instructor % 4 == 1 else "present",
        "sheet": f"I-{stamp:03d}",
    }


def _history(entry):
    session, learner = entry.split("/", 1)
    roster, _, _, _, stamp = _evidence(session, learner)
    return {
        "current": _roster(session, learner)["stored"],
        "editor": ("instructor", "roster sync")[roster % 2],
        "saved": f"10:{stamp % 60:02d}",
    }


def _correct(entry, mark):
    session, learner = entry.split("/", 1)
    old = _roster(session, learner)["stored"]
    if (
        mark != "present"
        or old == mark
        or _instructor(session, learner)["mark"] != mark
        or _checkin(session, learner)["kiosk"] != "verified entry"
    ):
        return {"status": "unchanged", "mark": old}
    return {"status": "corrected", "mark": mark, "old": old}


def _cases(rng, count, *, branch=None):
    for _ in range(count):
        while True:
            session = (
                f"{rng.choice(('BIO', 'GEO', 'ART', 'MUS'))}-{rng.randrange(100, 999)}"
            )
            learner = f"L{rng.randrange(1000, 9999)}"
            entry = f"{session}/{learner}"
            stored = _roster(session, learner)["stored"]
            if stored == "present":
                route = 2
            elif (
                _checkin(session, learner)["kiosk"] == "verified entry"
                and _instructor(session, learner)["mark"] == "present"
            ):
                route = 0
            else:
                route = 1
            if branch is None or branch == route:
                yield {"session": session, "learner": learner, "entry": entry}
                break


SESSION_LEARNER = (
    Parameter(("session", "meeting_ref")),
    Parameter(("learner", "student_ref")),
)
ENTRY = Parameter(("entry", "roster_ref"))
REVIEW = User(
    (
        "Reconcile {learner} in {session}. Change the roster to present only if a verified kiosk entry and the instructor both confirm attendance. Otherwise keep the existing value.",
        "For {session}, audit {learner}'s roster mark against the kiosk and instructor. Fix it to present if both corroborate presence; leave it alone if either source doesn't establish that.",
        "Check attendance for {learner} at {session}. You may fix the roster to present with both a verified entry and an instructor's present mark. No change if evidence is insufficient.",
    )
)
ROSTER = Call("roster", session="{session}", learner="{learner}", save_as="row")
CHECKIN = Call("checkin", session="{session}", learner="{learner}", save_as="kiosk")
INSTRUCTOR = Call(
    "instructor", session="{session}", learner="{learner}", save_as="sheet"
)

SCHEMA = Schema(
    id="education_attendance_evidence_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "roster",
            ("read_roster_mark", "find_attendance_entry"),
            (
                "Read the saved attendance mark and roster entry reference for a learner and session.",
                "Look up the official roster value for one learner at a class meeting.",
            ),
            SESSION_LEARNER,
        ),
        Tool(
            "checkin",
            ("read_kiosk_entry", "lookup_checkin_evidence"),
            (
                "Read a learner's kiosk check-in time and badge verification for a session.",
                "Find the kiosk record and whether it verifies the learner's identity.",
            ),
            SESSION_LEARNER,
        ),
        Tool(
            "instructor",
            ("read_instructor_mark", "lookup_teacher_sheet"),
            (
                "Read the instructor's recorded mark for the learner in a session.",
                "Look up the instructor's roll sheet, separate from the official roster.",
            ),
            SESSION_LEARNER,
        ),
        Tool(
            "history",
            ("read_mark_history", "inspect_roster_edit"),
            (
                "Read the roster entry's current value, last editor and save time.",
                "Find the latest recorded edit for a specific roster entry.",
            ),
            (ENTRY,),
        ),
        Tool(
            "correct",
            ("correct_roster_mark", "write_attendance_value"),
            (
                "Change the roster entry to a corroborated attendance mark.",
                "Write a correction to the official roster; does not edit source evidence.",
            ),
            (ENTRY, Parameter(("mark", "new_value"))),
        ),
    ),
    tasks=(
        Task(
            "reconcile_a",
            (
                (
                    REVIEW,
                    ROSTER,
                    CHECKIN,
                    INSTRUCTOR,
                    Call("correct", entry="{row.entry}", mark="{sheet.mark}"),
                    Assistant(
                        (
                            "The verified kiosk entry at {kiosk.time} agrees with sheet {sheet.sheet}. I corrected the roster from {result.old} to {result.mark}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=0),
        ),
        Task(
            "reconcile_b",
            (
                (
                    REVIEW,
                    ROSTER,
                    CHECKIN,
                    INSTRUCTOR,
                    Assistant(
                        (
                            "I kept the roster at {row.stored}. Kiosk evidence: {kiosk.kiosk}. Instructor mark: {sheet.mark}. Together they don't establish presence.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=1),
        ),
        Task(
            "reconcile_c",
            (
                (
                    REVIEW,
                    ROSTER,
                    CHECKIN,
                    INSTRUCTOR,
                    Assistant(
                        (
                            "I left the existing {row.stored} mark unchanged. Kiosk: {kiosk.kiosk}. Instructor: {sheet.mark}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
        Task(
            "kiosk_receipt",
            (
                (
                    User(
                        (
                            "Check the badge record for {learner} at {session}; is it a verified check-in? Don't edit attendance.",
                            "For {session}, tell me what the kiosk recorded for {learner}, not what the roster says.",
                            "Was the kiosk entry for {learner} in {session} verified? I only need the kiosk evidence.",
                        )
                    ),
                    CHECKIN,
                    Assistant(("Kiosk evidence: {kiosk.kiosk}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "teacher_readout",
            (
                (
                    User(
                        (
                            "What did the instructor mark for {learner} in {session}? Keep the roster as is.",
                            "Pull the instructor's roll for {session}; I need only {learner}'s mark.",
                            "Before reconciling anything, tell me the instructor's attendance mark for {learner} at {session}.",
                        )
                    ),
                    INSTRUCTOR,
                    Assistant(("Instructor mark: {sheet.mark}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "last_editor",
            (
                (
                    User(
                        (
                            "Who last saved roster entry {entry}, and when? Don't make corrections.",
                            "Read the latest roster edit for {entry}, including the editor and time.",
                            "For {entry}, I need the last editor and timestamp, not the kiosk or teacher evidence.",
                        )
                    ),
                    Call("history", entry="{entry}"),
                    Assistant(
                        (
                            "The {result.editor} saved {result.current} at {result.saved}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "roster": (direct_case, _roster),
    "checkin": (direct_case, _checkin),
    "instructor": (direct_case, _instructor),
    "history": (direct_case, _history),
    "correct": (direct_case, _correct),
}
