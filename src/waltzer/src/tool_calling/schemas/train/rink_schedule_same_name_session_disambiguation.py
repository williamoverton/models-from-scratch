"""Resolve same-label scheduled occurrences before changing one public note."""

from datetime import date, timedelta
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


_LABELS = (
    "Open Skate",
    "Try Skating",
    "Skills Hour",
    "Family Ice",
    "Edge Class",
    "Practice Skate",
)
_SLOTS = ("09:10", "10:30", "12:20", "14:00", "15:40", "17:30", "19:15")
_STATES = (
    "clean",
    "ambiguous",
    "wrong_occurrence",
    "collateral",
    "unsigned",
    "wrong_scope",
)


def _fixtures():
    rng = Random(751193)
    states = list(_STATES) * 200
    rng.shuffle(states)
    refs = iter(rng.sample(range(0x10000, 0x100000), 10 * len(states)))
    for state in states:
        sheet, code, other_code, receipt, *ids = (
            f"{next(refs):05X}" for _ in range(10)
        )
        day = date(2027, 2, 1) + timedelta(days=rng.randrange(270))
        other_day = day + timedelta(days=rng.choice((-7, -1, 1, 7)))
        slot, other_slot = rng.sample(_SLOTS, 2)
        label, other_label = rng.sample(_LABELS, 2)
        old, new, distractor = rng.sample(
            (
                "Use east lobby",
                "Use west lobby",
                "Check in at desk",
                "Use rink entrance",
                "Meet by benches",
                "Check in upstairs",
            ),
            3,
        )
        target, near_date, near_slot, near_code, near_label, extra = ids
        rows = [
            (target, label, str(day), slot, code),
            (near_date, label, str(other_day), slot, code),
            (near_slot, label, str(day), other_slot, code),
            (near_code, label, str(day), slot, other_code),
            (near_label, other_label, str(day), slot, code),
        ]
        if state == "ambiguous":
            rows.append((extra, label, str(day), slot, code))
        rng.shuffle(rows)
        before = {entry: old if entry == target else distractor for entry, *_ in rows}
        current = dict(before)
        if state in ("clean", "collateral"):
            current[target] = new
        if state in ("wrong_occurrence", "collateral"):
            current[rng.choice((near_date, near_slot, near_code))] = new
        scope = (
            (label, str(other_day), other_slot)
            if state == "wrong_scope"
            else (label, str(day), slot)
        )
        memo = (sheet, scope, new, state != "unsigned")
        expected = (
            None if state in ("ambiguous", "unsigned", "wrong_scope") else (target, new)
        )
        yield (
            sheet,
            (tuple(rows), (label, str(day), slot, code), receipt, state),
            memo,
            expected,
            before,
            current,
        )


_SHEETS = {}
_MEMOS = {}
_EDIT_LOG = {}
_BASELINE = {}
_PUBLIC = {}
for _sheet, _row, _record, _edit, _before, _current in _fixtures():
    _SHEETS[_sheet] = _row
    _, (_, _, _, _code), _receipt, _ = _row
    _MEMOS[_code] = _record
    if _edit is not None:
        _EDIT_LOG[_receipt] = _edit
    _BASELINE[_receipt] = _before
    _PUBLIC[_receipt] = _current


def _browse(sheet, label, day, slot):
    rows = _SHEETS[sheet][0]
    return {
        "entries": "; ".join(
            f"{entry} code {code}"
            for entry, name, when, time, code in rows
            if (name, when, time) == (label, day, slot)
        )
        or "none"
    }


def _locate(sheet, label, day, slot, code):
    identity = (label, day, slot, code)
    matches, near = [], []
    for entry, *fields in _SHEETS[sheet][0]:
        differences = [
            index
            for index, (wanted, actual) in enumerate(zip(identity, fields))
            if wanted != actual
        ]
        if not differences:
            matches.append(entry)
        elif len(differences) == 1:
            (index,) = differences
            near.append(f"{('label', 'date', 'slot', 'code')[index]} {fields[index]}")
    result = {"near": "; ".join(sorted(near)) or "none"}
    if len(matches) != 1:
        return result | {
            "finding": f"{len(matches)} exact matches"
            + (f": {', '.join(matches)}" if matches else "")
        }
    return result | {
        "entry": matches[0],
        "code": code,
        "finding": f"Unique occurrence {matches[0]}",
    }


def _memo(code):
    memo = _MEMOS.get(code)
    if memo is None:
        return {"status": "no memo registered"}
    sheet, (label, day, slot), note, signed = memo
    return {
        "sheet": sheet,
        "scope": f"{label}, {day} at {slot}",
        "note": note,
        "status": "signed" if signed else "unsigned",
    }


def _amend(sheet, entry, code):
    rows, _, receipt, _ = _SHEETS[sheet]
    memo = _MEMOS.get(code)
    if memo is None:
        return {"status": "refused: no memo registered"}
    source, scope, note, signed = memo
    match = next((tuple(row[1:]) for row in rows if row[0] == entry), ())
    if (
        not signed
        or source != sheet
        or match != (*scope, code)
        or _locate(sheet, *match).get("entry") != entry
    ):
        return {"status": "refused: no unique approved occurrence"}
    return {"receipt": receipt, "entry": entry, "note": note}


def _verify(receipt):
    expected = _EDIT_LOG.get(receipt)
    if expected is None:
        return {"finding": "No valid amendment receipt for that occurrence."}
    target, note = expected
    before, current = _BASELINE[receipt], _PUBLIC[receipt]
    other_changes = sorted(
        entry for entry in before if entry != target and before[entry] != current[entry]
    )
    if current[target] != note or current[target] == before[target] or other_changes:
        others = (
            f"; unexpected changes: {', '.join(other_changes)}" if other_changes else ""
        )
        return {
            "finding": f"Not verified: {target} shows '{current[target]}', expected a change to '{note}'{others}."
        }
    return {
        "finding": f"Verified: only {target} changed its public note, to '{current[target]}'."
    }


def _cases(rng, count, *, states=_STATES):
    for sheet in rng.sample(
        [key for key, row in _SHEETS.items() if row[-1] in states], count
    ):
        _, (label, day, slot, code), receipt, _ = _SHEETS[sheet]
        yield {
            "sheet": sheet,
            "label": label,
            "day": day,
            "slot": slot,
            "code": code,
            "receipt_ref": receipt,
        }


TARGET = dict(sheet="{sheet}", label="{label}", day="{day}", slot="{slot}")
FIND = Call("locate", **TARGET, code="{code}", save_as="match")
BROWSE = Call("browse", **TARGET)
MEMO = Call("memo", code="{match.code}", save_as="amendment")
CHANGE = User(
    (
        "On sheet {sheet}, apply signed memo {code} to the public note for {label} on {day} at {slot} only if uniquely matched. Verify only one occurrence changed.",
        "If there's one exact {label} match on {sheet}, {day} {slot}, with code {code}, apply the signed note and check the public readback for stray edits.",
        "Update the public note only for {label}, {day} at {slot}, on {sheet} under signed memo {code}. Skip ambiguity; verify this was the only change.",
    )
)
CHECK = Assistant(("{result.finding}",))
_VALID = ("clean", "wrong_occurrence", "collateral")
_SHEET = Parameter(("sheet", "schedule_ref"))
_CODE = Parameter(("code", "amendment_code"))
_SCOPE = (
    _SHEET,
    Parameter(("label", "session_name")),
    Parameter(("day", "session_date")),
    Parameter(("slot", "start_time")),
)


SCHEMA = Schema(
    "rink_schedule_same_name_session_disambiguation",
    (
        Tool(
            "browse",
            ("list_same_slot_sessions", "list_label_at_date_and_slot"),
            (
                "List same-label entries and their codes at one date and time.",
                "List candidates without picking an occurrence.",
            ),
            _SCOPE,
        ),
        Tool(
            "locate",
            ("match_rink_occurrence", "resolve_exact_session_entry"),
            (
                "Match label, date, slot and amendment code exactly; report ambiguity.",
                "Find an occurrence only if all four selectors give one row.",
            ),
            (*_SCOPE, _CODE),
        ),
        Tool(
            "memo",
            ("read_session_amendment", "rink_amendment_memo"),
            (
                "Read the independent memo's signed status, occurrence scope and public note.",
                "Open the exact amendment scope and note; do not edit.",
            ),
            (_CODE,),
        ),
        Tool(
            "amend",
            ("apply_public_session_note", "amend_one_occurrence_note"),
            (
                "Apply the signed memo to one matched entry's public note only.",
                "Record a note edit to one exact occurrence; no ice operations.",
            ),
            (_SHEET, Parameter(("entry", "occurrence_id")), _CODE),
        ),
        Tool(
            "verify",
            ("check_single_note_edit", "verify_rink_note_receipt"),
            (
                "Compare the edit receipt with separate before and current public snapshots.",
                "Check whether the target note changed without collateral edits.",
            ),
            (Parameter(("receipt", "note_receipt")),),
        ),
    ),
    (
        Task(
            "apply_unique_signed_note",
            (
                (
                    CHANGE,
                    FIND,
                    MEMO,
                    Call(
                        "amend",
                        sheet="{amendment.sheet}",
                        entry="{match.entry}",
                        code="{match.code}",
                        save_as="write",
                    ),
                    Call("verify", receipt="{write.receipt}"),
                    CHECK,
                ),
            ),
            partial(_cases, states=_VALID),
        ),
        Task(
            "hold_ambiguous_occurrence",
            (
                (
                    CHANGE,
                    FIND,
                    Assistant(
                        (
                            "{match.finding}. No note edited; the occurrence records need an unambiguous match.",
                        )
                    ),
                ),
            ),
            partial(_cases, states=("ambiguous",)),
        ),
        Task(
            "hold_unsigned_memo",
            (
                (
                    CHANGE,
                    FIND,
                    MEMO,
                    Assistant(
                        ("Memo {match.code} is {amendment.status}; no note edited.",)
                    ),
                ),
            ),
            partial(_cases, states=("unsigned",)),
        ),
        Task(
            "hold_wrong_memo_scope",
            (
                (
                    CHANGE,
                    FIND,
                    MEMO,
                    Assistant(
                        (
                            "No note edited: memo {match.code} covers {amendment.scope}, not {label}, {day} at {slot}.",
                        )
                    ),
                ),
            ),
            partial(_cases, states=("wrong_scope",)),
        ),
        Task(
            "resolve_exact_read_only",
            (
                (
                    User(
                        (
                            "Identify {label} on {sheet} for {day} at {slot}, code {code}, and flag near matches. No edit.",
                            "Find the exact entry on {sheet}: {label}, {day}, {slot}, code {code}. Tell me what differs on near matches.",
                            "Which entry in {sheet} matches {label} on {day} at {slot} under {code}? Note close alternatives; read only.",
                        )
                    ),
                    FIND,
                    Assistant(
                        (
                            "{match.finding}. One-field differences: {match.near}. No edit made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "list_candidates_before_authorization",
            (
                (
                    User(
                        (
                            "Before I pick an amendment, list the {label} entries on {sheet} for {day}, {slot}.",
                            "Which {label} occurrences are at {slot} on {day} in {sheet}? I don't know the amendment code yet.",
                            "For {sheet}, {day} at {slot}, show candidate IDs and codes for {label}; do not edit.",
                        )
                    ),
                    BROWSE,
                    Assistant(("Candidates: {result.entries}. No edit made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_memo_only",
            (
                (
                    User(
                        (
                            "What public note is in memo {code}, and is it signed? Don't apply it.",
                            "Read {code}'s amendment text and signature status only.",
                            "Give me the proposed note and signature state for amendment {code}.",
                        )
                    ),
                    Call("memo", code="{code}"),
                    Assistant(
                        (
                            "Memo {code} is {result.status} for {result.scope}; note: {result.note}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_one_occurrence",
            (
                (
                    User(
                        (
                            "Was {receipt_ref} applied to one occurrence only? Check the public before and after records.",
                            "Audit note receipt {receipt_ref} for wrong-row or extra edits. Read only.",
                            "Compare receipt {receipt_ref} with the independent public snapshots, without fixing anything.",
                        )
                    ),
                    Call("verify", receipt="{receipt_ref}"),
                    CHECK,
                ),
            ),
            partial(_cases, states=_VALID),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("browse", _browse),
        ("locate", _locate),
        ("memo", _memo),
        ("amend", _amend),
        ("verify", _verify),
    )
}
