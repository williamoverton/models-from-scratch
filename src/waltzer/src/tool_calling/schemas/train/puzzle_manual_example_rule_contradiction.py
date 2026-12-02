"""Distinguish a mistranslated example from a source defect or an exception."""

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


_PIECES = (
    "fox",
    "kite",
    "rook",
    "seal",
    "moon",
    "bell",
    "moth",
    "fern",
    "hare",
    "crown",
    "shell",
    "wolf",
)
_MODES = ("Night", "Rain", "Fog", "Wind", "Dusk", "Frost")


def _records():
    rng = Random(3570)
    for piece, mode, count, source_bad, target_bad, note_kind, intake in product(
        _PIECES,
        _MODES,
        range(2, 5),
        (False, True),
        (False, True),
        range(3),
        (False, True),
    ):
        shift = rng.choice((-1, 1))
        original = count + shift if source_bad else count
        translated = original + shift if target_bad else original
        # Use the source deviation first, then the target deviation, or an
        # unused alternate if both examples follow the rule.
        alternate = count + shift
        different = max(count, alternate) + 1
        allowed = (
            mode if note_kind != 1 else _MODES[(_MODES.index(mode) + 1) % len(_MODES)],
            different if note_kind == 2 else alternate,
        )
        yield piece, mode, count, original, translated, allowed, intake


# Opaque reference assignment is independent of fixture columns and collision-free.
# Assign the catalog keys separately from the row generation RNG.
_ROWS = tuple(_records())
_KEYS = iter(Random(774).sample(range(0x10000, 0xFFFFF), 4 * len(_ROWS)))
_MANUALS = {}
for record in _ROWS:
    manual, archive, note, ticket = (f"{next(_KEYS):05x}" for _ in range(4))
    _MANUALS[manual] = (archive, note, ticket, *record)
_ARCHIVES = {row[0]: row for row in _MANUALS.values()}
_NOTES = {row[1]: row for row in _MANUALS.values()}
_TICKETS = {row[2]: row for row in _MANUALS.values()}


def _target(manual):
    archive, note, _, piece, mode, count, _, shown, _, _ = _MANUALS[manual]
    return {
        "rule": f"Move the {piece} {count} spaces.",
        "example": f"{mode}: the {piece} moves {shown} spaces.",
        "archive": archive,
        "note": note,
    }


def _original(archive):
    _, _, _, piece, mode, count, shown, _, _, _ = _ARCHIVES[archive]
    return {
        "rule": f"{piece.capitalize()} advances {count} spaces.",
        "example": f"{mode}: {piece} advances {shown} spaces.",
    }


def _exception(note):
    _, _, _, piece, _, _, _, _, (mode, distance), _ = _NOTES[note]
    return f"Only in {mode} may the {piece} move {distance} spaces instead of the printed distance."


def _preview(manual):
    row = _MANUALS[manual]
    return {
        **_target(manual),
        **({"ticket": row[2]} if row[-1] else {"hold": "Errata intake is closed."}),
    }


def _finding(row):
    _, _, _, _, mode, rule, source, target, allowed, _ = row
    source_defect = source != rule and allowed != (mode, source)
    translation_defect = (
        target != source and target != rule and allowed != (mode, target)
    )
    if translation_defect:
        return "both" if source_defect else "translation"
    if source_defect:
        return "source"
    if target != rule and allowed == (mode, target):
        return "exception"
    return "consistent"


def _file(ticket):
    row = _TICKETS[ticket]
    if not row[-1] or _finding(row) != "translation":
        return {"status": "not filed"}
    return {"status": "filed for target example only"}


def _cases(rng, count, *, finding=None, open_intake=None, other=False):
    choices = []
    for manual, row in _MANUALS.items():
        observed = _finding(row)
        if (
            finding is not None
            and observed != finding
            and (finding, observed) != ("source", "both")
        ):
            continue
        if open_intake is not None and row[-1] != open_intake:
            continue
        if other and observed == "translation":
            continue
        choices.append(
            dict(
                manual=manual,
                archive=row[0],
                note=row[1],
                explanation=_EXPLANATIONS[observed],
            )
        )
    return rng.sample(choices, count)


_EXPLANATIONS = {
    "both": "The original example already disagrees with its own rule. The translated example introduces a different move that also disagrees with the rule. The note permits neither move in this mode.",
    "source": "The original example already disagrees with its own rule, and the note does not cover it.",
    "translation": "The translated example introduces an unsupported move that is not in the source example.",
    "exception": "The note permits this exact move in the example's mode; the example is a documented exception.",
    "consistent": "The translated example follows the printed distance and the source has no unsupported move.",
}
_AUDIT = User(
    (
        "For manual {manual}, compare the original and translated examples with the rule and any exception. Explain where the apparent conflict comes from.",
        "Check whether the example in {manual} conflicts with its rule in translation, in the original, in both, or not at all once the exception note is read.",
        "Can you reconcile the rule and example in {manual}? Read the archived wording and exception note too; don't edit anything.",
    )
)
_FILE = User(
    (
        "Review example {manual}. File target errata only if the translation introduced an unsupported move, the original has no defect, and intake is open.",
        "If the example in {manual} has a translation-only contradiction and can still take errata, file it against the target, not the original.",
        "Check {manual} before filing an example issue. Proceed only for a translation-only defect and only while intake is open.",
    )
)
_COMPARE = (
    Call("original", archive="{target.archive}", save_as="source"),
    Call("exception", note="{target.note}", save_as="exception_note"),
)


def _conditional(branch):
    tail = {
        "file": (
            Call("file", ticket="{target.ticket}"),
            Assistant(("{explanation} Errata filed for the translated example only.",)),
        ),
        "blocked": (
            Assistant(("{explanation} Intake is closed, so I did not file it.",)),
        ),
        "other": (Assistant(("{explanation} I did not file target errata.",)),),
    }
    return (
        _FILE,
        Call("preview", manual="{manual}", save_as="target"),
        *_COMPARE,
        *tail[branch],
    )


_MANUAL = Parameter(("manual", "example_record"))
_ARCHIVE = Parameter(("archive", "source_reference"))
_NOTE = Parameter(("note", "exception_reference"))
_TICKET = Parameter(("ticket", "intake_reference"))
SIMULATIONS = {
    "target": (direct_case, _target),
    "original": (direct_case, _original),
    "exception": (direct_case, _exception),
    "preview": (direct_case, _preview),
    "file": (direct_case, _file),
}
SCHEMA = Schema(
    id="puzzle_manual_example_rule_contradiction",
    tools=(
        Tool(
            "target",
            ("read_target_example", "get_translated_example"),
            (
                "Read translated rule and sample with evidence links.",
                "Fetch target example, rule and archive references.",
            ),
            (_MANUAL,),
        ),
        Tool(
            "original",
            ("read_original_example", "fetch_source_example"),
            (
                "Read the archived rule and sample verbatim.",
                "Open original example wording; read only.",
            ),
            (_ARCHIVE,),
        ),
        Tool(
            "exception",
            ("read_exception_note", "fetch_rule_exception"),
            (
                "Read the documented exception's scope.",
                "Fetch the scope and move covered by the note.",
            ),
            (_NOTE,),
        ),
        Tool(
            "preview",
            ("preview_example_errata", "check_errata_intake"),
            (
                "Show target evidence and errata intake eligibility without filing.",
                "Preview target filing and return a ticket only if intake is open.",
            ),
            (_MANUAL,),
        ),
        Tool(
            "file",
            ("file_example_errata", "submit_target_example_issue"),
            (
                "File a translation-only example defect with an eligible ticket.",
                "Record a target example issue; never edit its source.",
            ),
            (_TICKET,),
        ),
    ),
    tasks=(
        *(
            Task(
                f"audit_{finding}",
                (
                    (
                        _AUDIT,
                        Call("target", manual="{manual}", save_as="target"),
                        *_COMPARE,
                        Assistant(("{explanation}",)),
                    ),
                ),
                partial(_cases, finding=finding),
            )
            for finding in ("source", "translation", "exception", "consistent")
        ),
        Task(
            "quote_original",
            (
                (
                    User(
                        (
                            "Quote the archived rule and example at {archive}.",
                            "Read source reference {archive} verbatim, both the rule and worked move.",
                            "What did the original rule and example say in archive {archive}?",
                        )
                    ),
                    Call("original", archive="{archive}"),
                    Assistant(("{result.rule} Example: {result.example}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_note",
            (
                (
                    User(
                        (
                            "Quote the exception note {note} without changing it.",
                            "What exact move and mode does note {note} cover?",
                            "Read the wording of exception reference {note}.",
                        )
                    ),
                    Call("exception", note="{note}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_translation",
            (_conditional("file"),),
            partial(_cases, finding="translation", open_intake=True),
        ),
        Task(
            "hold_closed",
            (_conditional("blocked"),),
            partial(_cases, finding="translation", open_intake=False),
        ),
        Task("hold_other_cause", (_conditional("other"),), partial(_cases, other=True)),
    ),
    offer_all_tools=True,
)
