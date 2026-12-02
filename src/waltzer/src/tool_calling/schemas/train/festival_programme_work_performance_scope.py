"""Keep work notes separate from credits for individual programme occurrences."""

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
    rng = Random(52418)
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * 900))
    titles = ("Paper Tide", "Dry Harbour", "Kite House", "Night Ferry", "Salt Field")
    notes = (
        "One continuous movement",
        "Uses a bell motif",
        "Written for two reeds",
        "Dedicated to the river pilots",
        "Based on a dockside tune",
    )
    groups = (
        "June Reed Trio",
        "Firth Players",
        "Ash Duo",
        "Lamp Consort",
        "North Pier Quartet",
        "Bay Circle",
    )
    for _ in range(900):
        work, left, right, first_sheet, second_sheet = (
            f"{next(refs):05X}" for _ in range(5)
        )
        title, note = rng.choice(titles), rng.choice(notes)
        printed = rng.choice(groups)
        alternative, third = rng.sample(
            [group for group in groups if group != printed], 2
        )
        actual = rng.choice(
            (
                (printed, printed),
                (printed, alternative),
                (alternative, printed),
                (alternative, third),
                (None, printed),
                (printed, None),
            )
        )
        other_printed = rng.choice((printed, alternative, third))
        yield (
            work,
            title,
            note,
            (left, first_sheet, printed, actual[0]),
            (right, second_sheet, other_printed, actual[1]),
        )


_ROWS = tuple(_records())
_WORKS = {
    work: (title, note, left[0], right[0]) for work, title, note, left, right in _ROWS
}
_ENTRIES = {
    entry: (work, sheet, printed)
    for work, _, _, left, right in _ROWS
    for entry, sheet, printed, _ in (left, right)
}
_SHEETS = {
    sheet: (entry, actual)
    for _, _, _, left, right in _ROWS
    for entry, sheet, _, actual in (left, right)
}


def _work(work):
    title, note, _, _ = _WORKS[work]
    return {"title": title, "note": note}


def _print(entry):
    work, sheet, printed = _ENTRIES[entry]
    return {"work": work, "bill": printed, "stage_ref": sheet}


def _stage(sheet):
    entry, actual = _SHEETS[sheet]
    return {"entry": entry, "played_by": actual or "not recorded"}


def _occurrences(work):
    _, _, first, second = _WORKS[work]
    return {"first": first, "second": second}


def _annotate(entry, sheet):
    _, linked_sheet, printed = _ENTRIES[entry]
    owner, actual = _SHEETS[sheet]
    if sheet != linked_sheet or owner != entry or actual is None or actual == printed:
        return {"status": "refused"}
    return {"status": "annotated", "entry": entry, "performer": actual}


def _comparison(entry, printed, actual):
    if actual is None:
        return f"{entry}: billed {printed}; stage performer unrecorded."
    if actual == printed:
        return f"{entry}: {actual} agrees with the bill."
    return f"{entry}: billed {printed}; stage records {actual}."


def _cases(rng, count, *, annotate=None):
    eligible = []
    for work, _, _, left, right in _ROWS:
        first, second = rng.sample((left, right), 2)
        _, _, printed, actual = first
        if annotate is None or annotate == (actual is not None and actual != printed):
            eligible.append((work, first, second))
    for work, first, second in rng.sample(eligible, count):
        entry, sheet, printed, actual = first
        other, _, other_printed, other_actual = second
        yield {
            "work": work,
            "entry": entry,
            "sheet": sheet,
            "other": other,
            "comparison": _comparison(entry, printed, actual),
            "other_comparison": _comparison(other, other_printed, other_actual),
            "stage_relation": (
                "The stage logs name the same group."
                if actual and actual == other_actual
                else "The stage logs name different groups."
                if actual and other_actual
                else "The missing stage credit prevents a same-group conclusion."
            ),
        }


WORK = Parameter(("work", "composition_ref"))
ENTRY = Parameter(("entry", "occurrence"))
SHEET = Parameter(("sheet", "stage_ref"))
BILL = Call("print", entry="{entry}", save_as="bill")
STAGE = Call("stage", sheet="{bill.stage_ref}", save_as="observed")
ANNOTATE = User(
    (
        "For {entry}, add an actual-performer note only if its own signed stage sheet names a different group than the bill. Keep the original bill and other entries as they are.",
        "Check {entry}'s printed credit against its signed stage sheet. If a different performer is recorded, annotate this entry with that performer; don't replace the printed credit.",
        "Please annotate {entry} with who actually played only when its stage sheet names someone other than the billed group. Don't copy credits from repeats or alter the original bill.",
    )
)

SIMULATIONS = {
    "work": (direct_case, _work),
    "print": (direct_case, _print),
    "stage": (direct_case, _stage),
    "occurrences": (direct_case, _occurrences),
    "annotate": (direct_case, _annotate),
}

SCHEMA = Schema(
    id="festival_programme_work_performance_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "work",
            ("read_composition_note", "work_catalogue_note"),
            (
                "Read the shared composition title and note.",
                "Get the work note, not a performance credit.",
            ),
            (WORK,),
        ),
        Tool(
            "print",
            ("read_printed_credit", "programme_occurrence"),
            (
                "Read the printed bill and stage sheet link for one entry.",
                "Look up the advertised performer and related record IDs.",
            ),
            (ENTRY,),
        ),
        Tool(
            "stage",
            ("read_stage_sheet", "signed_performance_credit"),
            (
                "Read who played from a signed stage sheet.",
                "Get one occurrence's observed performer by stage sheet ref.",
            ),
            (SHEET,),
        ),
        Tool(
            "occurrences",
            ("list_work_occurrences", "repeat_programme_index"),
            (
                "Find programme entries for a composition.",
                "List the two occurrences of a work.",
            ),
            (WORK,),
        ),
        Tool(
            "annotate",
            ("add_actual_performer_note", "annotate_post_show_credit"),
            (
                "Annotate one occurrence from its signed sheet if its performer differs from print.",
                "Add a post-show credit from the linked sheet without changing the original bill.",
            ),
            (ENTRY, SHEET),
        ),
    ),
    tasks=(
        Task(
            "shared_composition_note",
            (
                (
                    User(
                        (
                            "What composition note applies to both performances of work {work}?",
                            "Give me the shared catalogue note for {work}, not anyone's performance credit.",
                            "For {work}, what's the note that follows the piece from slot to slot?",
                        )
                    ),
                    Call("work", work="{work}"),
                    Assistant(
                        ("{result.title}: {result.note}. That's a work-level note.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "advertised_credit",
            (
                (
                    User(
                        (
                            "Who was billed for programme entry {entry}? I only need the print credit.",
                            "Read the performer as printed for {entry}, regardless of who played.",
                            "I'm transcribing the bill for {entry}. Which group does it name?",
                        )
                    ),
                    BILL,
                    Assistant(("The printed entry bills {bill.bill}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stage_credit",
            (
                (
                    User(
                        (
                            "Who actually played according to signed sheet {sheet}?",
                            "Read the observed performer on stage sheet {sheet}, not the bill.",
                            "Pull the performance credit recorded on stage sheet {sheet}.",
                        )
                    ),
                    Call("stage", sheet="{sheet}"),
                    Assistant(("Stage sheet for {result.entry}: {result.played_by}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "find_repeats",
            (
                (
                    User(
                        (
                            "Which entries contain work {work}? Only give me the occurrence references.",
                            "Find both programme placements of {work}; skip the credits.",
                            "I need the entry IDs for the two performances of composition {work}.",
                        )
                    ),
                    Call("occurrences", work="{work}"),
                    Assistant(("The entries are {result.first} and {result.second}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_repeated_credits",
            (
                (
                    User(
                        (
                            "For repeat entries {entry} and {other}, compare each bill with its stage sheet. Did the same group play both?",
                            "Check who was billed versus who played at {entry} and {other}. Say whether the observed performers match.",
                            "Compare the two performance credits for {entry} and {other} against their own stage sheets, not the shared work note.",
                        )
                    ),
                    BILL,
                    STAGE,
                    Call("print", entry="{other}", save_as="other_bill"),
                    Call(
                        "stage",
                        sheet="{other_bill.stage_ref}",
                        save_as="other_observed",
                    ),
                    Assistant(("{comparison} {other_comparison} {stage_relation}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "annotate_verified_difference",
            (
                (
                    ANNOTATE,
                    BILL,
                    STAGE,
                    Call("annotate", entry="{entry}", sheet="{bill.stage_ref}"),
                    Assistant(
                        (
                            "Added {result.performer} as the actual performer for {result.entry}. The printed bill and other entries are unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, annotate=True),
        ),
        Task(
            "leave_unverified_or_matching_credit",
            (
                (
                    ANNOTATE,
                    BILL,
                    STAGE,
                    Assistant(
                        (
                            "{comparison} No note added; the bill and other entries are unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, annotate=False),
        ),
    ),
)
