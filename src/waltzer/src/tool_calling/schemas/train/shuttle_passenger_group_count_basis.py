"""Reconcile group counts in offline passenger handouts, not live manifests."""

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


_GROUPS = (
    "Alder",
    "Ash",
    "Beech",
    "Birch",
    "Cedar",
    "Elm",
    "Fir",
    "Hazel",
    "Larch",
    "Maple",
    "Oak",
    "Pine",
    "Rowan",
    "Willow",
)
_EDITIONS = (
    "awards",
    "book fair",
    "choir",
    "conference",
    "craft day",
    "exhibition",
    "family day",
    "film night",
    "matinee",
    "open house",
    "recital",
    "reunion",
    "school visit",
    "workshop",
)
_OUTCOMES = (
    "included",
    "incremental",
    "no_basis",
    "no_count",
    "wrong_group",
    "impossible",
    "tally_differs",
)


def _fixtures():
    rng = Random(67428)
    specs = list(product(_GROUPS, _EDITIONS, _OUTCOMES))
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x10000, 0x100000), len(specs) * 2))
    sheets, addenda, publications = {}, {}, {}
    for group, edition, outcome in specs:
        sheet, addendum = (f"{next(codes):05x}" for _ in range(2))
        extra = rng.randrange(1, 8)
        booked = (
            extra - 1 if outcome == "impossible" else rng.randrange(max(3, extra), 35)
        )
        included = outcome in ("included", "impossible")
        if outcome not in ("included", "incremental", "no_count", "impossible"):
            included = bool(rng.getrandbits(1))
        basis = "included" if included else "additional"
        total = booked if included else booked + extra
        named = (
            rng.choice(tuple(name for name in _GROUPS if name != group))
            if outcome == "wrong_group"
            else group
        )
        missing_count = outcome == "no_count" or (
            included
            and outcome in ("included", "tally_differs")
            and bool(rng.getrandbits(1))
        )
        addenda[addendum] = {
            "group": named,
            "companions": "not entered" if missing_count else extra,
            "basis": "unspecified" if outcome == "no_basis" else basis,
        }
        different = rng.choice((-1, 1, 2)) if outcome == "tally_differs" else 0
        publications[sheet] = {"group": group, "printed_total": total + different}
        sheets[sheet] = {
            "group": group,
            "edition": edition,
            "outcome": outcome,
            "worksheet_count": booked,
            "addendum": addendum,
            "source": rng.choice(("group form", "clerk transcript", "proofing return")),
            "count_unit": rng.choice(
                ("named people", "passenger entries", "distinct guests")
            ),
            "total": total,
        }
    return sheets, addenda, publications


_SHEETS, _ADDENDA, _PUBLICATIONS = _fixtures()


def _worksheet(sheet):
    row = _SHEETS[sheet]
    return {
        "group": row["group"],
        "worksheet_count": row["worksheet_count"],
        "addendum": row["addendum"],
    }


def _addendum(addendum):
    return _ADDENDA[addendum]


def _tally(sheet):
    return _PUBLICATIONS[sheet]


def _source(sheet):
    return {"source": _SHEETS[sheet]["source"]}


def _unit(sheet):
    return {"unit": _SHEETS[sheet]["count_unit"]}


def _cases(rng, count, outcome=None):
    pool = [
        (sheet, row)
        for sheet, row in _SHEETS.items()
        if outcome is None or row["outcome"] == outcome
    ]
    for sheet, row in rng.sample(pool, count):
        yield {key: row[key] for key in ("group", "edition", "total")} | {
            "sheet": sheet
        }


SHEET = Parameter(("sheet", "group_sheet_ref"))
ADDENDUM = Parameter(("addendum", "companion_note_ref"))
WORKSHEET = Call("worksheet", sheet="{sheet}", save_as="base")
ADDENDUM_READ = Call("addendum", addendum="{base.addendum}", save_as="note")
TALLY = Call("tally", sheet="{sheet}", save_as="paper")
RECONCILE = User(
    (
        "For {group}, {edition} sheet {sheet}, do companions count in the worksheet number or on top? Give a verified total only if the scoped note is clear and the printed tally agrees.",
        "Reconcile the {group} group on {sheet} ({edition}). Use its companion note to decide whether to add anyone. Confirm the total against the printed tally or leave it unconfirmed.",
        "Check whether to add companions for {group}, {edition}, sheet {sheet}. Report a total only after the worksheet and its group-specific note support it and the printed tally matches.",
    )
)


def _task(task_id, prompt, reply, *calls, outcome=None):
    return Task(
        task_id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="shuttle_passenger_group_count_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "worksheet",
            ("read_group_worksheet", "lookup_worksheet_headcount"),
            (
                "Read the recorded group count and companion addendum reference.",
                "Inspect the worksheet's group, count and linked note ID.",
            ),
            (SHEET,),
        ),
        Tool(
            "addendum",
            ("read_companion_addendum", "lookup_companion_basis"),
            (
                "Read which group the note covers, companion count and inclusion basis.",
                "Inspect companion count, group scope and whether the count is already included.",
            ),
            (ADDENDUM,),
        ),
        Tool(
            "tally",
            ("read_printed_group_tally", "filed_passenger_total"),
            (
                "Look up the group count in the separately filed print tally.",
                "Read the group and total shown in the issued handout.",
            ),
            (SHEET,),
        ),
        Tool(
            "source",
            ("read_worksheet_source", "group_sheet_provenance"),
            (
                "Read the original source of the worksheet transcription.",
                "Identify what the worksheet was copied from.",
            ),
            (SHEET,),
        ),
        Tool(
            "unit",
            ("read_count_legend", "lookup_headcount_unit"),
            (
                "Read the tally unit from the worksheet legend.",
                "Inspect what a count represents, without reconciling companions.",
            ),
            (SHEET,),
        ),
    ),
    tasks=(
        _task(
            "included",
            RECONCILE,
            "The note says companions are already included, so their separate subtotal isn't needed. The worksheet and printed tally both give {paper.printed_total}.",
            WORKSHEET,
            ADDENDUM_READ,
            TALLY,
            outcome="included",
        ),
        _task(
            "incremental",
            RECONCILE,
            "The note adds {note.companions} companions to {base.worksheet_count}, giving {total}. The printed tally agrees.",
            WORKSHEET,
            ADDENDUM_READ,
            TALLY,
            outcome="incremental",
        ),
        _task(
            "no_basis",
            RECONCILE,
            "The note gives {note.companions} companions but doesn't say whether they're included. Please confirm the basis; no total verified.",
            WORKSHEET,
            ADDENDUM_READ,
            outcome="no_basis",
        ),
        _task(
            "no_count",
            RECONCILE,
            "Companions are additional, but the note leaves their count blank. How many should be added? No total verified.",
            WORKSHEET,
            ADDENDUM_READ,
            outcome="no_count",
        ),
        _task(
            "wrong_group",
            RECONCILE,
            "The companion note belongs to {note.group}, not {group}. Please provide the note for {group}; no total verified.",
            WORKSHEET,
            ADDENDUM_READ,
            outcome="wrong_group",
        ),
        _task(
            "impossible",
            RECONCILE,
            "The note says {note.companions} are included, but the entire worksheet count is only {base.worksheet_count}. Please correct the records; no total verified.",
            WORKSHEET,
            ADDENDUM_READ,
            outcome="impossible",
        ),
        _task(
            "tally_differs",
            RECONCILE,
            "The note marks companions as {note.basis}, but the worksheet calculation and printed tally disagree. No total verified.",
            WORKSHEET,
            ADDENDUM_READ,
            TALLY,
            outcome="tally_differs",
        ),
        _task(
            "printed_tally",
            User(
                (
                    "Read the total as printed for {group}, {edition} sheet {sheet}. Don't recalculate it.",
                    "What group and total does the issued tally for {sheet} actually show? Print only.",
                    "For {sheet}, quote the filed tally, without interpreting companion counts.",
                )
            ),
            "The filed tally shows {paper.printed_total} for {paper.group}. That's the printed number, not a reconciliation.",
            TALLY,
        ),
        _task(
            "count_unit",
            User(
                (
                    "What does one count represent on {group}'s {edition} sheet {sheet}? Read the legend only.",
                    "Give me the tally unit defined in the legend for {sheet}, not the count.",
                    "Check whether {sheet}'s legend says what it counts. Don't use the companion note.",
                )
            ),
            "The legend counts {result.unit}.",
            Call("unit", sheet="{sheet}"),
        ),
        _task(
            "source",
            User(
                (
                    "What was the worksheet for {group}, {edition} sheet {sheet}, transcribed from?",
                    "Read the worksheet source for {sheet}. I don't need numbers or companion notes.",
                    "Identify the source document type for worksheet {sheet}, not its published tally.",
                )
            ),
            "Worksheet source: {result.source}.",
            Call("source", sheet="{sheet}"),
        ),
    ),
)

SIMULATIONS = {
    "worksheet": (direct_case, _worksheet),
    "addendum": (direct_case, _addendum),
    "tally": (direct_case, _tally),
    "source": (direct_case, _source),
    "unit": (direct_case, _unit),
}
