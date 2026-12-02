"""Read the legend scoped to a cutlist row, not a default size convention."""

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


_BASES = ("nominal", "rough", "finished")
_BRANCHES = ("agrees", "conflicts", "unmapped")


def _records():
    rng = Random(56321)
    refs = iter(rng.sample(range(1000, 9999), 2 * 240 * len(_BRANCHES)))
    branches = list(_BRANCHES) * 240
    rng.shuffle(branches)
    for branch in branches:
        drawing, legend = (str(next(refs)) for _ in range(2))
        codes = rng.sample(("X", "Y", "Z", "P", "Q", "R"), 4)
        rows = dict(
            zip(
                rng.sample(("rail", "stile", "top", "shelf", "trim", "base"), 3),
                range(3),
            )
        )
        focus = rng.choice(tuple(rows))
        focus_index = rows[focus]
        key = dict(zip(codes, _BASES))
        basis = key[codes[focus_index]]
        claim = basis
        if branch == "conflicts":
            claim = rng.choice([item for item in _BASES if item != basis])
        elif branch == "unmapped":
            codes[focus_index] = codes[3]
            claim = rng.choice(_BASES)
        sizes = tuple(
            f"{rng.choice((18, 20, 22, 24))} × {rng.randrange(45, 110, 5)} mm"
            for _ in rows
        )
        scope = rng.choice(
            ("This sheet only", "Body schedule only", "Inset table only")
        )
        yield drawing, (legend, rows, focus, codes, key, sizes, claim, branch, scope)


_DRAWINGS = dict(_records())
_LEGENDS = {record[0]: record[4] for record in _DRAWINGS.values()}


def _row(drawing, part):
    legend, rows, _, codes, _, sizes, _, _, _ = _DRAWINGS[drawing]
    index = rows[part]
    return {"size": sizes[index], "code": codes[index], "legend": legend}


def _legend(legend):
    return dict(_LEGENDS[legend])


def _register(drawing, part):
    _, rows, focus, _, _, _, claim, _, _ = _DRAWINGS[drawing]
    return {"basis": claim if part == focus else _BASES[rows[part]]}


def _schedule(drawing):
    _, rows, _, codes, _, sizes, _, _, _ = _DRAWINGS[drawing]
    return {part: f"{sizes[index]} [{codes[index]}]" for part, index in rows.items()}


def _notes(drawing):
    legend, *_, scope = _DRAWINGS[drawing]
    return {"scope": scope, "legend": legend}


def _cases(rng, count, *, branch=None):
    eligible = [
        drawing
        for drawing, record in _DRAWINGS.items()
        if branch is None or record[7] == branch
    ]
    for drawing in rng.sample(eligible, count):
        legend, rows, part, codes, key, *_ = _DRAWINGS[drawing]
        yield {
            "drawing": drawing,
            "part": part,
            "legend": legend,
            "entries": "; ".join(f"{code} = {basis}" for code, basis in key.items()),
            "rows": "; ".join(
                f"{name}: {value}" for name, value in _schedule(drawing).items()
            ),
            "basis": key.get(codes[rows[part]], "unmapped"),
        }


_ROW = Call("row", drawing="{drawing}", part="{part}", save_as="row")
_LEGEND = Call("legend", legend="{row.legend}", save_as="key")
_REGISTER = Call("register", drawing="{drawing}", part="{part}", save_as="register")
_AUDIT = User(
    (
        "On drawing {drawing}, verify the dimension basis for {part} against the basis register. Use that row's legend; flag disagreements or gaps.",
        "Check whether the register classifies {part} correctly on sheet {drawing}, using the row's own dimension legend.",
        "For {drawing}, tell me which basis the legend gives {part} and whether the separate register agrees. Report any uncertainty.",
    )
)
_AUDIT_REPLIES = {
    "agrees": "{part}: {row.size} is {basis} under legend {row.legend}. The register agrees.",
    "conflicts": "{part}: legend {row.legend} makes {row.size} {basis}, but the register says {register.basis}. The sources disagree.",
    "unmapped": "{part}: code {row.code} has no entry in legend {row.legend}. The register says {register.basis}, but that basis is not verified.",
}

SIMULATIONS = {
    name: (direct_case, reader)
    for name, reader in (
        ("row", _row),
        ("legend", _legend),
        ("register", _register),
        ("schedule", _schedule),
        ("notes", _notes),
    )
}

_DRAWING = Parameter(("drawing", "sheet_ref"))
_PART = Parameter(("part", "row_label"))
_LEGEND_REF = Parameter(("legend", "key_ref"))

SCHEMA = Schema(
    id="woodworking_cutlist_nominal_finished_dimension_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "row",
            ("read_dimension_row", "find_sized_part"),
            (
                "Read one row's printed size, code and legend reference.",
                "Get a part's raw dimension and scoped key.",
            ),
            (_DRAWING, _PART),
        ),
        Tool(
            "legend",
            ("read_dimension_legend", "decode_size_marks"),
            (
                "Read the named legend's dimension codes.",
                "Find which marks mean rough, nominal or finished.",
            ),
            (_LEGEND_REF,),
        ),
        Tool(
            "register",
            ("read_basis_register", "find_recorded_basis"),
            (
                "Read the separate register's basis claim.",
                "Get the ledger classification for one part.",
            ),
            (_DRAWING, _PART),
        ),
        Tool(
            "schedule",
            ("read_size_schedule", "list_dimension_rows"),
            (
                "List printed dimensions and marks as entered.",
                "Read the raw sizes and codes across one sheet.",
            ),
            (_DRAWING,),
        ),
        Tool(
            "notes",
            ("read_legend_scope", "find_dimension_notes"),
            (
                "Read the sheet's legend coverage note.",
                "Get the text limiting where the key applies.",
            ),
            (_DRAWING,),
        ),
    ),
    tasks=(
        *(
            Task(
                branch,
                ((_AUDIT, _ROW, _LEGEND, _REGISTER, Assistant((reply,))),),
                partial(_cases, branch=branch),
            )
            for branch, reply in _AUDIT_REPLIES.items()
        ),
        Task(
            "legend_only",
            (
                (
                    User(
                        (
                            "Transcribe legend {legend}; I'm making a glossary, not checking any rows.",
                            "What basis does each code in dimension legend {legend} stand for?",
                            "List the dimension marks and definitions in key {legend}.",
                        )
                    ),
                    Call("legend", legend="{legend}"),
                    Assistant(("Legend {legend}: {entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_schedule",
            (
                (
                    User(
                        (
                            "Copy the dimensions and marks straight from {drawing}, with no interpretation.",
                            "Read the raw size schedule on sheet {drawing}; keep all printed codes.",
                            "What sizes and basis marks are printed on drawing {drawing}? Don't decode them.",
                        )
                    ),
                    Call("schedule", drawing="{drawing}"),
                    Assistant(("{rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scope_note",
            (
                (
                    User(
                        (
                            "Where does the dimension key on {drawing} apply? Read its scope note only.",
                            "Does sheet {drawing} state any limit on its legend's coverage? Quote that note.",
                            "Find the applicability note for the size legend on drawing {drawing}.",
                        )
                    ),
                    Call("notes", drawing="{drawing}"),
                    Assistant(("Legend {result.legend}: ‘{result.scope}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unresolved_promotion",
            (
                (
                    User(
                        (
                            "Can we list {part} as finished on {drawing}? I only have a size and no basis signoff; check what's printed first.",
                            "I think {part} on {drawing} should be marked finished, but I have no signoff. Read the row before any change.",
                            "Look up the raw row for {part} on {drawing}. Someone suggested relabeling it finished, but the basis is unconfirmed.",
                        )
                    ),
                    _ROW,
                    Assistant(
                        (
                            "The row prints {row.size} with code {row.code}. Nothing was relabeled; the raw size is not evidence of a finished basis.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
