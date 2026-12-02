"""Attribute an outer cover only from a witness scoped to its printing."""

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


_PRINTERS = (
    "Harrow Litho",
    "Ives & Bell",
    "Mere Print",
    "Kite Works",
    "Alder Rooms",
    "Flint & Sons",
)


def _archive():
    rng = Random(41789)
    codes = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0x100000), 3600))
    surfaces, folios, index, credits = {}, {}, {}, {}
    for _ in range(1200):
        cover, folio, credit_id = (next(codes) for _ in range(3))
        outer = rng.choice((*_PRINTERS, "illegible"))
        liner = rng.choice(_PRINTERS)
        surfaces[cover] = {"outer": outer, "lining": liner}
        index[cover] = folio
        scope = rng.choice(("outer cover", "outer cover", "lining", "unassigned"))
        printer = rng.choice((outer, outer, liner, rng.choice(_PRINTERS)))
        if printer == "illegible":
            printer = rng.choice(_PRINTERS)
        folios[folio] = {"scope": scope, "printer": printer}
        if scope == "outer cover" and outer == printer:
            credits[cover] = credit_id
    return surfaces, folios, index, credits


_SURFACES, _FOLIOS, _INDEX, _CREDITS = _archive()
_BY_CREDIT = {credit_id: cover for cover, credit_id in _CREDITS.items()}


def _surface(cover, surface):
    return {"mark": _SURFACES[cover][surface]}


def _witness(folio):
    return _FOLIOS[folio]


def _map(cover):
    return {
        "outer": _SURFACES[cover]["outer"],
        "lining": _SURFACES[cover]["lining"],
        "folio": _INDEX[cover],
    }


def _compare(cover):
    outer = _SURFACES[cover]["outer"]
    witness = _FOLIOS[_INDEX[cover]]
    finding = {
        "outer_mark": outer,
        "witness": f"{witness['printer']} ({witness['scope']})",
    }
    if cover in _CREDITS:
        return {
            **finding,
            "verdict": "outer credit corroborated",
            "credit_id": _CREDITS[cover],
        }
    if witness["scope"] != "outer cover":
        verdict = "witness does not credit outer printing"
    elif outer == "illegible":
        verdict = "outer mark unreadable; agreement unknown"
    else:
        verdict = "outer mark and outer-printing witness disagree"
    return {**finding, "verdict": verdict}


def _file(credit_id):
    cover = _BY_CREDIT[credit_id]
    return {"note": f"Outer-cover printer for {cover}: {_SURFACES[cover]['outer']}."}


def _cases(rng, count, *, eligible=None):
    pool = tuple(
        cover for cover in _INDEX if eligible is None or (cover in _CREDITS) == eligible
    )
    for _ in range(count):
        cover = rng.choice(pool)
        yield {
            "cover": cover,
            "surface": rng.choice(("outer", "lining")),
            "folio": _INDEX[cover],
        }


def _confirmed(rng, count):
    return _cases(rng, count, eligible=True)


def _unconfirmed(rng, count):
    return _cases(rng, count, eligible=False)


_FILE = User(
    (
        "File the outer-cover printer credit on {cover} only if the separate printing witness agrees with the outer mark.",
        "For {cover}, record an outer printing credit only with a matching witness for that surface. Don't use the lining mark as evidence.",
        "Update the outer credit for {cover} if the cover mark is corroborated by a witness specific to outer printing. Otherwise leave it alone.",
    )
)
COVER = Parameter(("cover", "cover_key"))
SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("surface", _surface),
        ("witness", _witness),
        ("map", _map),
        ("compare", _compare),
        ("file", _file),
    )
}

SCHEMA = Schema(
    id="sheet_cover_bindery_cover_lining_attribution",
    offer_all_tools=True,
    tools=(
        Tool(
            "surface",
            ("read_surface_mark", "inspect_cover_side"),
            (
                "Transcribe one specified cover surface.",
                "Read the outer or lining mark only.",
            ),
            (COVER, Parameter(("surface", "cover_side"))),
        ),
        Tool(
            "witness",
            ("read_printing_folio", "inspect_credit_witness"),
            (
                "Read a separate printing credit and its scope.",
                "Look up the witness by folio reference.",
            ),
            (Parameter(("folio", "ledger_leaf")),),
        ),
        Tool(
            "map",
            ("map_cover_marks", "list_cover_layers"),
            (
                "Separate outer and lining marks and locate the printing folio.",
                "Read both marks by surface with the witness reference.",
            ),
            (COVER,),
        ),
        Tool(
            "compare",
            ("reconcile_outer_credit", "check_outer_printing"),
            (
                "Compare the outer mark to the scoped printing witness.",
                "Test independent support for an outer printer credit.",
            ),
            (COVER,),
        ),
        Tool(
            "file",
            ("file_outer_printer", "record_cover_credit"),
            (
                "File only a corroborated outer printer credit.",
                "Record the outer credit identified by verification.",
            ),
            (Parameter(("credit_id", "credit_token")),),
        ),
    ),
    tasks=(
        Task(
            "one_surface",
            (
                (
                    User(
                        (
                            "Read only the {surface} mark on {cover}.",
                            "What is stamped on the {surface} surface of {cover}?",
                            "Transcribe the {surface} side of cover {cover}; no credit attribution.",
                        )
                    ),
                    Call("surface", cover="{cover}", surface="{surface}"),
                    Assistant(("{surface} mark: {result.mark}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "printing_folio",
            (
                (
                    User(
                        (
                            "Which printer and surface does the separate credit on folio {folio} name?",
                            "Read the printing witness at {folio}, not the cover marks.",
                            "Summarize folio {folio}'s printer credit and its scope.",
                        )
                    ),
                    Call("witness", folio="{folio}"),
                    Assistant(
                        ("Folio {folio}: {result.printer}; scope: {result.scope}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "partition_with_witness",
            (
                (
                    User(
                        (
                            "For {cover}, keep the outer and lining marks separate and report the printer named by the linked folio.",
                            "List both surface marks on {cover} without conflating them. Also read the separate printing witness.",
                            "On {cover}, which marks are outside and inside, and what does its printing folio actually credit?",
                        )
                    ),
                    Call("map", save_as="marks", cover="{cover}"),
                    Call("witness", folio="{marks.folio}"),
                    Assistant(
                        (
                            "Outer: {marks.outer}. Lining: {marks.lining}. Separate witness: {result.printer} ({result.scope}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_only",
            (
                (
                    User(
                        (
                            "Check whether the printing witness supports the outer attribution for {cover}; don't record anything.",
                            "On {cover}, does the witness apply to the outer mark and agree with it? Just report.",
                            "Compare the outer mark and independent credit for {cover}. No catalog changes.",
                        )
                    ),
                    Call("compare", cover="{cover}"),
                    Assistant(
                        (
                            "Outer mark: {result.outer_mark}. Witness: {result.witness}; {result.verdict}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_confirmed",
            (
                (
                    _FILE,
                    Call("compare", save_as="review", cover="{cover}"),
                    Call("file", credit_id="{review.credit_id}"),
                    Assistant(("Filed. {result.note}",)),
                ),
            ),
            _confirmed,
        ),
        Task(
            "hold_unconfirmed",
            (
                (
                    _FILE,
                    Call("compare", cover="{cover}"),
                    Assistant(
                        (
                            "No credit filed: {result.verdict}. Mark: {result.outer_mark}; witness: {result.witness}.",
                        )
                    ),
                ),
            ),
            _unconfirmed,
        ),
    ),
)
