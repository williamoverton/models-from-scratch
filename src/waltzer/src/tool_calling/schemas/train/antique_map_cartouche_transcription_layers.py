"""Keep editorial titles, printed lettering, and handwritten additions distinct."""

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


def _fixtures():
    rng = Random(47539)
    ids = iter(rng.sample(range(1000, 10000), 1600))
    for _ in range(800):
        sheet, leaf = f"M{next(ids)}", f"L{next(ids)}"
        place = rng.choice(
            ("Cley", "Hartland", "Rye", "Yarmouth", "Whitby", "Colne", "Wells")
        )
        modern, old, alternative = rng.choice(
            (
                ("Harbor", "Harbour", "Haven"),
                ("Bay", "Baye", "Road"),
                ("Island", "Iland", "Isle"),
                ("Roadstead", "Roads", "Anchorage"),
            )
        )
        prefix = rng.choice(
            ("A Draught of", "A New Platt of", "A True Survey of", "A Chart of")
        )
        full = f"{prefix} {place} {old}"
        damaged = rng.choice((True, False, False))
        claim = rng.choice((full, full, f"{prefix} {place} {alternative}"))
        citation = rng.choice(
            (None, None, "dealer transcript", "accession notebook", "sale handlist")
        )
        yield (
            sheet,
            leaf,
            {
                "title": f"{place} {modern}",
                "claim": claim,
                "citation": citation,
                "printed": f"{prefix} {place} [illegible]" if damaged else full,
                "damaged": damaged,
                "condition": rng.choice(("abrasion", "paper loss", "ink wash"))
                if damaged
                else "intact",
                "hand": rng.choice(
                    (
                        f"{place} {alternative}",
                        f"Old {place}",
                        f"No. {rng.randrange(8, 157)}",
                        None,
                    )
                ),
            },
        )


_SHEETS = {sheet: (leaf, row) for sheet, leaf, row in _fixtures()}
_LEAVES = {leaf: row for leaf, row in _SHEETS.values()}


def _catalog(sheet):
    leaf, row = _SHEETS[sheet]
    return {
        "title": row["title"],
        "claim": row["claim"],
        "citation": row["citation"] or "none filed",
        "leaf": leaf,
    }


def _print(leaf):
    return {"literal": _LEAVES[leaf]["printed"]}


def _hand(leaf):
    return {"addition": _LEAVES[leaf]["hand"] or "none observed"}


def _condition(leaf):
    row = _LEAVES[leaf]
    return {
        "location": "final printed word" if row["damaged"] else "no affected text",
        "condition": row["condition"],
    }


def _citation(sheet):
    return {"source": _catalog(sheet)["citation"]}


def _cases(rng, count, *, damaged=None):
    pool = [
        sheet
        for sheet, (_, row) in _SHEETS.items()
        if damaged is None or damaged == row["damaged"]
    ]
    for sheet in rng.sample(pool, count):
        leaf, row = _SHEETS[sheet]
        if row["damaged"]:
            verdict = "The damaged word does not verify the filed wording."
        elif row["claim"] == row["printed"]:
            verdict = "The visible print agrees with the claim."
        else:
            verdict = "The visible print conflicts with the claim."
        citation = f"cited to {row['citation']}" if row["citation"] else "uncited"
        yield {"sheet": sheet, "leaf": leaf, "verdict": verdict, "provenance": citation}


_SHEET = Parameter(("sheet", "map_ref"))
_LEAF = Parameter(("leaf", "inspection_ref"))
SIMULATIONS = {
    "catalog": (direct_case, _catalog),
    "print": (direct_case, _print),
    "hand": (direct_case, _hand),
    "condition": (direct_case, _condition),
    "citation": (direct_case, _citation),
}

SCHEMA = Schema(
    id="antique_map_cartouche_transcription_layers",
    offer_all_tools=True,
    tools=(
        Tool(
            "catalog",
            ("cartouche_catalog", "filed_map_title"),
            (
                "Read normalized title, print claim, and linked inspection.",
                "Get the catalog title and its claimed literal wording.",
            ),
            (_SHEET,),
        ),
        Tool(
            "print",
            ("printed_cartouche", "read_impressed_letters"),
            (
                "Read literal printed text, preserving unreadable portions.",
                "Get the examiner's transcription of printed letters.",
            ),
            (_LEAF,),
        ),
        Tool(
            "hand",
            ("cartouche_handwriting", "cartouche_pen_text"),
            (
                "Read handwritten additions on the cartouche.",
                "Get the separately logged pen inscription.",
            ),
            (_LEAF,),
        ),
        Tool(
            "condition",
            ("cartouche_condition", "lettering_damage"),
            (
                "Find physical damage and affected lettering.",
                "Read the condition examiner's cartouche notes.",
            ),
            (_LEAF,),
        ),
        Tool(
            "citation",
            ("transcript_citation", "filed_wording_source"),
            (
                "Read the cited source of the catalog transcription.",
                "Find whether the filed wording has a source.",
            ),
            (_SHEET,),
        ),
    ),
    tasks=(
        Task(
            "compare_layers",
            (
                (
                    User(
                        (
                            "Audit {sheet}'s cartouche against the linked inspection: show what is printed, what is handwritten, and what the catalog says. Keep disagreements.",
                            "Check {sheet}'s claimed wording against its inspection. Separate literal print, pen additions, and the normalized title.",
                            "For {sheet}, reconcile the catalog and cartouche evidence without filling damage or losing any uncited claim.",
                        )
                    ),
                    Call("catalog", sheet="{sheet}", save_as="filed"),
                    Call("print", leaf="{filed.leaf}", save_as="ink"),
                    Call("hand", leaf="{filed.leaf}", save_as="pen"),
                    Assistant(
                        (
                            "Printed: {ink.literal}. Handwritten: {pen.addition}. Normalized title: {filed.title}. "
                            "Filed print claim ({provenance}): {filed.claim}. {verdict}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "literal_print",
            (
                (
                    User(
                        (
                            "From {leaf}, copy only the printed cartouche, including any unreadable gap.",
                            "What can actually be read in print on inspection {leaf}? No pen text or editorial title.",
                            "Give me the literal printed line in {leaf}; don't reconstruct missing letters.",
                        )
                    ),
                    Call("print", leaf="{leaf}"),
                    Assistant(("Printed: {result.literal}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pen_layer",
            (
                (
                    User(
                        (
                            "From inspection {leaf}, transcribe just the added handwriting, if any.",
                            "What did someone add in pen, according to {leaf}? Ignore the printed title.",
                            "Read the separate manuscript layer of {leaf}, not the lettering beneath it.",
                        )
                    ),
                    Call("hand", leaf="{leaf}"),
                    Assistant(("Handwritten addition: {result.addition}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_reconstruction",
            (
                (
                    User(
                        (
                            "Could you fill the missing letters in {leaf}? I only have this inspection and no corroborating text.",
                            "Consider restoring the lettering recorded in {leaf}; I don't have another witness for the missing word.",
                            "Can we supply the damaged wording in {leaf} without an alternate impression or a reliable transcript?",
                        )
                    ),
                    Call("condition", leaf="{leaf}"),
                    Assistant(
                        (
                            "The condition note records {result.condition} at the {result.location}. I would leave the gap as unreadable without corroboration.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, damaged=True),
        ),
        Task(
            "read_citation",
            (
                (
                    User(
                        (
                            "Which source, if any, did the cataloger cite for the claimed wording on {sheet}?",
                            "Look up the provenance of {sheet}'s filed transcription; don't appraise the lettering itself.",
                            "Is there a cited transcript source on {sheet}? Return the recorded citation, not the normalized title.",
                        )
                    ),
                    Call("citation", sheet="{sheet}"),
                    Assistant(("Cataloged wording source: {result.source}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
