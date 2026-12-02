"""Intersect evidenced impression dates without turning them into a publication date."""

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
    rng = Random(51028)
    ids = iter(rng.sample(range(1000, 10000), 2400))
    for _ in range(800):
        sheet, dossier, note = f"M{next(ids)}", f"D{next(ids)}", f"N{next(ids)}"
        base = rng.randrange(1660, 1880)
        profile = rng.choice(
            (
                "bounded",
                "early acquisition",
                "no lower",
                "no upper",
                "unbounded",
                "mark conflict",
                "paper conflict",
            )
        )
        lower = None if profile in ("no lower", "unbounded") else base
        upper = (
            None
            if profile in ("no upper", "unbounded")
            else base + rng.randrange(6, 21)
        )
        paper = None if lower is None else base + rng.randrange(-3, 5)
        acquisition = None if upper is None else base + rng.randrange(7, 25)
        if profile == "early acquisition":
            acquisition = base - rng.randrange(1, 7)
        if profile == "paper conflict":
            paper = upper + rng.randrange(1, 6)
        mark = base + rng.randrange(4, 21)
        order = rng.choice(
            (
                "later calendar year",
                "post-print, same year possible",
                "sequence unestablished",
            )
        )
        if upper is None:
            order = "sequence unestablished"
        if profile == "mark conflict":
            mark, order = base, "later calendar year"
        yield (
            sheet,
            dossier,
            note,
            {
                "lower": lower,
                "upper": upper,
                "paper": paper,
                "acquisition": acquisition,
                "engraving": base - rng.randrange(3, 56),
                "mark": mark,
                "order": order,
                "trade_source": rng.choice(
                    (
                        "address notices",
                        "trade directory and relocation notice",
                        "dated address circulars",
                    )
                ),
                "plate_source": rng.choice(
                    (
                        "engraver's dated proof",
                        "signed plate state",
                        "dated plate invoice",
                    )
                ),
            },
        )


_SHEETS = {sheet: (dossier, note, row) for sheet, dossier, note, row in _fixtures()}
_DOSSIERS = {dossier: (note, row) for dossier, note, row in _SHEETS.values()}
_NOTES = {note: row for note, row in _DOSSIERS.values()}


def _imprint(sheet):
    dossier, _, row = _SHEETS[sheet]
    return {
        "address_first": row["lower"],
        "address_last": row["upper"],
        "dossier": dossier,
    }


def _impression(dossier):
    note, row = _DOSSIERS[dossier]
    return {
        "paper_not_before": row["paper"],
        "acquired_by": row["acquisition"],
        "associated_plate_engraved": row["engraving"],
        "note": note,
    }


def _annotation(note):
    row = _NOTES[note]
    return {"year": row["mark"], "relation_to_printing": row["order"]}


def _plate(sheet):
    row = _SHEETS[sheet][2]
    return {"engraving": row["engraving"], "basis": row["plate_source"]}


def _trade_source(sheet):
    return {"source": _SHEETS[sheet][2]["trade_source"]}


def _note_bound(row):
    mark = row["mark"]
    if row["order"] == "later calendar year":
        return (
            mark - 1,
            f"The {mark} annotation is from a later calendar year, so the impression is no later than {mark - 1}.",
        )
    if row["order"] == "post-print, same year possible":
        return (
            mark,
            f"The {mark} annotation is post-print and by itself allows an impression in the same year.",
        )
    return (
        None,
        f"The {mark} annotation has no established sequence relative to printing, so it supplies no bound.",
    )


def _window(row, note_limit):
    lows = [year for year in (row["lower"], row["paper"]) if year is not None]
    highs = [
        year
        for year in (row["upper"], row["acquisition"], note_limit)
        if year is not None
    ]
    lower, upper = max(lows, default=None), min(highs, default=None)
    if lower is None and upper is None:
        return "No supported impression bounds."
    if lower is None:
        return f"By {upper}, but no supported starting bound."
    if upper is None:
        return f"From {lower}, but no supported ending bound."
    if lower > upper:
        return f"The lower bound {lower} exceeds the upper bound {upper}; the records conflict."
    return f"Supported impression interval: {lower}–{upper}, inclusive."


def _cases(rng, count):
    for sheet in rng.sample(tuple(_SHEETS), count):
        dossier, note, row = _SHEETS[sheet]
        limit, annotation_meaning = _note_bound(row)
        yield {
            "sheet": sheet,
            "dossier": dossier,
            "note": note,
            "window": _window(row, limit),
            "annotation_meaning": annotation_meaning,
            "paper": row["paper"] or "not established",
            "acquisition": row["acquisition"] or "not established",
        }


_SHEET = Parameter(("sheet", "map_ref"))
_DOSSIER = Parameter(("dossier", "exam_ref"))
_NOTE = Parameter(("note", "annotation_ref"))
_DATE_CHECK = (
    Call("imprint", sheet="{sheet}", save_as="trade"),
    Call("impression", dossier="{trade.dossier}", save_as="copy"),
    Call("annotation", note="{copy.note}"),
)
SIMULATIONS = {
    "imprint": (direct_case, _imprint),
    "impression": (direct_case, _impression),
    "annotation": (direct_case, _annotation),
    "plate": (direct_case, _plate),
    "trade_source": (direct_case, _trade_source),
}

SCHEMA = Schema(
    id="antique_map_imprint_date_range_inference",
    offer_all_tools=True,
    tools=(
        Tool(
            "imprint",
            ("imprint_address_years", "printer_address_window"),
            (
                "Read inclusive imprint-address bounds and linked impression dossier.",
                "Get years supported by the printer's address.",
            ),
            (_SHEET,),
        ),
        Tool(
            "impression",
            ("impression_evidence", "copy_date_dossier"),
            (
                "Read paper, acquisition, plate date, and annotation link.",
                "Get dated evidence filed for the physical impression.",
            ),
            (_DOSSIER,),
        ),
        Tool(
            "annotation",
            ("dated_pen_note", "annotation_chronology"),
            (
                "Read the annotation date and its sequence relative to printing.",
                "Get the pen note's year and established order.",
            ),
            (_NOTE,),
        ),
        Tool(
            "plate",
            ("engraving_register", "plate_date_evidence"),
            (
                "Read the plate's engraving date and its evidence.",
                "Get the engraving era recorded for the plate.",
            ),
            (_SHEET,),
        ),
        Tool(
            "trade_source",
            ("imprint_bounds_source", "address_year_citation"),
            (
                "Get the trade record cited for the imprint bounds.",
                "Read the citation for the address dating.",
            ),
            (_SHEET,),
        ),
    ),
    tasks=(
        Task(
            "interval",
            (
                (
                    User(
                        (
                            "For {sheet}, intersect the dated imprint and impression evidence, including the linked pen note. Distinguish the plate date.",
                            "Use the linked evidence to date the impression of {sheet}. Keep plate engraving separate and flag gaps or conflicts.",
                            "What's the defensible impression interval for {sheet}? Reconcile address, paper, accession and annotation without claiming a publication year.",
                        )
                    ),
                    *_DATE_CHECK,
                    Assistant(
                        (
                            "{window} {annotation_meaning} The associated plate was engraved in {copy.associated_plate_engraved}, "
                            "but it isn't authenticated as the plate used for this impression.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_bounds",
            (
                (
                    User(
                        (
                            "For {dossier}, just give the paper's earliest date and the acquisition limit.",
                            "What two bounds do paper and accession supply in {dossier}, without the address or pen note?",
                            "Read the paper and acquisition dating evidence in dossier {dossier}. Don't infer publication.",
                        )
                    ),
                    Call("impression", dossier="{dossier}"),
                    Assistant(
                        ("Paper not before: {paper}. Acquired by: {acquisition}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "annotation_limit",
            (
                (
                    User(
                        (
                            "Does note {note} limit the printing year of the impression? Use the observed order, not the plate date.",
                            "Read {note} and explain what its date can establish about when this copy was printed.",
                            "For inscription {note}, can we infer an upper bound on printing from its date and the sequence evidence?",
                        )
                    ),
                    Call("annotation", note="{note}"),
                    Assistant(("{annotation_meaning}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "engraving_only",
            (
                (
                    User(
                        (
                            "Look up when the plate for {sheet} was engraved and what supports that date.",
                            "Which record dates the engraved plate of {sheet}, and to what year? Don't date this pull.",
                            "I need the evidenced engraving year for {sheet}, not a publication or impression year.",
                        )
                    ),
                    Call("plate", sheet="{sheet}"),
                    Assistant(
                        (
                            "The {result.basis} dates the engraving to {result.engraving}; it does not date this pull.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "address_citation",
            (
                (
                    User(
                        (
                            "Which trade evidence is cited for {sheet}'s imprint address bounds?",
                            "Give the source of the address dating on {sheet}, not the year range.",
                            "Look up the citation behind {sheet}'s printer-address chronology.",
                        )
                    ),
                    Call("trade_source", sheet="{sheet}"),
                    Assistant(("The imprint bounds cite the {result.source}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_exact_year",
            (
                (
                    User(
                        (
                            "Put a publication year on {sheet} only if the linked address, impression, and pen evidence establish it.",
                            "Check the linked dating evidence for {sheet}; don't fill the publication-year field from an impression bound.",
                            "Would the linked evidence let us enter a definite publication year for {sheet}? Check the impression dossier and its note first.",
                        )
                    ),
                    *_DATE_CHECK,
                    Assistant(
                        (
                            "No publication year entered. {window} {annotation_meaning} These observations date the impression, not its publication.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
