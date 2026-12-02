"""Trace uncertain ledger digits against independent page sums without editing scans."""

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


def _ledgers():
    rng = Random(67183)
    folios = rng.sample(range(10000, 99999), 1200)
    links = [True, False] * 300
    rng.shuffle(links)
    for index, linked in enumerate(links):
        page, prior = map(str, folios[2 * index : 2 * index + 2])
        high = 100 * rng.randrange(1, 9)
        low = rng.randrange(10)
        digits = rng.choice(((1, 7), (3, 8), (4, 9), (5, 6)))
        readings = tuple(high + 10 * digit + low for digit in digits)
        carried = rng.choice(readings)
        previous_sum = carried if rng.randrange(4) else carried + (1 if low < 9 else -1)
        cuts = sorted(rng.sample(range(1, previous_sum), rng.randrange(2, 6)))
        amounts = tuple(
            right - left for left, right in zip((0, *cuts), (*cuts, previous_sum))
        )
        rows = tuple(rng.randrange(3, 98) for _ in range(rng.randrange(3, 8)))
        typed = rng.choice((*readings, carried + 10))
        book = rng.choice(("market rents", "ferry tolls", "water dues", "hall hire"))
        year = rng.randrange(1903, 1935)
        yield (
            page,
            (prior if linked else None, readings, typed, book, year),
            rows,
            prior,
            amounts,
        )


MARGINS, ENTRIES = {}, {}
for _page, _margin, _rows, _prior, _amounts in _ledgers():
    MARGINS[_page] = _margin
    ENTRIES[_page] = _rows
    ENTRIES[_prior] = _amounts


def _margin(page):
    prior, readings, *_ = MARGINS[page]
    return {
        "readings": "/".join(map(str, readings)),
        "preceding": prior or "not located",
    }


def _subtotal(page):
    rows = ENTRIES[page]
    return {"rows": len(rows), "subtotal": sum(rows)}


def _transcript(page):
    return {"typed_carry": MARGINS[page][2]}


def _compare(readings, subtotal):
    candidates = {int(reading) for reading in readings.split("/")}
    if int(subtotal) in candidates:
        return {"finding": f"{subtotal} is supported, but the ink remains uncertain"}
    return {"finding": "neither image reading matches the independent subtotal"}


def _catalog(page):
    *_, book, year = MARGINS[page]
    return {"ledger": book, "year": year, "units": "whole dollars"}


def _cases(linked=None):
    def cases(rng, count):
        pool = [
            page
            for page, row in MARGINS.items()
            if linked is None or (row[0] is not None) == linked
        ]
        for page in rng.sample(pool, count):
            yield {"page": page}

    return cases


PAGE = Parameter(("page", "folio_ref"))
MARGIN = Call("margin", page="{page}")
TRACE = User(
    (
        "Trace the opening carry on folio {page} against the linked prior page's own line subtotal. Leave the scan alone.",
        "Can the preceding page's line items settle the smudged carry on {page}? Report the evidence without editing the ledger.",
        "On {page}, compare the possible carry figures to the prior folio's independently summed entries, if that folio is located.",
    )
)

SCHEMA = Schema(
    "local_history_ledger_entry_carryforward",
    tools=(
        Tool(
            "margin",
            ("inspect_carry_ink", "read_opening_margin"),
            (
                "Read alternate carry digits and the preceding folio link.",
                "Inspect the original opening carry, including uncertain readings.",
            ),
            (PAGE,),
        ),
        Tool(
            "subtotal",
            ("sum_folio_entries", "column_line_subtotal"),
            (
                "Sum the transaction lines, excluding any carried balance.",
                "Add only the amounts entered on the requested folio.",
            ),
            (PAGE,),
        ),
        Tool(
            "transcript",
            ("read_typed_carry", "index_transcription"),
            (
                "Read the typed index's carry figure, not the original.",
                "Look up the transcribed opening balance.",
            ),
            (PAGE,),
        ),
        Tool(
            "compare",
            ("check_carry_candidates", "compare_ledger_figures"),
            (
                "Compare slash-separated image readings to an independent subtotal.",
                "Check which possible carry matches the prior line sum.",
            ),
            (
                Parameter(("readings", "candidates")),
                Parameter(("subtotal", "prior_sum")),
            ),
        ),
        Tool(
            "catalog",
            ("folio_catalog_details", "ledger_page_metadata"),
            (
                "Identify the ledger series, year and units.",
                "Read the archive catalog entry for a folio.",
            ),
            (PAGE,),
        ),
    ),
    tasks=(
        Task(
            "ink_only",
            (
                (
                    User(
                        (
                            "Which carry figures could the original margin of {page} say? Don't use the typescript.",
                            "Read the smudged carry on folio {page}; retain all plausible readings.",
                            "What are the possible opening figures in the image of {page}, without choosing a winner?",
                        )
                    ),
                    MARGIN,
                    Assistant(
                        (
                            "The original margin could read {result.readings}. Neither is certain from the image alone.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "own_lines_only",
            (
                (
                    User(
                        (
                            "Add just the entries on {page}; leave out the opening carry.",
                            "What's the fresh line-item subtotal of folio {page}, without the balance from before?",
                            "For {page}, count and sum only the booked transactions on this page.",
                        )
                    ),
                    Call("subtotal", page="{page}"),
                    Assistant(
                        (
                            "The {result.rows} entries sum to {result.subtotal}, excluding the carry.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "typed_only",
            (
                (
                    User(
                        (
                            "What did the typed index enter for the carry on {page}? Don't treat it as an image reading.",
                            "Give me the clerk's typed carry figure for folio {page}, uncorrected.",
                            "Pull the opening carry from the transcription of {page}, not from the handwritten margin.",
                        )
                    ),
                    Call("transcript", page="{page}"),
                    Assistant(
                        (
                            "The typed index gives {result.typed_carry}. That doesn't establish what the original says.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "carry_with_predecessor",
            (
                (
                    TRACE,
                    MARGIN,
                    Call("subtotal", save_as="prior", page="{result.preceding}"),
                    Call(
                        "compare",
                        save_as="checked",
                        readings="{result.readings}",
                        subtotal="{prior.subtotal}",
                    ),
                    Assistant(
                        (
                            "The margin could read {result.readings}. Folio {result.preceding} adds to {prior.subtotal}: {checked.finding}. The scan is unchanged.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "carry_without_predecessor",
            (
                (
                    TRACE,
                    MARGIN,
                    Assistant(
                        (
                            "The margin could read {result.readings}. The preceding folio is {result.preceding}, so I can't check the carry against its line items.",
                        )
                    ),
                ),
            ),
            _cases(False),
        ),
        Task(
            "catalog_only",
            (
                (
                    User(
                        (
                            "Which ledger and year does {page} belong to, and what units were used?",
                            "Read the archive description for {page}: series, year, accounting units.",
                            "Before reading amounts from {page}, identify its ledger, date and units from the catalog.",
                        )
                    ),
                    Call("catalog", page="{page}"),
                    Assistant(
                        (
                            "Folio {page} is from {result.ledger}, {result.year}. Amounts are in {result.units}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "margin": (direct_case, _margin),
    "subtotal": (direct_case, _subtotal),
    "transcript": (direct_case, _transcript),
    "compare": (direct_case, _compare),
    "catalog": (direct_case, _catalog),
}
