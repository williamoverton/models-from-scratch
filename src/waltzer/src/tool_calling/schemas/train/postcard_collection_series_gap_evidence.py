"""Distinguish numbering evidence from holdings and suffix indexing."""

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
    rng = Random(791606)
    for ref, tally in zip(
        rng.sample(range(1100, 9900), 640),
        rng.sample(range(1100, 9900), 640),
        strict=True,
    ):
        start = rng.randint(1, 14)
        end = start + rng.randint(4, 8)
        low, high = rng.choice(((start, end), (None, end), (start, None), (None, None)))
        inside = list(range(start + 1, end))
        seen = sorted({start, end, *rng.sample(inside, rng.randint(1, len(inside)))})
        number = rng.choice(seen)
        suffixes = rng.sample(("A", "B", "R", "X"), 2)
        confirmed = rng.choice((True, False))
        # Each source counts objects against its own records, not number labels.
        baseline = rng.randint(15, 36)
        count = baseline + rng.randint(-1, 1)
        shelf = baseline + rng.randint(-2, 2)
        yield (
            f"S{ref}",
            (
                start,
                end,
                low,
                high,
                seen,
                number,
                suffixes,
                confirmed,
                count,
                f"T{tally}",
                shelf,
            ),
        )


_SERIES = dict(_records())
_TALLIES = {row[9]: row[10] for row in _SERIES.values()}


def _guide(series):
    start, end, low, high, *_ = _SERIES[series]
    return {
        "window": f"{start}-{end}",
        "first": low or "undocumented",
        "last": high or "undocumented",
    }


def _gaps(series, window):
    start, end, _, _, seen, *_ = _SERIES[series]
    if window != f"{start}-{end}":
        return {"status": "window not attested"}
    absent = sorted(set(range(start, end + 1)).difference(seen))
    return {"gaps": ", ".join(map(str, absent)) or "none"}


def _suffix(series, number):
    row = _SERIES[series]
    if number != str(row[5]):
        return {"finding": "no suffix note for that number"}
    marks = "/".join(row[6])
    finding = (
        f"{marks}: separate variants confirmed"
        if row[7]
        else f"{marks}: suffix distinction unresolved"
    )
    return {"finding": finding}


def _accessions(series):
    row = _SERIES[series]
    return {"registered": row[8], "tally": row[9]}


def _shelf(tally):
    return {"counted": _TALLIES[tally]}


def _cases(rng, count):
    for ref in rng.sample(tuple(_SERIES), count):
        row = _SERIES[ref]
        yield {
            "series": ref,
            "number": str(row[5]),
            "tally": row[9],
            "match": "agree" if row[8] == row[10] else "differ",
        }


SERIES = Parameter(("series", "series_ref"))
TALLY = Parameter(("tally", "count_sheet"))
GUIDE = Call("guide", series="{series}", save_as="guide")
ACCESSIONS = Call("accessions", series="{series}", save_as="register")
SIMULATIONS = {
    "guide": (direct_case, _guide),
    "gaps": (direct_case, _gaps),
    "suffix": (direct_case, _suffix),
    "accessions": (direct_case, _accessions),
    "shelf": (direct_case, _shelf),
}
SCHEMA = Schema(
    id="postcard_collection_series_gap_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "guide",
            ("series_guide", "read_numbering_scope"),
            (
                "Read attested range and documented endpoints.",
                "Find the series window and known end numbers.",
            ),
            (SERIES,),
        ),
        Tool(
            "gaps",
            ("scan_series_gaps", "find_number_holes"),
            (
                "Find unrepresented numbers within an attested window.",
                "Scan a supported span for numbering gaps.",
            ),
            (SERIES, Parameter(("window", "attested_span"))),
        ),
        Tool(
            "suffix",
            ("read_suffix_note", "check_variant_marks"),
            (
                "Read variant evidence for one base number.",
                "Check if suffix marks identify distinct variants.",
            ),
            (SERIES, Parameter(("number", "base_number"))),
        ),
        Tool(
            "accessions",
            ("series_accessions", "read_holdings_register"),
            (
                "Read registered object count and tally reference.",
                "Find the accession total and shelf sheet ID.",
            ),
            (SERIES,),
        ),
        Tool(
            "shelf",
            ("read_shelf_tally", "shelf_object_count"),
            (
                "Read an independent shelf count by tally ID.",
                "Look up counted objects on a shelf sheet.",
            ),
            (TALLY,),
        ),
    ),
    tasks=(
        Task(
            "bounded_number_gaps",
            (
                (
                    User(
                        (
                            "Which numbers lack entries in the attested part of {series}? Don't call any cards lost.",
                            "Check numbering holes for {series} within documented coverage only, not missing objects.",
                            "Audit {series} for gaps, staying inside the supported span. No loss claims.",
                        )
                    ),
                    GUIDE,
                    Call("gaps", series="{series}", window="{guide.window}"),
                    Assistant(
                        (
                            "Number gaps in {guide.window}: {result.gaps}. Endpoints: {guide.first}/{guide.last}. This isn't evidence of lost cards.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "endpoint_evidence",
            (
                (
                    User(
                        (
                            "Does the guide establish the real first and last numbers for {series}? No gap scan.",
                            "Check the endpoint evidence for {series}; don't mistake the observed span for the full run.",
                            "What does the guide actually document about where {series} starts and ends?",
                        )
                    ),
                    GUIDE,
                    Assistant(
                        (
                            "Guide window: {guide.window}. Documented first/last: {guide.first}/{guide.last}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "suffix_not_number_gap",
            (
                (
                    User(
                        (
                            "Check the suffix evidence at number {number} in {series}, not the sequence around it.",
                            "Are suffixes at {series} number {number} documented as separate variants?",
                            "Read the variant note for {series} no. {number}; don't infer anything from the numbering.",
                        )
                    ),
                    Call("suffix", series="{series}", number="{number}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_object_counts",
            (
                (
                    User(
                        (
                            "Reconcile the registered count for {series} against its separate shelf tally.",
                            "For {series}, compare accession totals with the matching shelf sheet. No loss finding.",
                            "Cross-check how many objects {series} lists versus how many were counted.",
                        )
                    ),
                    ACCESSIONS,
                    Call("shelf", tally="{register.tally}"),
                    Assistant(
                        (
                            "Registered: {register.registered}; independently counted: {result.counted}. The totals {match} without establishing loss.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "shelf_sheet_only",
            (
                (
                    User(
                        (
                            "What's the object count on shelf sheet {tally}? Don't reconcile the register yet.",
                            "Read {tally} for its counted total only.",
                            "Give me the shelf count recorded on {tally}, with no inference about missing cards.",
                        )
                    ),
                    Call("shelf", tally="{tally}"),
                    Assistant(
                        ("Shelf sheet {tally} records {result.counted} objects.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
