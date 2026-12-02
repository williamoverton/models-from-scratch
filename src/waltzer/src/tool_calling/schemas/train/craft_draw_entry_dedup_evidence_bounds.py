"""Bound distinct entrants in fictional free craft-event paperwork without merging records."""

from itertools import combinations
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
    rng = Random(431702)
    codes = iter(rng.sample(range(1000, 10000), 1200))
    for _ in range(400):
        ledger, file, posted = (str(next(codes)) for _ in range(3))
        rows = tuple(rng.sample(tuple("ABCDEFGH"), rng.randint(4, 5)))
        pairs = list(combinations(rows, 2))
        rng.shuffle(pairs)
        copies = tuple(pairs[: rng.randint(0, 3)])
        distinct = (
            tuple(rng.sample(pairs, rng.randint(1, 5)))
            if rng.randrange(7) == 0
            else tuple(pairs[len(copies) : len(copies) + rng.randint(1, 5)])
        )
        hints = tuple(
            pair
            for pair in rng.sample(pairs, 3)
            if pair not in copies and pair not in distinct
        )
        posted_count = rng.randint(1, len(rows))
        yield ledger, file, posted, rows, copies, distinct, hints, posted_count


_LEDGERS = {}
_EVIDENCE = {}
_POSTED = {}
for _ledger, _file, _posted, _rows, _copies, _distinct, _hints, _number in _fixtures():
    _LEDGERS[_ledger] = _rows, _file, _posted
    _EVIDENCE[_file] = _ledger, _copies, _distinct, _hints
    _POSTED[_posted] = _file, _number


def _partitions(size):
    if size == 0:
        yield ()
        return
    # Canonical group numbering: reuse a group or open the next one.
    for prefix in _partitions(size - 1):
        for group in range(max(prefix, default=-1) + 2):
            yield (*prefix, group)


def _consistent(file):
    ledger, copies, distinct, _ = _EVIDENCE[file]
    rows = _LEDGERS[ledger][0]
    index = {row: i for i, row in enumerate(rows)}
    equal = [(index[a], index[b]) for a, b in copies]
    unequal = [(index[a], index[b]) for a, b in distinct]
    partitions = [
        p
        for p in _partitions(len(rows))
        if all(p[a] == p[b] for a, b in equal) and all(p[a] != p[b] for a, b in unequal)
    ]
    return index, partitions


def _ledger(ledger):
    rows, file, posted = _LEDGERS[ledger]
    return {"rows": ", ".join(rows), "file": file, "posted": posted}


def _pairs_text(pairs):
    return ", ".join(f"{a}/{b}" for a, b in pairs) or "none"


def _evidence(file):
    _, copies, distinct, hints = _EVIDENCE[file]
    return {
        "signed_copies": _pairs_text(copies),
        "verified_distinct": _pairs_text(distinct),
        "lookalikes_only": _pairs_text(hints),
    }


def _limits(partitions):
    counts = {max(p) + 1 for p in partitions}
    return (min(counts), max(counts)) if counts else None


def _bounds(file):
    limits = _limits(_consistent(file)[1])
    if limits is None:
        return "Firm documents conflict; there are no consistent bounds."
    lower, upper = limits
    if lower == upper:
        return f"Exactly {lower} distinct entrants under the firm evidence."
    return f"Between {lower} and {upper} distinct entrants under the firm evidence."


def _pair(file, row_a, row_b):
    index, partitions = _consistent(file)
    if not partitions:
        return "Firm documents conflict; no identity inference is valid."
    outcomes = {p[index[row_a]] == p[index[row_b]] for p in partitions}
    if outcomes == {True}:
        return "Every consistent grouping puts these rows together."
    if outcomes == {False}:
        return "Every consistent grouping keeps these rows separate."
    return "Both same-person and different-person groupings fit; do not merge."


def _check(posted):
    file, tally = _POSTED[posted]
    limits = _limits(_consistent(file)[1])
    if limits is None:
        return {
            "tally": tally,
            "finding": "firm documents conflict; the count cannot be checked",
        }
    lower, upper = limits
    if not lower <= tally <= upper:
        finding = "outside the defensible range"
    elif lower == upper:
        finding = "matches the exact count implied by the documents"
    else:
        finding = "within range but not established as exact"
    return {"tally": tally, "finding": f"{finding} (document bounds {lower}–{upper})"}


def _cases(rng, count):
    for ledger in rng.sample(tuple(_LEDGERS), count):
        rows, file, posted = _LEDGERS[ledger]
        row_a, row_b = rng.sample(rows, 2)
        yield {
            "ledger": ledger,
            "file": file,
            "posted": posted,
            "row_a": row_a,
            "row_b": row_b,
        }


LEDGER = Parameter(("ledger", "row_book"))
FILE = Parameter(("file", "evidence_ref"))
POSTED = Parameter(("posted", "notice_ref"))
READ = Call("ledger", ledger="{ledger}", save_as="book")

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("ledger", _ledger),
        ("evidence", _evidence),
        ("bounds", _bounds),
        ("pair", _pair),
        ("check", _check),
    )
}
SCHEMA = Schema(
    "craft_draw_entry_dedup_evidence_bounds",
    (
        Tool(
            "ledger",
            ("list_free_event_rows", "read_entry_ledger"),
            (
                "Read row labels and linked documents without deduplicating.",
                "Show raw rows and evidence refs.",
            ),
            (LEDGER,),
        ),
        Tool(
            "evidence",
            ("read_identity_evidence", "inspect_dedup_documents"),
            (
                "Read signed-copy links, firm differences, and weak lookalike notes.",
                "Show the exact documents' pair claims and hints.",
            ),
            (FILE,),
        ),
        Tool(
            "bounds",
            ("bound_distinct_entrants", "compute_document_count_range"),
            (
                "Find distinct-person count limits consistent with all firm links and differences.",
                "Compute the minimum and maximum without resolving weak matches.",
            ),
            (FILE,),
        ),
        Tool(
            "pair",
            ("check_pair_certainty", "assess_entry_pair"),
            (
                "Test whether two rows must agree, must differ, or are unresolved.",
                "Use firm documents to assess one row pair without merging.",
            ),
            (FILE, Parameter(("row_a", "left_row")), Parameter(("row_b", "right_row"))),
        ),
        Tool(
            "check",
            ("audit_posted_tally", "check_entrant_notice_count"),
            (
                "Compare a posted count with independent identity evidence limits.",
                "Check the notice against the linked documentary range.",
            ),
            (POSTED,),
        ),
    ),
    (
        Task(
            "inspect_ledger_before_merge",
            (
                (
                    User(
                        (
                            "Someone says ledger {ledger} has lookalikes. We have no row pair or proof yet; what raw row labels should I inspect?",
                            "Read the raw row labels in free fair ledger {ledger}. Don't combine anything on the rumor of duplicates.",
                            "For ledger {ledger}, list what rows are present as written. No pair has been confirmed, so leave the records alone.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "Rows: {book.rows}. The linked evidence is {book.file}; no rows were merged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exact_evidence",
            (
                (
                    User(
                        (
                            "In identity file {file}, which row links are signed copies, which are verified distinct, and which are just lookalikes?",
                            "Read file {file} for the free event. Separate documented sameness and differences from resemblance notes; don't count people yet.",
                            "What exact pair evidence is written in {file}? Give me firm same and different pairs and weak hints separately.",
                        )
                    ),
                    Call("evidence", file="{file}"),
                    Assistant(
                        (
                            "Signed copies: {result.signed_copies}. Verified distinct: {result.verified_distinct}. Lookalikes only: {result.lookalikes_only}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compute_range",
            (
                (
                    User(
                        (
                            "Using the exact evidence linked to free event ledger {ledger}, what's the defensible range of distinct entrants? Don't merge anyone.",
                            "For ledger {ledger}, work out the fewest and most distinct people supported by the filed identity evidence, or flag a contradiction.",
                            "How tightly can we bound the unique entrant count for {ledger}? Take signed links and verified differences, not lookalike hints.",
                        )
                    ),
                    READ,
                    Call("bounds", file="{book.file}"),
                    Assistant(("{result} No records changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "assess_two_rows",
            (
                (
                    User(
                        (
                            "Given evidence {file}, must rows {row_a} and {row_b} belong together, stay apart, or could it go either way? Don't change them.",
                            "Check the identity evidence for {row_a} and {row_b} in {file}. Is their relationship settled without guessing?",
                            "For {row_a} and {row_b}, tell me what file {file} proves about their identity. Leave both rows intact.",
                        )
                    ),
                    Call("pair", file="{file}", row_a="{row_a}", row_b="{row_b}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_public_count",
            (
                (
                    User(
                        (
                            "Does notice {posted}'s distinct entrant count hold up against the separate identity documents? Distinguish compatible from proven.",
                            "Audit the free-event headcount in notice {posted} against its linked records; don't take the notice's number as evidence.",
                            "Recheck posted tally {posted}. Is its count impossible, merely compatible, or exactly supported by the documents?",
                        )
                    ),
                    Call("check", posted="{posted}"),
                    Assistant(("Posted count {result.tally}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
