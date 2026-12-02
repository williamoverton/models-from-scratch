"""Keep an established omission count separate from its target attribution."""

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


def _fixtures():
    rng = Random(70831)
    refs = iter(rng.sample(range(10000, 100000), 8400))
    for _ in range(2800):
        entry, folio, tally = (str(next(refs)) for _ in range(3))
        count = rng.randint(1, 3)
        labels = rng.sample(range(12, 95), count * 2)
        target = "+".join(map(str, sorted(labels[:count])))
        alternate = "+".join(map(str, sorted(labels[count:])))
        statement = dict(omitted=str(count), folio=folio)
        crossref = rng.choice(("exact", "exact", "ambiguous", "unknown"))
        if crossref == "exact":
            ledger = dict(scope="exact", target=target, tally=tally)
        elif crossref == "ambiguous":
            ledger = dict(scope="ambiguous", candidates=f"{target} or {alternate}")
        else:
            ledger = dict(scope="unknown")
        tally_row = dict(removed=rng.choice((target, target, alternate, "illegible")))
        index = dict(omitted=str(count), attribution="not filed")
        yield entry, folio, tally, statement, ledger, tally_row, index


_STATEMENTS, _LEDGERS, _TALLIES, _INDEX = {}, {}, {}, {}
for _entry, _folio, _tally, _statement, _ledger, _tally_row, _index_row in _fixtures():
    _STATEMENTS[_entry], _LEDGERS[_folio] = _statement, _ledger
    _TALLIES[_tally], _INDEX[_entry] = _tally_row, _index_row


def _statement(entry):
    return _STATEMENTS[entry]


def _ledger(folio):
    return _LEDGERS[folio]


def _tally(tally):
    return _TALLIES[tally]


def _index(entry):
    return _INDEX[entry]


def _file(entry, tally, target):
    statement = _STATEMENTS[entry]
    ledger = _LEDGERS[statement["folio"]]
    if ledger["scope"] != "exact" or (target, tally) != (
        ledger["target"],
        ledger["tally"],
    ):
        return {"status": "not filed: no exact ledger attribution"}
    if target != _TALLIES[tally]["removed"] or len(target.split("+")) != int(
        statement["omitted"]
    ):
        return {"status": "not filed: tally or count disagrees"}
    return {"status": "exact attribution filed; count unchanged"}


def _cases(rng, count, *, outcome=None):
    candidates = []
    for entry, folio, tally, _, ledger, tally_row, _ in _fixtures():
        branch = ledger["scope"]
        if branch == "exact" and ledger["target"] != tally_row["removed"]:
            branch = "conflict"
        if outcome is None or outcome == branch:
            candidates.append(dict(entry=entry, folio=folio, tally=tally))
    return rng.sample(candidates, count)


ENTRY = Parameter(("entry", "reprint_ref"))
FOLIO = Parameter(("folio", "ledger_leaf"))
TALLY = Parameter(("tally", "removal_sheet_ref"))
CHANGE = User(
    (
        "For reprint {entry}, keep the stated omission count. File the omitted installment IDs only if the ledger names them exactly and a separate removal tally agrees.",
        "Check {entry} for exact omission attribution. Don't change how many were omitted, and only file IDs when the ledger and tally confirm the same set.",
        "On {entry}, preserve the published number of omissions even if we can't identify them. Add target IDs only with matching ledger and tally evidence.",
    )
)
STATEMENT = Call("statement", entry="{entry}", save_as="statement")
LEDGER = Call("ledger", folio="{statement.folio}", save_as="ledger")
TALLY_READ = Call("tally", tally="{ledger.tally}", save_as="sheet")
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("statement", _statement),
        ("ledger", _ledger),
        ("tally", _tally),
        ("index", _index),
        ("file", _file),
    )
}
SCHEMA = Schema(
    id="comic_reprint_editorial_omission_statement_scope",
    tools=(
        Tool(
            "statement",
            ("read_omission_statement", "get_printed_omission_count"),
            (
                "Read the published omission count and ledger pointer",
                "Get the editor's printed quantity, not inferred identities",
            ),
            (ENTRY,),
        ),
        Tool(
            "ledger",
            ("read_omission_ledger", "get_omission_crossref"),
            (
                "Look up whether the folio names exact or possible omitted installments",
                "Read target scope and any corroboration pointer in a ledger leaf",
            ),
            (FOLIO,),
        ),
        Tool(
            "tally",
            ("inspect_removal_tally", "read_pull_sheet"),
            (
                "Read the installment IDs on the independent removal tally",
                "Inspect which installments the pull sheet marks removed",
            ),
            (TALLY,),
        ),
        Tool(
            "index",
            ("read_omission_index", "get_stored_omission_fields"),
            (
                "Read the filed count and attribution without changing them",
                "Show the index's stored quantity and target fields",
            ),
            (ENTRY,),
        ),
        Tool(
            "file",
            ("file_omission_targets", "record_exact_omission_ids"),
            (
                "File a corroborated installment ID set without editing the count",
                "Record verified omitted IDs separately from the established count",
            ),
            (ENTRY, TALLY, Parameter(("target", "installment_ids"))),
        ),
    ),
    tasks=(
        Task(
            "file_exact_omission",
            (
                (
                    CHANGE,
                    STATEMENT,
                    LEDGER,
                    TALLY_READ,
                    Call(
                        "file",
                        entry="{entry}",
                        tally="{ledger.tally}",
                        target="{sheet.removed}",
                    ),
                    Assistant(
                        (
                            "{statement.omitted} omitted; IDs {sheet.removed}. {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="exact"),
        ),
        Task(
            "retain_count_with_conflicting_tally",
            (
                (
                    CHANGE,
                    STATEMENT,
                    LEDGER,
                    TALLY_READ,
                    Assistant(
                        (
                            "The statement says {statement.omitted} omitted. Ledger IDs: {ledger.target}; tally: {sheet.removed}. I didn't file IDs.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflict"),
        ),
        Task(
            "retain_count_with_ambiguous_target",
            (
                (
                    CHANGE,
                    STATEMENT,
                    LEDGER,
                    Assistant(
                        (
                            "{statement.omitted} omitted, but the folio says {ledger.candidates}. Count retained, no IDs filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="ambiguous"),
        ),
        Task(
            "retain_count_with_unknown_target",
            (
                (
                    CHANGE,
                    STATEMENT,
                    LEDGER,
                    Assistant(
                        (
                            "The printed count is {statement.omitted}; the folio doesn't identify any target. No attribution filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="unknown"),
        ),
        Task(
            "read_target_crossref",
            (
                (
                    User(
                        (
                            "What does folio {folio} say about the target of the omissions? Just report its scope.",
                            "Check the ledger leaf {folio} for whether the omitted installments are identified. Don't file anything.",
                            "Read the omission cross-reference at folio {folio}; is its target exact, ambiguous, or unknown?",
                        )
                    ),
                    Call("ledger", folio="{folio}"),
                    Assistant(("The folio's target scope is {result.scope}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "transcribe_removal_tally",
            (
                (
                    User(
                        (
                            "Which installment IDs are visible on removal sheet {tally}? Read it directly.",
                            "Transcribe pull sheet {tally} without reconciling it with the ledger.",
                            "Look at independent tally {tally}. What IDs does it mark removed? No filing.",
                        )
                    ),
                    Call("tally", tally="{tally}"),
                    Assistant(("Removal tally: {result.removed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_stored_omission_fields",
            (
                (
                    User(
                        (
                            "Show the number and targets currently filed on reprint index entry {entry}.",
                            "For {entry}, read the existing omission fields as stored, not the source evidence.",
                            "What does the index currently have for omission count and attribution on {entry}?",
                        )
                    ),
                    Call("index", entry="{entry}"),
                    Assistant(
                        ("Count: {result.omitted}; attribution: {result.attribution}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
