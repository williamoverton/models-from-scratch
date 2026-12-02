"""Compare exhibition, compilation, and printing dates as distinct fields."""

from datetime import date, timedelta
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


DATE_FIELDS = ("exhibition", "compiled", "printed")


def _fixtures():
    rng = Random(99654)
    kinds = ("match", *DATE_FIELDS, "several", "incomplete")
    pool_size = 192
    refs = iter(rng.sample(range(1000, 10000), len(kinds) * pool_size * 4))
    entries, sources, notes, pools = {}, {}, {}, {}
    for kind in kinds:
        pool = pools[kind] = []
        for _ in range(pool_size):
            brochure, dossier, pair, twin = (f"{p}{next(refs)}" for p in "BDKB")
            opening = date(2018, 1, 1) + timedelta(days=rng.randrange(2800))
            closing = opening + timedelta(days=rng.randrange(15, 75))
            compiled = opening - timedelta(days=rng.randrange(15, 90))
            printed = compiled + timedelta(days=rng.randrange(1, 14))
            recorded = {
                "exhibition": f"{opening} to {closing}",
                "compiled": str(compiled),
                "printed": str(printed),
            }
            variants = {
                "exhibition": f"{opening} to {closing + timedelta(days=7)}",
                "compiled": str(compiled + timedelta(days=1)),
                "printed": str(printed + timedelta(days=3)),
            }
            observed = recorded.copy()
            if kind in DATE_FIELDS:
                observed[kind] = variants[kind]
            if kind == "several":
                for field in rng.sample(DATE_FIELDS, 2):
                    observed[field] = variants[field]
            if kind == "incomplete":
                del observed[rng.choice(DATE_FIELDS)]
                field = rng.choice(tuple(observed))
                observed[field] = variants[field]
            entries[brochure] = {"dossier": dossier, **recorded}
            entries[twin] = {"dossier": dossier, **observed}
            sources[dossier] = observed
            notes[pair] = (brochure, twin)
            pool.append(
                {
                    "brochure": brochure,
                    "dossier": dossier,
                    "pair": pair,
                    "field": rng.choice(DATE_FIELDS),
                }
            )
    return entries, sources, notes, pools


ENTRIES, SOURCES, PAIRS, POOLS = _fixtures()


def _catalog(brochure):
    return ENTRIES[brochure]


def _dossier(dossier):
    return SOURCES[dossier]


def _compare(record, observed):
    changed = [
        field
        for field in DATE_FIELDS
        if field in record and field in observed and record[field] != observed[field]
    ]
    missing = [
        field for field in DATE_FIELDS if field not in record or field not in observed
    ]
    return changed, missing


def _correct(brochure, dossier):
    record = _catalog(brochure)
    if record["dossier"] != dossier:
        return {"status": "wrong dossier"}
    changed, missing = _compare(record, _dossier(dossier))
    if missing or not changed:
        return {"status": "unchanged"}
    return {"status": "corrected", "fields": ", ".join(changed)}


def _pair(pair):
    first, second = PAIRS[pair]
    return {"first": first, "second": second}


def _field(dossier, field):
    return {"value": SOURCES[dossier].get(field, "unavailable")}


def _cases(rng, count, *, kinds=tuple(POOLS)):
    pool = tuple(case for kind in kinds for case in POOLS[kind])
    for case in rng.sample(pool, count):
        recorded = _catalog(case["brochure"])
        observed = _dossier(case["dossier"])
        changed, missing = _compare(recorded, observed)
        yield {
            **case,
            "changed_fields": ", ".join(changed),
            "missing_fields": ", ".join(missing),
        }


def _pair_cases(rng, count):
    for case in _cases(rng, count):
        pair = _pair(case["pair"])
        changed, missing = _compare(_catalog(pair["first"]), _catalog(pair["second"]))
        yield {
            **case,
            "pair_changed": ", ".join(changed) or "none",
            "pair_missing": ", ".join(missing) or "none",
        }


AUDIT = User(
    (
        "Check {brochure}'s exhibition, compilation and printing dates against its source dossier. Correct discrepancies only if all three can be verified.",
        "Reconcile the three date fields for {brochure} with their source records. Update only with complete evidence.",
        "Review the exhibition coverage, editorial completion and press dates on {brochure}. Fix mismatches only with a complete comparison.",
    )
)
READ = Call("catalog", brochure="{brochure}", save_as="entry")
SOURCE = Call("dossier", dossier="{entry.dossier}", save_as="evidence")


def _audit(name, kinds, reply, *, correct=False):
    calls = (READ, SOURCE)
    if correct:
        calls += (
            Call(
                "correct",
                brochure="{brochure}",
                dossier="{entry.dossier}",
                save_as="receipt",
            ),
        )
    return Task(
        name, ((AUDIT, *calls, Assistant((reply,))),), partial(_cases, kinds=kinds)
    )


BROCHURE = Parameter(("brochure", "catalog_ref"))
DOSSIER = Parameter(("dossier", "evidence_ref"))
FIELD = Parameter(("field", "date_kind"))
SCHEMA = Schema(
    id="exhibition_brochure_edition_date_field_semantics",
    tools=(
        Tool(
            "catalog",
            ("read_brochure_dates", "catalog_date_fields"),
            (
                "Read catalog date fields and their dossier link.",
                "Get the current brochure date metadata.",
            ),
            (BROCHURE,),
        ),
        Tool(
            "dossier",
            ("read_source_dossier", "inspect_date_evidence"),
            (
                "Read venue coverage, editor completion and press dates from source records.",
                "Get the dossier's attested date fields.",
            ),
            (DOSSIER,),
        ),
        Tool(
            "correct",
            ("correct_catalog_dates", "apply_date_reconciliation"),
            (
                "Correct date discrepancies using a complete linked dossier.",
                "Apply verified corrections to the brochure's date fields.",
            ),
            (BROCHURE, DOSSIER),
        ),
        Tool(
            "pair",
            ("edition_pair_members", "read_comparison_pair"),
            (
                "Find the two catalog entries assigned to a comparison pair.",
                "Resolve a comparison key to its brochure records.",
            ),
            (Parameter(("pair", "comparison_ref")),),
        ),
        Tool(
            "field",
            ("read_one_source_date", "lookup_dossier_date"),
            (
                "Retrieve only the requested date field from a dossier.",
                "Look up one source date: exhibition, compiled or printed.",
            ),
            (DOSSIER, FIELD),
        ),
    ),
    tasks=(
        _audit(
            "match",
            ("match",),
            "All three dates agree with the dossier. Nothing changed.",
        ),
        _audit(
            "one_difference",
            DATE_FIELDS,
            "Corrected only the {receipt.fields} field.",
            correct=True,
        ),
        _audit(
            "several_differences",
            ("several",),
            "Corrected these fields: {receipt.fields}.",
            correct=True,
        ),
        _audit(
            "incomplete",
            ("incomplete",),
            "Different: {changed_fields}. Unverified: {missing_fields}. I left the catalog unchanged.",
        ),
        Task(
            "catalog_only",
            (
                (
                    User(
                        (
                            "Read the current catalog dates on {brochure}; no corrections.",
                            "What exhibition, compilation and printing dates are listed for {brochure}?",
                            "Show the dates as cataloged for {brochure}, not the source file.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "Exhibition: {entry.exhibition}; compiled: {entry.compiled}; printed: {entry.printed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "field_only",
            (
                (
                    User(
                        (
                            "I only need the {field} date from dossier {dossier}.",
                            "Look up {field} in {dossier}; skip the other dates.",
                            "What does source dossier {dossier} say for the {field} field?",
                        )
                    ),
                    Call("field", dossier="{dossier}", field="{field}"),
                    Assistant(("{field}: {result.value}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_only",
            (
                (
                    User(
                        (
                            "Read all source date fields from {dossier}, without changing the catalog.",
                            "Show the complete date evidence in dossier {dossier}.",
                            "Get date attestations from {dossier}, not the current catalog dates.",
                        )
                    ),
                    Call("dossier", dossier="{dossier}"),
                    Assistant(("Source dates: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_pair",
            (
                (
                    User(
                        (
                            "Compare catalog dates for the two editions in {pair}. List differences by field; don't edit either.",
                            "For {pair}, find which cataloged date fields distinguish its copies. Read only.",
                            "Compare the two catalog entries assigned to {pair}, checking coverage, compilation and print separately.",
                        )
                    ),
                    Call("pair", pair="{pair}", save_as="members"),
                    Call("catalog", brochure="{members.first}", save_as="first"),
                    Call("catalog", brochure="{members.second}", save_as="second"),
                    Assistant(
                        (
                            "Different catalog fields: {pair_changed}. Unavailable for comparison: {pair_missing}.",
                        )
                    ),
                ),
            ),
            _pair_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("catalog", _catalog),
        ("dossier", _dossier),
        ("correct", _correct),
        ("pair", _pair),
        ("field", _field),
    )
}
