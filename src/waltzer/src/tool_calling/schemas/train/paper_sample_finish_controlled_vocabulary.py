"""Use the supplier's exact wording and its pinned finish vocabulary."""

from dataclasses import dataclass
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


_TERMS = (
    ("Velvet Matte", "matte"),
    ("Ice Gloss", "gloss"),
    ("Fine Linen", "linen"),
    ("Silk Touch", "satin"),
    ("Dry Felt", "felt"),
    ("Pearl Cast", "pearlescent"),
)


@dataclass(frozen=True)
class Sample:
    wording: str
    glossary: str
    receipt: str
    frozen: bool
    catalog_wording: str
    catalog_finish: str


def _records():
    rng = Random(81703)
    routes = [
        route
        for route in ("save", "frozen", "absent", "ambiguous", "agree", "drift")
        for _ in range(240)
    ]
    rng.shuffle(routes)
    ids = iter(rng.sample(range(0x10000, 0x100000), 3 * len(routes)))
    for route in routes:
        sample, glossary, receipt = (f"{next(ids):05X}" for _ in range(3))
        wording, finish = rng.choice(_TERMS)
        entries = dict(_TERMS)
        if route == "absent":
            wording = rng.choice(
                (wording.lower(), f"{wording} Plus", f"{wording} Special")
            )
        elif route == "ambiguous":
            entries[wording] = (
                f"{finish} / {rng.choice(tuple(code for _, code in _TERMS if code != finish))}"
            )
        catalog_wording, catalog_finish = wording, finish
        if route == "drift":
            if rng.choice((True, False)):
                catalog_wording = wording.lower()
            else:
                catalog_finish = rng.choice(
                    tuple(code for _, code in _TERMS if code != finish)
                )
        elif route in ("save", "absent", "ambiguous"):
            catalog_finish = "unassigned"
        yield (
            sample,
            Sample(
                wording,
                glossary,
                receipt,
                route == "frozen",
                catalog_wording,
                catalog_finish,
            ),
            entries,
        )


_SAMPLES = {}
_GLOSSARIES = {}
for _sample, _record, _entries in _records():
    _SAMPLES[_sample] = _record
    _GLOSSARIES[_record.glossary] = _entries
_RECEIPTS = {record.receipt: (sample, record) for sample, record in _SAMPLES.items()}


def _supplier(sample):
    record = _SAMPLES[sample]
    return {"wording": record.wording, "glossary": record.glossary}


def _lookup(glossary, wording):
    finish = _GLOSSARIES[glossary].get(wording)
    if finish is None:
        return {"status": "no exact entry", "terms": "none"}
    status = "ambiguous" if " / " in finish else "one exact entry"
    return {"status": status, "terms": finish}


def _exact_finish(lookup):
    return lookup["terms"] if lookup["status"] == "one exact entry" else None


def _catalog(sample):
    record = _SAMPLES[sample]
    return {"wording": record.catalog_wording, "finish": record.catalog_finish}


def _preview(sample, finish):
    record = _SAMPLES[sample]
    if _exact_finish(_lookup(record.glossary, record.wording)) != finish:
        return {"status": "unsupported finish"}
    if record.frozen:
        return {"status": "catalog entry frozen"}
    return {"status": "ready", "receipt": record.receipt}


def _apply(receipt):
    sample, record = _RECEIPTS[receipt]
    finish = _exact_finish(_lookup(record.glossary, record.wording))
    if record.frozen or finish is None:
        return {"status": "refused"}
    return {
        "status": "saved",
        "sample": sample,
        "wording": record.wording,
        "finish": finish,
    }


def _cases(rng, count, *, route=None):
    eligible = []
    for sample, record in _SAMPLES.items():
        lookup = _lookup(record.glossary, record.wording)
        finish = _exact_finish(lookup)
        matches = (record.catalog_wording, record.catalog_finish) == (
            record.wording,
            finish,
        )
        if not (
            route is None
            or route == "absent"
            and lookup["status"] == "no exact entry"
            or route == "ambiguous"
            and lookup["status"] == "ambiguous"
            or route == "frozen"
            and record.frozen
            or route == "save"
            and finish
            and not record.frozen
            and record.catalog_finish == "unassigned"
            or route == "agree"
            and matches
            or route == "drift"
            and finish
            and not matches
            and record.catalog_finish != "unassigned"
        ):
            continue
        eligible.append(
            {"sample": sample, "glossary": record.glossary, "wording": record.wording}
        )
    return rng.sample(eligible, count)


def _glossary_cases(rng, count):
    per_status, remainder = divmod(count, 3)
    cases = [
        case
        for index, route in enumerate(("agree", "absent", "ambiguous"))
        for case in _cases(rng, per_status + (index < remainder), route=route)
    ]
    rng.shuffle(cases)
    return cases


_SAMPLE = Parameter(("sample", "swatch_ref"))
_GLOSSARY = Parameter(("glossary", "vocab_ref"))
_WORDING = Parameter(("wording", "supplier_text"))
_SUPPLIER = Call("supplier", sample="{sample}", save_as="supplier")
_LOOKUP = Call(
    "lookup",
    glossary="{supplier.glossary}",
    wording="{supplier.wording}",
    save_as="match",
)
_CATALOG = Call("catalog", sample="{sample}", save_as="catalog")
_UPDATE = User(
    (
        "Keep the supplier wording for {sample} verbatim. Set the controlled finish only for one exact glossary match and a ready preview.",
        "For sample {sample}, store the original supplier phrase with its controlled finish if the glossary gives one exact match and preview clears it. Otherwise leave it alone.",
        "Map {sample}'s finish without changing the supplier's words. Don't save anything unless the exact documented match is unique and preview allows it.",
    )
)
_AUDIT = User(
    (
        "Check whether {sample}'s catalog kept the supplier wording intact and used the exact glossary finish. No edits.",
        "Audit both finish fields on {sample} against the supplier label and vocabulary. Just report any drift.",
        "Does the catalog for {sample} agree with the supplier phrase and its exact controlled term? Don't change either field.",
    )
)


def _update(route):
    steps = (_UPDATE, _SUPPLIER, _LOOKUP)
    if route == "absent":
        return (
            *steps,
            Assistant(
                ('Nothing saved: no exact glossary entry for "{supplier.wording}".',)
            ),
        )
    if route == "ambiguous":
        return (
            *steps,
            Assistant(
                (
                    'Nothing saved: "{supplier.wording}" has competing matches ({match.terms}).',
                )
            ),
        )
    steps += (
        Call("preview", sample="{sample}", finish="{match.terms}", save_as="preview"),
    )
    if route == "frozen":
        return (
            *steps,
            Assistant(
                (
                    "The exact match is {match.terms}, but preview reports a frozen entry. No change.",
                )
            ),
        )
    return (
        *steps,
        Call("apply", receipt="{preview.receipt}"),
        Assistant(
            (
                'Saved "{result.wording}" verbatim with controlled finish {result.finish}.',
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("supplier", _supplier),
        ("lookup", _lookup),
        ("catalog", _catalog),
        ("preview", _preview),
        ("apply", _apply),
    )
}

SCHEMA = Schema(
    id="paper_sample_finish_controlled_vocabulary",
    offer_all_tools=True,
    tools=(
        Tool(
            "supplier",
            ("read_supplier_finish", "finish_label_source"),
            (
                "Read the literal supplier finish and pinned glossary.",
                "Get unedited supplier wording and the vocabulary reference.",
            ),
            (_SAMPLE,),
        ),
        Tool(
            "lookup",
            ("exact_finish_lookup", "find_documented_finish"),
            (
                "Look up an exact phrase without normalization.",
                "Read exact-match status for wording in a finish glossary.",
            ),
            (_GLOSSARY, _WORDING),
        ),
        Tool(
            "catalog",
            ("read_catalog_finish", "stored_finish_fields"),
            (
                "Read saved supplier text and controlled finish.",
                "Get both catalog finish fields independently of the label.",
            ),
            (_SAMPLE,),
        ),
        Tool(
            "preview",
            ("preview_finish_mapping", "validate_finish_entry"),
            (
                "Preview the controlled term while preserving source wording.",
                "Check a finish change without saving the supplier phrase or term.",
            ),
            (_SAMPLE, Parameter(("finish", "controlled_term"))),
        ),
        Tool(
            "apply",
            ("apply_finish_mapping", "save_finish_preview"),
            (
                "Save an eligible mapping and its literal supplier wording.",
                "Commit the finish preview identified by its receipt.",
            ),
            (Parameter(("receipt", "preview_ref")),),
        ),
    ),
    tasks=(
        *(
            Task(route, (_update(route),), partial(_cases, route=route))
            for route in ("save", "frozen", "absent", "ambiguous")
        ),
        *(
            Task(
                route,
                ((_AUDIT, _CATALOG, _SUPPLIER, _LOOKUP, Assistant((reply,))),),
                partial(_cases, route=route),
            )
            for route, reply in (
                (
                    "agree",
                    'Both fields agree: "{supplier.wording}" verbatim and {match.terms} as the controlled finish.',
                ),
                (
                    "drift",
                    'Mismatch: stored "{catalog.wording}" / {catalog.finish}; sources say "{supplier.wording}" / {match.terms}.',
                ),
            )
        ),
        Task(
            "raw_label",
            (
                (
                    User(
                        (
                            "Copy the supplier's finish wording from {sample} exactly.",
                            "What's printed on the finish label for {sample}? No mapping.",
                            "Read the raw finish and pinned glossary on {sample}, not the saved entry.",
                        )
                    ),
                    _SUPPLIER,
                    Assistant(
                        (
                            'Supplier wording: "{supplier.wording}". Glossary: {supplier.glossary}.',
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog_fields",
            (
                (
                    User(
                        (
                            "Read the stored finish fields on {sample} without checking the supplier.",
                            "What finish wording and code are already saved for {sample}?",
                            "Pull the catalog finish entry for {sample}. Don't run a vocabulary lookup.",
                        )
                    ),
                    _CATALOG,
                    Assistant(
                        (
                            'Stored wording: "{catalog.wording}". Controlled finish: {catalog.finish}.',
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "glossary_entry",
            (
                (
                    User(
                        (
                            'Check glossary {glossary} for the exact phrase "{wording}".',
                            'Is "{wording}" an exact entry in {glossary}?',
                            'Return the documented finish for "{wording}" in glossary {glossary}. No approximate match.',
                        )
                    ),
                    Call("lookup", glossary="{glossary}", wording="{wording}"),
                    Assistant(
                        (
                            'For "{wording}": {result.status}. Documented terms: {result.terms}.',
                        )
                    ),
                ),
            ),
            _glossary_cases,
        ),
    ),
)
