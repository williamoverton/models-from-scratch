"""Preview a score link only after an exact qualified identifier join."""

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
    rng = Random(79251)
    for i, locator in enumerate(rng.sample(range(10000, 99999), 864)):
        number = str(rng.randrange(110, 980))
        ns, neighbor, absent = rng.sample(("folio", "parts", "concert", "print"), 3)
        a, b, c = (f"S{n}" for n in rng.sample(range(1000, 9000), 3))
        state = ("unique", "missing", "conflict")[i % 3]
        exact = {"unique": (a,), "missing": (), "conflict": (a, b)}[state]
        index = {ns: exact, neighbor: (c,)}
        audited = rng.choice((exact, (c,), (), (a, c)))
        yield f"I{locator}", (ns, number, index, audited, absent)


RECORDS = dict(_records())


def _source(ref):
    ns, number, _, _, _ = RECORDS[ref]
    return {"ns": ns, "id": number}


def _exact(ref, ns, identifier):
    _, number, index, _, _ = RECORDS[ref]
    matches = index.get(ns, ()) if identifier == number else ()
    return {"hits": "/".join(matches) or "none"}


def _numbers(ref, identifier):
    _, number, index, _, _ = RECORDS[ref]
    rows = [
        f"{ns}:{'/'.join(hits)}"
        for ns, hits in index.items()
        if hits and identifier == number
    ]
    return {"rows": ", ".join(rows) or "none"}


def _preview(ref, score):
    ns, _, index, _, _ = RECORDS[ref]
    eligible = index[ns] == (score,)
    return {"plan": f"Link to {score}" if eligible else "No eligible link"}


def _verify(ref, observed):
    _, _, _, audit, _ = RECORDS[ref]
    hits = "/".join(audit) or "none"
    return {
        "finding": f"Audit agrees: {hits}"
        if set(observed.split("/")) == set(hits.split("/"))
        else f"Audit disagrees: {hits} (map: {observed})"
    }


def _cases(rng, count, eligible=None):
    refs = [
        ref
        for ref, (ns, _, index, _, _) in RECORDS.items()
        if eligible is None or (len(index[ns]) == 1) == eligible
    ]
    for ref in rng.sample(refs, count):
        ns, identifier, index, _, absent = RECORDS[ref]
        yield {
            "ref": ref,
            "id": identifier,
            "ns": rng.choice((*index, absent)),
            "why": "no exact mapping"
            if not index[ns]
            else "conflicting exact mappings",
        }


def _eligible(rng, count):
    return _cases(rng, count, True)


def _blocked(rng, count):
    return _cases(rng, count, False)


REF = Parameter(("ref", "import_row"))
NS = Parameter(("ns", "namespace"))
ID = Parameter(("identifier", "source_id"))
SOURCE = Call("source", ref="{ref}", save_as="key")
JOIN = Call(
    "exact", ref="{ref}", ns="{key.ns}", identifier="{key.id}", save_as="mapped"
)
PREVIEW = User(
    (
        "Preview a link for {ref} only if its full source key maps uniquely.",
        "Can {ref} be linked in an import preview? Use its exact namespace and ID.",
        "Dry-run the link for {ref} if there is one exact match; otherwise tell me why not.",
    )
)

SCHEMA = Schema(
    id="sheet_music_import_identifier_namespace_collision",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_import_key", "source_key"),
            (
                "Read the staged row's namespace and ID.",
                "Get the score's original qualified key.",
            ),
            (REF,),
        ),
        Tool(
            "exact",
            ("lookup_qualified_id", "read_exact_map"),
            (
                "Find map hits for exactly one namespace and ID.",
                "Read matching targets without crossing namespaces.",
            ),
            (REF, NS, ID),
        ),
        Tool(
            "numbers",
            ("scan_same_number", "list_id_namespaces"),
            (
                "List mappings of an ID across namespaces.",
                "Find all same-number map rows.",
            ),
            (REF, ID),
        ),
        Tool(
            "preview",
            ("preview_score_link", "dry_run_link"),
            (
                "Show a proposed score link; never import.",
                "Preview linking the staged row to a unique target.",
            ),
            (REF, Parameter(("score", "target_score"))),
        ),
        Tool(
            "verify",
            ("verify_key_mapping", "compare_registry_copy"),
            (
                "Compare exact-map hits against the independent register.",
                "Check observed targets against the catalog audit copy.",
            ),
            (REF, Parameter(("observed", "map_hits"))),
        ),
    ),
    tasks=(
        Task(
            "preview_link",
            (
                (
                    PREVIEW,
                    SOURCE,
                    JOIN,
                    Call("preview", ref="{ref}", score="{mapped.hits}"),
                    Assistant(("Preview only: {result.plan}.",)),
                ),
            ),
            _eligible,
        ),
        Task(
            "withhold_preview",
            (
                (
                    PREVIEW,
                    SOURCE,
                    JOIN,
                    Assistant(
                        (
                            "No link preview for {key.ns}:{key.id}: {why} (hits: {mapped.hits}).",
                        )
                    ),
                ),
            ),
            _blocked,
        ),
        Task(
            "read_staged_key",
            (
                (
                    User(
                        (
                            "What namespace and ID came in on {ref}?",
                            "Read the source key on {ref} without matching it.",
                            "Show the original identifier pair for {ref}.",
                        )
                    ),
                    SOURCE,
                    Assistant(("Source key: {key.ns}:{key.id}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_explicit_key",
            (
                (
                    User(
                        (
                            "For {ref}, look up only {ns}:{id} in the map.",
                            "Which targets does {ref}'s map list for namespace {ns}, ID {id}?",
                            "Read the exact {ns}:{id} mapping in {ref}'s packet.",
                        )
                    ),
                    Call("exact", ref="{ref}", ns="{ns}", identifier="{id}"),
                    Assistant(("Exact hits for {ns}:{id}: {result.hits}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_namespaces",
            (
                (
                    User(
                        (
                            "For {ref}, list every namespace with number {id}.",
                            "Find cross-namespace rows for ID {id} in {ref}'s map.",
                            "Show all uses of {id} across the namespaces in {ref}'s packet.",
                        )
                    ),
                    Call("numbers", ref="{ref}", identifier="{id}"),
                    Assistant(("Same-number rows: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_mapping",
            (
                (
                    User(
                        (
                            "Check the source-key mapping for {ref} against the separate register.",
                            "Does the independent register agree with {ref}'s exact map hits?",
                            "Audit the mapped targets for {ref} using the register copy.",
                        )
                    ),
                    SOURCE,
                    JOIN,
                    Call("verify", ref="{ref}", observed="{mapped.hits}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("source", _source),
        ("exact", _exact),
        ("numbers", _numbers),
        ("preview", _preview),
        ("verify", _verify),
    )
}
