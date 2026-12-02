"""Compute exact-key duplicate components and preview only compatible merges."""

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
    rng = Random(61593)
    for i, serial in enumerate(rng.sample(range(10000, 99999), 780)):
        a, b, c, d, other = rng.sample(tuple("ABCDEFGHJKMNPQRSTUVWXZ"), 5)
        topology = i % 3
        edges = (((a, b),), ((a, b), (b, c)), ((a, b), (a, c), (a, d)))[topology]
        members = (a, b, c, d)[: topology + 2]
        ns, neighbor = rng.sample(("plate", "accession", "work", "scan"), 2)
        ids = rng.sample(range(12, 98), len(edges))
        rows = {row: [] for row in sorted((a, b, c, d, other))}
        for (left, right), number in zip(edges, ids, strict=True):
            rows[left].append((ns, number))
            rows[right].append((ns, number))
        rows[other].append((neighbor, ids[0]))
        x, y, z = rng.sample(("first", "revision", "facsimile", "reprint"), 3)
        u, v = rng.sample(members, 2)
        provenance = {row: ("note", rng.choice((x, y, z))) for row in rows}
        conflict = (i // 3) % 2
        provenance.update(
            {
                u: ("signed", x),
                v: ("signed", y if conflict else x),
                other: ("signed", z),
            }
        )
        anchor = rng.choice(members)
        ledger = rng.choice(
            (
                members,
                (*members, other),
                tuple(row for row in members if row != v or row == anchor),
            )
        )
        yield (
            f"D{serial}",
            (rows, anchor, provenance, f"r{rng.randrange(2, 50)}", ledger),
        )


RECORDS = dict(_records())


def _key_rows(batch):
    rows, _, _, _, _ = RECORDS[batch]
    return {
        "rows": "; ".join(
            f"{row}={','.join(f'{ns}:{n}' for ns, n in keys) or '-'}"
            for row, keys in rows.items()
        )
    }


def _members(rows, anchor):
    group = {anchor}
    keys = set(rows[anchor])
    while True:
        added = {
            row
            for row, row_keys in rows.items()
            if row not in group and keys.intersection(row_keys)
        }
        if not added:
            return sorted(group)
        group.update(added)
        keys.update(key for row in added for key in rows[row])


def _component(batch, anchor):
    rows, _, _, _, _ = RECORDS[batch]
    return {"members": "/".join(_members(rows, anchor))}


def _claims(provenance, members):
    return {provenance[row][1] for row in members if provenance[row][0] == "signed"}


def _provenance(batch, members):
    _, _, claims, revision, _ = RECORDS[batch]
    listed = members.split("/")
    signed = _claims(claims, listed)
    return {
        "records": ", ".join(f"{row}:{'/'.join(claims[row])}" for row in listed),
        "review": revision,
        "conflict": "/".join(sorted(signed)) if len(signed) > 1 else "none",
    }


def _preview(batch, anchor, review):
    rows, _, provenance, revision, _ = RECORDS[batch]
    members = _members(rows, anchor)
    if review != revision or len(members) < 2 or len(_claims(provenance, members)) > 1:
        return {"plan": "No compatible merge"}
    return {"plan": f"Group {'/'.join(members)}"}


def _audit(batch, observed):
    _, _, _, _, ledger = RECORDS[batch]
    filed = "/".join(sorted(ledger))
    status = (
        "agrees"
        if set(observed.split("/")) == set(ledger)
        else f"differs from {observed}"
    )
    return {"finding": f"Filed {filed} {status}"}


def _cases(rng, count, compatible=None):
    refs = [
        ref
        for ref, (rows, anchor, claims, _, _) in RECORDS.items()
        if compatible is None
        or (len(_claims(claims, _members(rows, anchor))) == 1) == compatible
    ]
    for batch in rng.sample(refs, count):
        rows, anchor, _, _, _ = RECORDS[batch]
        yield {
            "batch": batch,
            "anchor": anchor,
            "row": rng.choice(tuple(rows)),
            "group": "/".join(_members(rows, anchor)),
        }


def _compatible(rng, count):
    return _cases(rng, count, True)


def _conflicting(rng, count):
    return _cases(rng, count, False)


BATCH = Parameter(("batch", "score_batch"))
ANCHOR = Parameter(("anchor", "seed_row"))
MEMBERS = Parameter(("members", "row_keys"))
COMPONENT = Call("component", batch="{batch}", anchor="{anchor}", save_as="linked")
CLAIMS = Call(
    "provenance", batch="{batch}", members="{linked.members}", save_as="proof"
)
MERGE = User(
    (
        "Preview merging {batch}'s duplicate group at {anchor} only if signed provenance agrees.",
        "For {batch}, start at row {anchor}. Dry-run a merge only without conflicting signed claims.",
        "Find the duplicates linked to {anchor} in {batch}; show a merge preview only if their signed claims don't conflict.",
    )
)

SCHEMA = Schema(
    id="sheet_music_import_batch_dedup_transitive_conflict",
    offer_all_tools=True,
    tools=(
        Tool(
            "keys",
            ("read_batch_keys", "list_qualified_keys"),
            (
                "Read exact namespace and ID pairs by score row.",
                "Show the batch's original duplicate keys.",
            ),
            (BATCH,),
        ),
        Tool(
            "component",
            ("find_duplicate_component", "walk_exact_links"),
            (
                "Find rows transitively joined by exact qualified keys.",
                "Read the full duplicate component at a seed row.",
            ),
            (BATCH, ANCHOR),
        ),
        Tool(
            "provenance",
            ("inspect_merge_claims", "read_row_provenance"),
            (
                "Check signed provenance within slash-separated rows.",
                "Read claims and advisory notes for the supplied row list.",
            ),
            (BATCH, MEMBERS),
        ),
        Tool(
            "preview",
            ("preview_duplicate_merge", "dry_run_merge"),
            (
                "Preview a compatible merge using its provenance review revision.",
                "Show a merge plan without importing.",
            ),
            (BATCH, ANCHOR, Parameter(("review", "claim_revision"))),
        ),
        Tool(
            "audit",
            ("verify_filed_component", "compare_batch_ledger"),
            (
                "Compare observed slash-separated rows with the independent review ledger.",
                "Check the computed group against the filed group for the batch's review seed.",
            ),
            (BATCH, Parameter(("observed", "member_keys"))),
        ),
    ),
    tasks=(
        Task(
            "preview_merge",
            (
                (
                    MERGE,
                    COMPONENT,
                    CLAIMS,
                    Call(
                        "preview",
                        batch="{batch}",
                        anchor="{anchor}",
                        review="{proof.review}",
                    ),
                    Assistant(("Preview only: {result.plan}.",)),
                ),
            ),
            _compatible,
        ),
        Task(
            "withhold_merge",
            (
                (
                    MERGE,
                    COMPONENT,
                    CLAIMS,
                    Assistant(
                        (
                            "No merge preview for {linked.members}: signed claims conflict ({proof.conflict}).",
                        )
                    ),
                ),
            ),
            _conflicting,
        ),
        Task(
            "read_keys",
            (
                (
                    User(
                        (
                            "Show the qualified key rows in {batch}.",
                            "List the original namespace and ID pairs in batch {batch}.",
                            "For {batch}, read the submitted keys without grouping rows.",
                        )
                    ),
                    Call("keys", batch="{batch}"),
                    Assistant(("Keys: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_component",
            (
                (
                    User(
                        (
                            "Which rows connect to {row} by exact keys in {batch}?",
                            "Trace the full duplicate group at {row} in batch {batch}.",
                            "In {batch}, find every row transitively linked to {row}; don't merge.",
                        )
                    ),
                    Call("component", batch="{batch}", anchor="{row}"),
                    Assistant(("Component: {result.members}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_provenance",
            (
                (
                    User(
                        (
                            "For rows {group} in {batch}, show signed claims and any notes.",
                            "Inspect provenance for these exact {batch} rows: {group}.",
                            "Do signed claims conflict within {group} in {batch}? List the records, no merge.",
                        )
                    ),
                    Call(
                        "provenance",
                        batch="{batch}",
                        members="{group}",
                        save_as="proof",
                    ),
                    Assistant(("{proof.records}. Signed conflict: {proof.conflict}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_group",
            (
                (
                    User(
                        (
                            "I computed {group} for {batch}'s review seed. Does the filed group agree?",
                            "Verify the review seed's group for {batch} against the ledger; observed rows: {group}.",
                            "Compare the independent filed component for {batch} with my computed group {group}.",
                        )
                    ),
                    Call("audit", batch="{batch}", observed="{group}"),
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
        ("keys", _key_rows),
        ("component", _component),
        ("provenance", _provenance),
        ("preview", _preview),
        ("audit", _audit),
    )
}
