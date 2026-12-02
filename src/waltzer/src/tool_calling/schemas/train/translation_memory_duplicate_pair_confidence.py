"""Count independent provenance roots, not copies of a translated pair."""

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


PAIRS = (
    ("Check the seal", "Vérifiez le joint", "Vérifiez le sceau"),
    ("Open the file", "Ouvrez le fichier", "Ouvrez le dossier"),
    ("Cut the branch", "Coupez la branche", "Supprimez la branche"),
    ("Clear the queue", "Videz la file", "Effacez la liste d’attente"),
    ("Reset the counter", "Réinitialisez le compteur", "Remettez le compteur à zéro"),
    ("Save the layout", "Enregistrez la disposition", "Sauvegardez la mise en page"),
)
STATES = ("agrees", "disagrees", "unfiled", "tied", "weak")


def _fixtures():
    rng = Random(49127)
    records = {}
    states = list(STATES) * 240
    rng.shuffle(states)
    for key, state in zip(rng.sample(range(10000, 99999), len(states)), states):
        source, first, second = rng.choice(PAIRS)
        if rng.randrange(2):
            first, second = second, first
        a, b = rng.sample("ABCDEFGHJK", 2)
        if state == "tied":
            left_count = right_count = rng.randint(2, 3)
        elif state == "weak":
            left_count, right_count = 1, 0
        else:
            left_count = rng.randint(2, 4)
            right_count = rng.randint(0, left_count - 1)
        roots = rng.sample("abcdefghjkmnpq", left_count + right_count + 1)
        left = set(roots[:left_count])
        right = roots[left_count : left_count + right_count]
        rows = [(a, root) for root in roots[:left_count]]
        rows += [(a, rng.choice(roots[:left_count])) for _ in range(rng.randint(1, 3))]
        rows += [(b, root) for root in right]
        rows += [
            (b, rng.choice(right) if right else None) for _ in range(rng.randint(2, 6))
        ]
        if rng.randrange(2):
            rows.append((a, None))
        rng.shuffle(rows)
        manifest = {b: set(right)} if right else {}
        if state == "agrees":
            manifest[a] = left
        elif state == "disagrees":
            manifest[a] = (left - {rng.choice(sorted(left))}) | {roots[-1]}
        records[str(key)] = (source, {a: first, b: second}, rows, manifest)
    return records


RECORDS = _fixtures()


def _group(bundle):
    source, targets, rows, _ = RECORDS[bundle]
    groups = {pair: [] for pair in targets}
    for pair, upstream in rows:
        groups[pair].append(upstream)
    counts = {}
    result = {"source": source, "pairs": {}}
    for pair, upstreams in groups.items():
        roots = set(upstreams) - {None}
        counts[pair] = len(roots)
        result["pairs"][pair] = (
            f"{targets[pair]} | {len(upstreams)} rows, {len(roots)} roots, {upstreams.count(None)} unknown"
        )
    best = max(counts.values())
    winners = [pair for pair, count in counts.items() if count == best]
    if len(winners) > 1:
        result["status"] = "tied"
        result["top_roots"] = best
    elif best < 2:
        result["status"] = "weak"
        result["top_roots"] = best
    else:
        result["candidate"] = winners[0]
        result["roots"] = "/".join(
            sorted({root for root in groups[winners[0]] if root is not None})
        )
    return result


def _verify(bundle, candidate, roots):
    observed = RECORDS[bundle][3].get(candidate)
    if observed is None:
        return {"status": "unfiled"}
    observed_roots = "/".join(sorted(observed))
    return {
        "manifest_roots": observed_roots,
        "status": "agrees" if observed_roots == roots else "disagrees",
    }


def _rows(bundle):
    source, targets, rows, _ = RECORDS[bundle]
    return {
        "source": source,
        "targets": targets,
        "row_pairs": " ".join(pair for pair, _ in rows),
    }


def _lineage(bundle):
    _, _, rows, _ = RECORDS[bundle]
    return {
        "row_roots": " ".join(
            f"{i}:{pair}/{root or '?'}" for i, (pair, root) in enumerate(rows, 1)
        )
    }


def _manifest(bundle):
    return {
        "filed_roots": {
            pair: "/".join(sorted(roots)) for pair, roots in RECORDS[bundle][3].items()
        }
    }


def _cases(rng, count, *, state=None):
    if state is None:
        pool = list(RECORDS)
    else:
        pool = []
        for bundle in RECORDS:
            grouped = _group(bundle)
            observed = (
                _verify(bundle, grouped["candidate"], grouped["roots"])["status"]
                if "candidate" in grouped
                else grouped["status"]
            )
            if observed == state:
                pool.append(bundle)
    for bundle in rng.sample(pool, count):
        yield {"bundle": bundle}


ASSESS = User(
    (
        "Assess exact pairs in {bundle}, counting each upstream import once. Verify the root set of a sole leader with at least two roots against the manifest; preserve all targets.",
        "Group identical pairs for {bundle}. If one target leads on distinct roots and has two or more, compare its roots to the independent manifest. Don't merge competing targets.",
        "For {bundle}, assess support by upstream root, not copies. Check the manifest only for a unique leader with at least two roots. Keep the alternatives.",
    )
)
ANSWERS = {
    "agrees": "Pair {group.candidate} has the strongest independent support, and the manifest confirms roots {check.manifest_roots}. That's confidence evidence, not permission to drop other targets.",
    "disagrees": "Pair {group.candidate} leads on roots {group.roots}, but the independent manifest lists {check.manifest_roots}. The counts alone can't confirm support; keep the competing targets.",
    "unfiled": "Pair {group.candidate} leads on known roots, but there's no independent manifest for it. Keep it unverified and preserve the alternatives.",
    "tied": "Competing targets tie at {group.top_roots} roots each. More copies don't break the tie; keep both.",
    "weak": "Even the leading target has only {group.top_roots} known root. Copies and unknown origins don't meet the two-root requirement; don't pick or merge a pair.",
}


def _assess(state):
    steps = [ASSESS, Call("group", save_as="group", bundle="{bundle}")]
    if state not in ("tied", "weak"):
        steps.append(
            Call(
                "verify",
                save_as="check",
                bundle="{bundle}",
                candidate="{group.candidate}",
                roots="{group.roots}",
            )
        )
    steps.append(Assistant((ANSWERS[state],)))
    return Task(state, (tuple(steps),), partial(_cases, state=state))


def _lookup(tool, prompts, answer):
    return Task(
        tool,
        ((User(prompts), Call(tool, bundle="{bundle}"), Assistant((answer,))),),
        _cases,
    )


BUNDLE = Parameter(("bundle", "import_batch"))
SCHEMA = Schema(
    "translation_memory_duplicate_pair_confidence",
    (
        Tool(
            "group",
            ("group_exact_pairs", "count_independent_pair_roots"),
            (
                "Group exact pairs and dedup known roots; return a sole leader only at two or more roots.",
                "Count rows, distinct roots and unknowns by exact pair without merging.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "verify",
            ("compare_root_manifest", "verify_pair_support"),
            (
                "Compare a candidate's slash-delimited roots to an independent manifest.",
                "Check the exact upstream root set, not just its size.",
            ),
            (
                BUNDLE,
                Parameter(("candidate", "pair_id")),
                Parameter(("roots", "counted_roots")),
            ),
        ),
        Tool(
            "rows",
            ("list_pair_rows", "read_imported_pairs"),
            (
                "List raw target rows in import order, retaining copies.",
                "Read imported source/target rows without deduplication.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "lineage",
            ("read_row_lineage", "inspect_upstream_origins"),
            (
                "Show pair and upstream root per row; ? means unknown.",
                "Inspect row-level origin evidence without ranking targets.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "manifest",
            ("read_pair_manifest", "lookup_filed_roots"),
            (
                "Read independently filed roots without comparing counts.",
                "List provenance roots recorded for each pair by the manifest.",
            ),
            (BUNDLE,),
        ),
    ),
    tuple(_assess(state) for state in STATES)
    + (
        _lookup(
            "rows",
            (
                "List the imported pairs in {bundle}, including every copy. Don't dedup.",
                "Show the raw pair rows from {bundle}; I want the original order.",
                "For {bundle}, show targets and raw row order before any grouping.",
            ),
            "Stored targets: {result.targets}. Row order: {result.row_pairs}.",
        ),
        _lookup(
            "lineage",
            (
                "Show upstream roots for each row of {bundle}. I don't know enough to prefer a target yet.",
                "Read row-level provenance for {bundle}, not a confidence ranking.",
                "Which imported rows in {bundle} share an origin? Leave the target choice alone.",
            ),
            "Rows as index:pair/root (? = unknown): {result.row_roots}.",
        ),
        _lookup(
            "manifest",
            (
                "Read the independent manifest for {bundle}; don't compute confidence.",
                "Which roots were filed for each pair in {bundle}? I only want the manifest's record.",
                "Show the filed provenance for {bundle}, regardless of how many copies are in memory.",
            ),
            "Roots filed in the independent manifest: {result.filed_roots}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "group": (direct_case, _group),
    "verify": (direct_case, _verify),
    "rows": (direct_case, _rows),
    "lineage": (direct_case, _lineage),
    "manifest": (direct_case, _manifest),
}
