"""Align stored clauses without inventing text to fill an uncovered split."""

from functools import partial
from itertools import permutations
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


CLAUSE_PAIRS = (
    (
        ("Check room 6", "Vérifiez la salle 6", "Contrôlez la salle 6", "room/6"),
        (
            "Close gate 2 now",
            "Fermez le portail 2 maintenant",
            "Refermez le portail 2 maintenant",
            "gate/2",
        ),
    ),
    (
        ("Print page 3", "Imprimez la page 3", "Imprimer la page 3", "page/3"),
        (
            "Open paper tray 4",
            "Ouvrez le bac à papier 4",
            "Ouvrir le bac à papier 4",
            "tray/4",
        ),
    ),
    (
        ("Clean shelf 7", "Nettoyez la tablette 7", "Nettoyez l’étagère 7", "shelf/7"),
        ("Label bin 5", "Étiquetez le bac 5", "Étiqueter le bac 5", "bin/5"),
    ),
    (
        ("Count chairs", "Comptez les chaises", "Compter les chaises", "count/chairs"),
        ("Fold the tables", "Pliez les tables", "Repliez les tables", "fold/tables"),
    ),
    (
        ("Water roses", "Arrosez les roses", "Arrosez les rosiers", "water/roses"),
        ("Trim the hedges", "Taillez les haies", "Tailler les haies", "trim/hedges"),
    ),
    (
        (
            "Stack clean towels",
            "Empilez les serviettes propres",
            "Empiler les serviettes propres",
            "stack/towels",
        ),
        (
            "Hang aprons",
            "Suspendez les tabliers",
            "Accrochez les tabliers",
            "hang/aprons",
        ),
    ),
)
STATES = ("confirmed", "conflict", "unreviewed", "ambiguous", "uncovered")


def _fixtures():
    rng = Random(19601)
    records = {}
    keys = rng.sample(range(10000, 99999), 1200)
    states = list(STATES) * (len(keys) // len(STATES))
    rng.shuffle(states)
    for key, state in zip(keys, states):
        pairs = rng.choice(CLAUSE_PAIRS)
        if rng.randrange(2):
            pairs = pairs[::-1]
        a, b, c = rng.sample("ABCDEFGHJK", 3)
        clauses = {a: pairs[0][1], b: pairs[1][1]}
        # Anchor cards refer to bilingual evidence units, independent of clause order.
        evidence = {a: pairs[0][3].split("/"), b: pairs[1][3].split("/")}
        boundary = len(pairs[0][0].split())
        end = boundary + len(pairs[1][0].split())
        # Previous source coverage is stored separately from the bilingual cards.
        coverage = {a: (0, boundary), b: (boundary, end)}
        reviewed = (a, b)
        if state == "ambiguous":
            clauses[c] = pairs[0][2]
            evidence[c] = evidence[a][:]
            coverage[c] = (0, boundary)
        elif state == "uncovered":
            if rng.randrange(2):
                evidence[b] = evidence[b][:1]
            else:
                coverage[b] = (boundary, end - 1)
        elif state == "conflict":
            reviewed = (b, a)
        elif state == "unreviewed":
            reviewed = ()
        records[str(key)] = (pairs, clauses, evidence, coverage, reviewed)
    return records


RECORDS = _fixtures()


def _splits(pairs):
    end = 0
    for text, _, _, anchors in pairs:
        start, end = end, end + len(text.split())
        yield start, end, text, anchors


def _layout(record):
    pairs, _, _, _, _ = RECORDS[record]
    return {
        "token_ranges": "0-based, end exclusive",
        "splits": {
            str(i): f"{start}:{end} {text} [{anchors}]"
            for i, (start, end, text, anchors) in enumerate(_splits(pairs), 1)
        },
    }


def _clauses(record):
    _, clauses, _, _, _ = RECORDS[record]
    return {"stored_fr": clauses}


def _anchors(record):
    _, _, evidence, coverage, _ = RECORDS[record]
    return {
        "target_cards": {
            clause: f"{'/'.join(marks)} {coverage[clause][0]}:{coverage[clause][1]}"
            for clause, marks in evidence.items()
        }
    }


def _propose(record):
    pairs, clauses, evidence, coverage, _ = RECORDS[record]
    spans = tuple(_splits(pairs))
    required = [set(anchors.split("/")) for _, _, _, anchors in spans]
    anchored = [
        {clause for clause, marks in evidence.items() if needed <= set(marks)}
        for needed in required
    ]
    edges = [
        {clause for clause in candidates if coverage[clause] == (start, end)}
        for (start, end, _, _), candidates in zip(spans, anchored)
    ]
    assignments = [
        "/".join(order)
        for order in permutations(clauses, len(edges))
        if all(clause in options for clause, options in zip(order, edges))
    ]
    result = {
        "support": [
            f"{start}:{end} {marks}: {'/'.join(sorted(options)) or 'none'}"
            for (start, end, _, marks), options in zip(spans, edges)
        ]
    }
    if len(assignments) == 1:
        result["mapping"] = assignments[0]
    elif assignments:
        result["alternatives"] = " or ".join(assignments)
    else:
        result["gaps"] = "; ".join(
            f"split {i}: {'anchor match lacks full span' if candidates else 'no clause has both anchors'}"
            for i, (options, candidates) in enumerate(zip(edges, anchored), 1)
            if not options
        )
    return result


def _verify(record, mapping):
    _, _, _, _, reviewed = RECORDS[record]
    if not reviewed:
        return {"status": "no independent review"}
    order = "/".join(reviewed)
    return {
        "editor_readback": order,
        "status": "agrees" if order == mapping else "disagrees",
    }


def _cases(rng, count, *, state=None):
    if state is None:
        pool = list(RECORDS)
    else:
        pool = []
        for record in RECORDS:
            plan = _propose(record)
            mapping = plan.get("mapping")
            observed = (
                {
                    "agrees": "confirmed",
                    "disagrees": "conflict",
                    "no independent review": "unreviewed",
                }[_verify(record, mapping)["status"]]
                if mapping
                else "ambiguous"
                if "alternatives" in plan
                else "uncovered"
            )
            if observed == state:
                pool.append(record)
    for record in rng.sample(pool, count):
        yield {"record": record}


ALIGN = User(
    (
        "Align the stored clauses to the source splits in {record}. Verify a unique full map against the editor's readback; otherwise show why there's no unique map. Don't rewrite the translation.",
        "For split job {record}, which existing clauses cover the splits? Check the editor's reading only if one full assignment is supported. No new French text.",
        "Map the old French clauses for {record}; retain gaps or ties. Cross-check a single fully covered map against the independent editor review.",
    )
)
FINDINGS = {
    "confirmed": "Full spans and both anchors support {plan.mapping} in source order. The editor independently read {review.editor_readback}, confirming that map.",
    "conflict": "The anchors support {plan.mapping}, but the editor read {review.editor_readback}. The map is not verified; keep both readings for review.",
    "unreviewed": "The anchors support {plan.mapping}, but there is no independent editor readback. This is a candidate, not a verified map.",
    "ambiguous": "Both full maps fit: {plan.alternatives}. The anchors don't distinguish them, so I wouldn't choose or compose a clause.",
    "uncovered": "Coverage gap: {plan.gaps}. There is no full map to verify, and I wouldn't fill the gap with new text.",
}


def _alignment(state):
    steps = [ALIGN, Call("propose", save_as="plan", record="{record}")]
    if state not in ("ambiguous", "uncovered"):
        steps.append(
            Call(
                "verify", save_as="review", record="{record}", mapping="{plan.mapping}"
            )
        )
    steps.append(Assistant((FINDINGS[state],)))
    return Task(state, (tuple(steps),), partial(_cases, state=state))


def _lookup(tool, prompts, answer):
    return Task(
        tool,
        ((User(prompts), Call(tool, record="{record}"), Assistant((answer,))),),
        _cases,
    )


RECORD = Parameter(("record", "split_job"))
SCHEMA = Schema(
    "translation_memory_segment_split_alignment",
    (
        Tool(
            "layout",
            ("read_source_splits", "inspect_split_layout"),
            (
                "Read new source boundaries and anchor labels.",
                "Show each split's source token range.",
            ),
            (RECORD,),
        ),
        Tool(
            "clauses",
            ("list_stored_clauses", "read_target_inventory"),
            (
                "List existing French clauses.",
                "Read the target text inventory without translating.",
            ),
            (RECORD,),
        ),
        Tool(
            "anchors",
            ("read_anchor_cards", "inspect_bilingual_marks"),
            (
                "Read bilingual anchor cards and previous source coverage.",
                "Show anchor marks and covered token ranges by stored clause.",
            ),
            (RECORD,),
        ),
        Tool(
            "propose",
            ("derive_clause_map", "align_split_candidates"),
            (
                "Find full maps using both anchors and complete span coverage.",
                "Align by paired anchors and source ranges; report gaps or ties.",
            ),
            (RECORD,),
        ),
        Tool(
            "verify",
            ("compare_editor_readback", "check_reviewed_map"),
            (
                "Compare a proposed slash-delimited map with independent editor readback.",
                "Check a candidate source-order map against the editor's record.",
            ),
            (RECORD, Parameter(("mapping", "candidate_order"))),
        ),
    ),
    tuple(_alignment(state) for state in STATES)
    + (
        _lookup(
            "layout",
            (
                "Show source token boundaries for {record}, not a clause mapping.",
                "How is the source split in {record}? I only need its ranges.",
                "For {record}, give me the split layout before I inspect the translation.",
            ),
            "Source spans are {result.token_ranges}: {result.splits}.",
        ),
        _lookup(
            "clauses",
            (
                "List what French clauses already exist for {record}; don't assign them.",
                "What's in the old target inventory for {record}?",
                "I want the saved French text for {record}, not an alignment.",
            ),
            "Here are the stored French clauses: {result.stored_fr}. No mapping was chosen.",
        ),
        _lookup(
            "anchors",
            (
                "Show target-side anchor cards and coverage for {record}; I'm not approving a map.",
                "Which bilingual marks and spans were logged per target clause in {record}?",
                "Pull {record}'s existing target evidence only; there's no decision yet.",
            ),
            "Target cards show bilingual marks followed by covered token range: {result.target_cards}. No alignment selected.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "layout": (direct_case, _layout),
    "clauses": (direct_case, _clauses),
    "anchors": (direct_case, _anchors),
    "propose": (direct_case, _propose),
    "verify": (direct_case, _verify),
}
