"""Rank exact score keys independently of how the score cells are displayed."""

from decimal import Decimal, ROUND_HALF_UP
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


_ROWS = ("L", "M", "N", "P")
_METHODS = ("dense", "competition", "ordinal")
_KEYS = ("score", "score+review")


def _rank(scores, method, keys):
    groups = {
        row: value if keys == "score+review" else value[:1]
        for row, value in scores.items()
    }
    # The source maps are in row-key order, so stable sorting breaks exact ties by row key.
    ordered = sorted(groups, key=groups.__getitem__, reverse=True)
    ranks = {}
    dense = competition = 0
    prior = None
    for position, row in enumerate(ordered, 1):
        if groups[row] != prior:
            dense += 1
            competition = position
            prior = groups[row]
        ranks[row] = (
            position
            if method == "ordinal"
            else dense
            if method == "dense"
            else competition
        )
    return tuple(ranks[row] for row in _ROWS)


def _records():
    rng = Random(2965)
    tables = rng.sample(range(10000, 99000), 120)
    policies = rng.sample(range(10000, 99000), len(tables))
    exports = rng.sample(range(10000, 99000), len(tables))
    for table, policy, export in zip(tables, policies, exports, strict=True):
        common = 100 * rng.randint(55, 96) + 11
        top_review = rng.randint(22, 89)
        cells = [
            (common + rng.randint(1, 2), rng.randint(20, 90)),
            (common, top_review),
            (common, top_review - rng.choice((0, 0, 1, 2))),
            (common - rng.randint(12, 49), rng.randint(20, 90)),
        ]
        rng.shuffle(cells)
        scores = dict(zip(_ROWS, cells, strict=True))
        method = rng.choice(_METHODS)
        keys = rng.choice(_KEYS)
        # The saved export may use an older score snapshot or policy version.
        published_method = rng.choice((method, method, *_METHODS))
        published_keys = rng.choice((keys, keys, *_KEYS))
        published_scores = scores.copy()
        if rng.randrange(5) == 0:
            row = rng.choice(_ROWS)
            score, review = published_scores[row]
            published_scores[row] = (score + rng.choice((-40, 35)), review)
        published = _rank(published_scores, published_method, published_keys)
        yield f"K{table}", (scores, method, keys, f"R{policy}", published, f"E{export}")


_TABLES = dict(_records())
_POLICIES = {row[3]: table for table, row in _TABLES.items()}


def _scores(table):
    cells = []
    for row, (score, review) in _TABLES[table][0].items():
        exact = Decimal(score).scaleb(-2)
        shown = exact.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        cells.append(f"{row}: {exact} (shown {shown}), review {review}")
    return "; ".join(cells)


def _display(ranks):
    return ", ".join(f"{row}={rank}" for row, rank in zip(_ROWS, ranks, strict=True))


def _preview(table, method, keys):
    if method not in _METHODS:
        return {"error": "Unsupported ranking method"}
    if keys not in _KEYS:
        return {"error": "Unsupported ranking keys"}
    return {"ranks": _display(_rank(_TABLES[table][0], method, keys))}


def _rule(table):
    _, method, keys, ref, _, _ = _TABLES[table]
    return {"method": method, "keys": keys, "ref": ref}


def _export(table):
    *_, ranks, ref = _TABLES[table]
    return {"ranks": _display(ranks), "ref": ref}


def _stage(rule, export):
    table = _POLICIES[rule]
    scores, method, keys, _, saved, ref = _TABLES[table]
    if export != ref or _rank(scores, method, keys) != saved:
        return {"status": "not staged"}
    return {"draft": f"ranks-{export}"}


def _cases(rng, count, *, agrees=None):
    tables = [
        table
        for table, (scores, method, keys, _, saved, _) in _TABLES.items()
        if agrees is None or agrees == (_rank(scores, method, keys) == saved)
    ]
    for _ in range(count):
        yield {"table": rng.choice(tables), "keys": rng.choice(_KEYS)}


TABLE = Parameter(("table", "ranking_sheet"))
RULE = Call("rule", table="{table}", save_as="policy")
SAVED = Call("export", table="{table}", save_as="saved")
VERIFY = User(
    (
        "Check {table}'s approved exact-key ranking against the saved export. Stage a replacement draft only if every row rank agrees.",
        "Compare a ranking preview under {table}'s approved tie policy with the separate export. Draft the table only on a full row-by-row match.",
        "If the current ranking rule for {table} reproduces every exported rank, stage a local draft; otherwise show me the mismatch.",
    )
)


def _verify(agrees):
    evidence = (
        VERIFY,
        RULE,
        Call(
            "preview", table="{table}", method="{policy.method}", keys="{policy.keys}"
        ),
        SAVED,
    )
    if agrees:
        return (
            *evidence,
            Call("stage", rule="{policy.ref}", export="{saved.ref}", save_as="draft"),
            Assistant(
                (
                    "The {policy.method} preview on exact {policy.keys} matches every saved rank: {result.ranks}. I staged {draft.draft}.",
                )
            ),
        )
    return (
        *evidence,
        Assistant(
            (
                "The approved {policy.method} preview on exact {policy.keys} gives {result.ranks}; the saved export has {saved.ranks}. I didn't stage anything.",
            )
        ),
    )


def _preview_task(method, prompts, answer):
    return Task(
        method,
        (
            (
                User(prompts),
                Call("preview", table="{table}", method=method, keys="{keys}"),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SIMULATIONS = {
    "scores": (direct_case, _scores),
    "rule": (direct_case, _rule),
    "preview": (direct_case, _preview),
    "export": (direct_case, _export),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="table_rank_tie_policy",
    offer_all_tools=True,
    tools=(
        Tool(
            "scores",
            ("read_rank_inputs", "score_precision"),
            (
                "Read exact and displayed scores plus review marks.",
                "Get unrounded scores and secondary marks.",
            ),
            (TABLE,),
        ),
        Tool(
            "rule",
            ("approved_rank_rule", "rank_policy"),
            (
                "Read the approved ranking method and exact keys.",
                "Look up rank style and tie criteria.",
            ),
            (TABLE,),
        ),
        Tool(
            "preview",
            ("preview_exact_ranks", "simulate_ranking"),
            (
                "Rank exact score descending; score+review adds review descending. Ordinal ties use row key A–Z.",
                "Preview dense, competition, or ordinal ranks on exact keys; ordinal breaks ties A–Z.",
            ),
            (
                TABLE,
                Parameter(("method", "rank_style")),
                Parameter(("keys", "tie_keys")),
            ),
        ),
        Tool(
            "export",
            ("read_exported_ranks", "saved_rank_snapshot"),
            (
                "Read ranks recorded in a separate export.",
                "Get the saved row ranks and snapshot ref.",
            ),
            (TABLE,),
        ),
        Tool(
            "stage",
            ("stage_rank_draft", "draft_verified_ranks"),
            (
                "Stage a local draft on matching policy and export refs.",
                "Draft ranks after policy output agrees with the export.",
            ),
            (Parameter(("rule", "policy_ref")), Parameter(("export", "snapshot_ref"))),
        ),
    ),
    tasks=(
        *(
            Task(
                "verified" if agrees else "mismatch",
                (_verify(agrees),),
                partial(_cases, agrees=agrees),
            )
            for agrees in (True, False)
        ),
        _preview_task(
            "dense",
            (
                "Preview dense ranks for {table} using exact {keys}. No gap after a tie.",
                "Rank {table} in dense style by exact {keys}; the next distinct key gets the next number.",
                "For {table}, show dense ranks on exact {keys}, not on the rounded display.",
            ),
            "Dense ranks: {result.ranks}. Equal exact {keys} share ranks without gaps.",
        ),
        _preview_task(
            "competition",
            (
                "Preview competition ranks for {table} using exact {keys}. A tie leaves a gap after it.",
                "Use competition ranking on {table}'s exact {keys}: think 1, 2, 2, 4 when rows tie.",
                "Rank {table} in competition style on exact {keys}, preserving gaps for tied rows.",
            ),
            "Competition ranks: {result.ranks}. A tie on exact {keys} occupies multiple positions.",
        ),
        _preview_task(
            "ordinal",
            (
                "Preview ordinal ranks on {table} by exact {keys}; use alphabetical row key for exact ties.",
                "For {table}, assign a unique ordinal place using exact {keys} and A–Z row key on ties.",
                "Show {table}'s ordinal positions on exact {keys}, settling any ties by row key A–Z.",
            ),
            "Ordinal positions: {result.ranks}. Exact {keys} ties were ordered by row key.",
        ),
        Task(
            "inspect_precision",
            (
                (
                    User(
                        (
                            "What does {table} store for exact scores, displayed scores, and review marks? Don't assign ranks.",
                            "Read {table}'s inputs; I need to see the raw precision alongside what's displayed and the review values.",
                            "Before ranking {table}, show me the exact and displayed score and the review mark for each row.",
                        )
                    ),
                    Call("scores", table="{table}"),
                    Assistant(("{result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "prior_export",
            (
                (
                    User(
                        (
                            "Read the ranks already in {table}'s export. Don't recompute or replace them.",
                            "What ranks did the saved snapshot for {table} actually publish?",
                            "Quote the saved ranks for {table}; I don't want a new preview.",
                        )
                    ),
                    SAVED,
                    Assistant(("Saved ranks: {saved.ranks}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "no_approval",
            (
                (
                    User(
                        (
                            "For {table}, find the approved ranking rule, but wait for me to approve any draft.",
                            "What rank style and keys are approved for {table}? Don't stage a rerank.",
                            "Read the current tie policy for {table}; I'm not authorizing a replacement yet.",
                        )
                    ),
                    RULE,
                    Assistant(
                        (
                            "The rule is {policy.method} on exact {policy.keys}. Nothing staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
