"""Bridge fictional branch totals with effective-date corrections, never patron data."""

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


def _catalog():
    rng = Random(572187)
    records = {}
    pools = {
        kind: []
        for kind in ("agrees", "differs", "undated_compatible", "undated_conflict")
    }
    outcomes = list(pools) * 192
    rng.shuffle(outcomes)
    boards = rng.sample(range(10000, 99000), len(outcomes))
    batches = rng.sample(range(10000, 99000), len(outcomes))
    for ref, batch_ref, kind in zip(boards, batches, outcomes, strict=True):
        branch, other = rng.sample(("Elm", "Pond", "Hill", "Bay"), 2)
        start = rng.randrange(3, 9)
        end = start + rng.randrange(5, 9)
        cutoff = f"May {start}"
        through = f"May {end}"
        base = rng.randrange(34, 141)
        delta = rng.choice((-7, -4, 3, 6, 10))
        extra = rng.choice((0, 0, -3, 4, 8))
        net = delta + extra
        bridge = base + net
        without_undated = base + extra
        if kind == "agrees":
            current = bridge
        elif kind == "undated_compatible":
            current = rng.choice((without_undated, bridge))
        else:
            current = bridge + rng.choice(
                [offset for offset in (-5, -2, 2, 4) if offset != -delta]
            )
        rows = [
            f"{branch} | {cutoff} | May {start + 2} | {rng.choice((-6, 4)):+}",
            f"{other} | May {start + 2} | May {start + 3} | {rng.choice((-3, 7)):+}",
            f"{branch} | May {end + 1} | May {end + 1} | {rng.choice((-2, 5)):+}",
        ]
        effective = (
            "unknown"
            if kind.startswith("undated_")
            else f"May {rng.randrange(start + 1, end + 1)}"
        )
        rows.append(f"{branch} | {effective} | May {end + 2} | {delta:+}")
        if extra:
            rows.append(f"{branch} | May {end} | May {end + 1} | {extra:+}")
        rng.shuffle(rows)
        batch = f"J{batch_ref}"
        records[f"B{ref}"] = (
            branch,
            cutoff,
            through,
            base,
            current,
            batch,
            rows,
            bridge,
            delta,
            net,
        )
        pools[kind].append(f"B{ref}")
    return records, pools


RECORDS, POOLS = _catalog()
JOURNALS = {record[5]: record[6] for record in RECORDS.values()}


def _checkpoint(board):
    branch, cutoff, _, base, _, batch, *_ = RECORDS[board]
    return {
        "branch": branch,
        "through": cutoff,
        "total": base,
        "journal": batch,
        "basis": "Inclusive cutoff; the journal covers all later changes by effective date.",
    }


def _count(board):
    branch, _, through, _, current, *_ = RECORDS[board]
    return {"branch": branch, "through": through, "total": current}


def _journal(journal):
    return {"branch | effective | posted | delta": JOURNALS[journal]}


def _scope(board):
    branch, *_ = RECORDS[board]
    return {
        "branch": branch,
        "unit": "bookmarks",
        "population": "all challenge bookmarks logged by this branch",
    }


def _rules(board):
    return {
        "board": board,
        "rule": "Checkpoint includes its cutoff day. Apply same-branch corrections by effective date, not posting date.",
    }


def _cases(rng, count, *, kind=None):
    for board in rng.sample(POOLS[kind] if kind else tuple(RECORDS), count):
        _, _, _, _, _, _, _, bridge, delta, net = RECORDS[board]
        yield dict(
            board=board,
            bridge=bridge,
            without_undated=bridge - delta,
            delta=f"{delta:+}",
            net=f"{net:+}",
        )


BRIDGE = User(
    (
        "Reconcile checkpoint and current count for {board}. Do they agree after effective-date corrections? Don't change anything.",
        "Can you bridge {board}'s checkpoint to the current count using the journal's effective dates? Read only.",
        "Audit the aggregate for {board}: compare the date-scoped checkpoint bridge to the independently counted total.",
    )
)
FINDINGS = {
    "agrees": "From {base.total}, the same-branch corrections after {base.through} through {count.through} net {net}. That gives {bridge}, matching the independent count.",
    "differs": "The in-scope corrections net {net}, taking {base.total} to {bridge}. The independent count through {count.through} is {count.total}; they don't reconcile.",
    "undated_compatible": "The {delta} correction has no effective date. The bridge is {without_undated} without it or {bridge} with it. The independent count of {count.total} matches one possibility, but the date is needed to confirm the match.",
    "undated_conflict": "The {delta} correction has no effective date. The bridge is {without_undated} without it or {bridge} with it. The independent count of {count.total} matches neither, so the discrepancy is definite.",
}


def _audit(kind):
    return Task(
        kind,
        (
            (
                BRIDGE,
                Call("checkpoint", save_as="base", board="{board}"),
                Call("current", save_as="count", board="{board}"),
                Call("journal", journal="{base.journal}"),
                Assistant((FINDINGS[kind],)),
            ),
        ),
        partial(_cases, kind=kind),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool,
        ((User(prompts), Call(tool, board="{board}"), Assistant((reply,))),),
        _cases,
    )


BOARD = Parameter(("board", "tally_ref"))
JOURNAL = Parameter(("journal", "batch"))
SCHEMA = Schema(
    "library_bookmark_challenge_tally_snapshot_bridge",
    (
        Tool(
            "checkpoint",
            ("read_checkpoint", "archive_total"),
            (
                "Get frozen branch total, cutoff and journal ref.",
                "Read an archived bookmark tally and its correction batch.",
            ),
            (BOARD,),
        ),
        Tool(
            "current",
            ("independent_count", "read_count_sheet"),
            (
                "Read the independently counted current total and date.",
                "Get the latest count sheet, separate from archived totals.",
            ),
            (BOARD,),
        ),
        Tool(
            "journal",
            ("read_corrections", "fetch_adjustments"),
            (
                "List a batch's correction scopes, dates and deltas.",
                "Read effective and posting dates for tally adjustments.",
            ),
            (JOURNAL,),
        ),
        Tool(
            "scope",
            ("board_scope", "tally_population"),
            (
                "Read the population and unit a tally covers.",
                "Identify which branch and bookmarks a board includes.",
            ),
            (BOARD,),
        ),
        Tool(
            "rules",
            ("bridge_rules", "cutoff_policy"),
            (
                "Read cutoff and correction-date policy.",
                "Explain the date and scope rules for reconciling a board.",
            ),
            (BOARD,),
        ),
    ),
    (
        *(_audit(kind) for kind in FINDINGS),
        _lookup(
            "checkpoint",
            (
                "What was the frozen total on {board}?",
                "Read {board}'s archived count and cutoff.",
                "Before subsequent changes, what tally did {board} lock in?",
            ),
            "{result.branch} froze {result.total} through {result.through}.",
        ),
        _lookup(
            "current",
            (
                "What's the latest independently counted total for {board}?",
                "Read the current count sheet for {board}, not its archive.",
                "Give me the new sheet's total and date for {board}.",
            ),
            "The independent count was {result.total} through {result.through}.",
        ),
        _lookup(
            "scope",
            (
                "What population does {board} count?",
                "Tell me the unit and coverage of {board}.",
                "Which branch's bookmarks are represented on {board}?",
            ),
            "{result.branch}: {result.population} (unit: {result.unit}).",
        ),
        _lookup(
            "rules",
            (
                "Which dates govern a bridge for {board}?",
                "Is the checkpoint day inclusive for {board}?",
                "What's the correction cutoff policy for {board}?",
            ),
            "{result.rule}",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "checkpoint": (direct_case, _checkpoint),
    "current": (direct_case, _count),
    "journal": (direct_case, _journal),
    "scope": (direct_case, _scope),
    "rules": (direct_case, _rules),
}
