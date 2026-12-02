"""Audit zero-net sheet reclassifications with per-slip and stock limits."""

from functools import partial
import random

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


CATEGORIES = ("plain", "patterned", "kraft")


def _runs():
    rng = random.Random(22061)
    for number in rng.sample(range(10000, 99999), 384):
        run = f"T{number}"
        journal, first, second, draft = (
            f"N{n}" for n in rng.sample(range(100, 999), 4)
        )
        origin, left, right = rng.sample(range(3), 3)
        cap = rng.randint(6, 12)
        opening = [rng.randint(5, 22) for _ in CATEGORIES]
        opening[origin] = rng.randint(5, cap + 1)
        first_amount = rng.randint(2, 4)
        available = opening[origin] - first_amount
        second_amount = rng.choice(
            (rng.randint(1, available), available + 1, cap + rng.randint(1, 3))
        )
        signed = (
            (first, origin, left, first_amount),
            (second, origin, right, second_amount),
        )
        unsigned = (draft, left, right, rng.randint(1, 5))
        # Simulate a separately recorded count, including misclassification at equal total.
        observed = opening.copy()
        observed[origin] -= first_amount
        observed[left] += first_amount
        if second_amount <= min(available, cap):
            observed[origin] -= second_amount
            observed[right] += second_amount
        left_drift, right_drift = rng.choice(((0, 0), (0, 0), (-1, 1), (0, 1)))
        observed[left] += left_drift
        observed[right] += right_drift
        yield run, (journal, tuple(opening), cap, signed, unsigned, tuple(observed))


RUNS = dict(_runs())


def _counts(values):
    return ", ".join(f"{category} {qty}" for category, qty in zip(CATEGORIES, values))


def _move(row):
    ref, origin, target, qty = row
    return f"{ref}: {qty} {CATEGORIES[origin]} to {CATEGORIES[target]}"


def _opening(run):
    _, start, *_ = RUNS[run]
    return {"sheets": _counts(start), "total": sum(start)}


def _journal(run):
    journal, _, cap, signed, draft, _ = RUNS[run]
    return {
        "journal": journal,
        "cap": cap,
        "signed": "; ".join(map(_move, signed)),
        "unsigned": _move(draft),
    }


def _apply(opening, signed, cap):
    balances = list(opening)
    holds = []
    for ref, origin, target, qty in signed:
        if qty > cap:
            holds.append(f"{ref} exceeds cap")
        elif qty > balances[origin]:
            holds.append(f"{ref} exceeds available {CATEGORIES[origin]}")
        else:
            balances[origin] -= qty
            balances[target] += qty
    return tuple(balances), holds


def _replay(run, journal):
    expected, opening, cap, signed, draft, _ = RUNS[run]
    if journal != expected:
        return {"error": "Journal ref does not match this run."}
    balances, holds = _apply(opening, signed, cap)
    holds.append(f"{draft[0]} unsigned")
    return {
        "sheets": _counts(balances),
        "total": sum(balances),
        "held": "; ".join(holds),
    }


def _count(run):
    observed = RUNS[run][-1]
    return {"sheets": _counts(observed), "total": sum(observed)}


def _limits(run):
    return {
        "cap": RUNS[run][2],
        "stock": "source must cover the full amount at that step",
        "approval": "signed slips only",
    }


def _cases(rng, count, *, match=None):
    keys = list(RUNS)
    if match is not None:
        keys = [run for run in keys if _agrees(run) == match]
    for _ in range(count):
        run = rng.choice(keys)
        _, _, _, signed, draft, _ = RUNS[run]
        slip = rng.choice((*signed, draft))
        yield {
            "run": run,
            "slip": slip[0],
            "signoff": "signed" if slip in signed else "unsigned",
        }


def _agrees(run):
    _, opening, cap, signed, _, observed = RUNS[run]
    return _apply(opening, signed, cap)[0] == observed


OPENING = Call("opening", run="{run}", save_as="started")
JOURNAL = Call("journal", run="{run}", save_as="notes")
REPLAY = Call("replay", run="{run}", journal="{notes.journal}", save_as="close")
COUNT = Call("count", run="{run}", save_as="counted")
BALANCE = "Replay: {close.sheets} ({close.total} total, unchanged). Held: {close.held}."
AUDIT = User(
    (
        "For {run}, read the opening tally, replay eligible transfers, and check the result against the count sheet.",
        "Audit {run} from its opening counts. Compare the limited signed replay with the independent count by category.",
        "Start with {run}'s opening counts, then check whether the eligible transfer replay matches the count. Flag skipped slips.",
    )
)


def _audit(match):
    verdict = "Count agrees by category" if match else "Count differs by category"
    reply = Assistant(
        (
            f"{verdict}: {{counted.sheets}} ({{counted.total}} total). Opening total: {{started.total}}. "
            + BALANCE,
        )
    )
    return Task(
        "count_agrees" if match else "count_differs",
        ((AUDIT, OPENING, JOURNAL, REPLAY, COUNT, reply),),
        partial(_cases, match=match),
    )


RUN = Parameter(("run", "stock_session"))
SCHEMA = Schema(
    id="gift_wrap_ledger_material_category_transfer",
    offer_all_tools=True,
    tools=(
        Tool(
            "opening",
            ("read_category_opening", "get_starting_sheet_counts"),
            ("Read starting sheets by category.", "Get balances before transfers."),
            (RUN,),
        ),
        Tool(
            "journal",
            ("read_transfer_slips", "get_category_journal"),
            (
                "Read signed and unsigned transfer slips.",
                "Get the transfer journal and replay ref.",
            ),
            (RUN,),
        ),
        Tool(
            "replay",
            ("replay_category_transfers", "simulate_sheet_reclasses"),
            (
                "Replay eligible slips without posting.",
                "Compute zero-net balances from a journal ref.",
            ),
            (RUN, Parameter(("journal", "transfer_log_ref"))),
        ),
        Tool(
            "count",
            ("read_category_recount", "get_independent_sheet_count"),
            ("Read the independent count sheet.", "Get observed sheets by category."),
            (RUN,),
        ),
        Tool(
            "limits",
            ("read_transfer_limits", "get_reclass_rules"),
            (
                "Read per-slip and source-stock limits.",
                "Get requirements for eligible moves.",
            ),
            (RUN,),
        ),
    ),
    tasks=(
        _audit(True),
        _audit(False),
        Task(
            "replay_only",
            (
                (
                    User(
                        (
                            "Dry-replay signed slips in order for {run}; give closing categories and skips without comparing a count.",
                            "For {run}, calculate how the eligible slips change the category ledger. No posting or count lookup.",
                            "Recompute {run}'s close from opening and approved transfers. Report anything left out.",
                        )
                    ),
                    JOURNAL,
                    REPLAY,
                    Assistant((BALANCE,)),
                ),
            ),
            _cases,
        ),
        Task(
            "opening_only",
            (
                (
                    User(
                        (
                            "Give me opening balances for {run}, before reclassifications.",
                            "For {run}, how many sheets were in each category at the start?",
                            "Read {run}'s pre-transfer counts; no journal or recount needed.",
                        )
                    ),
                    OPENING,
                    Assistant(("Opening: {started.sheets} ({started.total} total).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "count_only",
            (
                (
                    User(
                        (
                            "Only read the independent count sheet for {run}; skip expected balances.",
                            "What counts did the counter actually record for {run}? Don't replay transfers.",
                            "Get observed category totals for {run}, not the estimated ledger close.",
                        )
                    ),
                    COUNT,
                    Assistant(("Counted: {counted.sheets} ({counted.total} total).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "limits_only",
            (
                (
                    User(
                        (
                            "What limits apply to a reclassification slip in {run}? Just check the rules.",
                            "Read the cap and eligibility for moving categories in {run}; don't preview a move.",
                            "For {run}, can a slip exceed the available source quantity or the move cap? Check the limits.",
                        )
                    ),
                    Call("limits", run="{run}"),
                    Assistant(
                        (
                            "Cap: {result.cap} sheets per slip; {result.stock}; {result.approval}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_slip_signoff",
            (
                (
                    User(
                        (
                            "Is slip {slip} for {run} signed? Check the journal but don't post it.",
                            "Look up sign-off for {slip} in {run}. No ledger changes.",
                            "For {run}, verify whether the journal lists {slip} as signed or unsigned. Don't apply it.",
                        )
                    ),
                    JOURNAL,
                    Assistant(
                        ("The journal lists {slip} as {signoff}. Nothing posted.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "opening": (direct_case, _opening),
    "journal": (direct_case, _journal),
    "replay": (direct_case, _replay),
    "count": (direct_case, _count),
    "limits": (direct_case, _limits),
}
