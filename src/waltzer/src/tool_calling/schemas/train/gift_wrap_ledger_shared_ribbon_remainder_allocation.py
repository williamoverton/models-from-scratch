"""Replay scoped ribbon allocations in centimetres without changing the ledger."""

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


def _runs():
    rng = random.Random(11576)
    for number in rng.sample(range(10000, 99999), 384):
        run = f"L{number}"
        gifts = tuple(
            rng.sample(("album", "mug", "puzzle", "journal", "scarf", "print"), 2)
        )
        signed, pending = (f"C{n}" for n in rng.sample(range(100, 999), 2))
        opening = tuple(rng.randint(20, 90) for _ in range(3))
        gift = rng.randrange(2)
        movement = rng.choice((-1, 1)) * rng.randint(3, 18)
        adjustment = rng.randint(2, 10)
        # A separate allocation tally may reflect a different transfer amount.
        observed_move = movement + rng.choice((0, 0, 0, -2, 2))
        counted = _move(opening, gift, observed_move)
        yield (
            run,
            (
                gifts,
                opening,
                (signed, gift, movement),
                (pending, 1 - gift, adjustment),
                counted,
            ),
        )


def _move(opening, gift, amount):
    values = list(opening)
    values[gift] += amount
    values[2] -= amount
    return tuple(values)


RUNS = dict(_runs())


def _lengths(gifts, values):
    return (
        ", ".join(f"{label} {cm}" for label, cm in zip((*gifts, "shared"), values))
        + " cm"
    )


def _opening(run):
    gifts, opening, *_ = RUNS[run]
    return {"balances": _lengths(gifts, opening), "total_cm": sum(opening)}


def _journal(run):
    gifts, _, (signed, gift, delta), (pending, other, ask), _ = RUNS[run]
    return {
        "signed": signed,
        "change": f"{gifts[gift]} {delta:+} cm, shared {-delta:+} cm",
        "pending": pending,
        "draft": f"{gifts[other]} +{ask} cm, shared {-ask:+} cm (unsigned)",
    }


def _replay(run, correction):
    gifts, opening, (signed, gift, delta), (pending, _, _), _ = RUNS[run]
    if correction != signed:
        return {"error": "Only the signed correction is eligible for replay."}
    closed = _move(opening, gift, delta)
    return {
        "balances": _lengths(gifts, closed),
        "total_cm": sum(closed),
        "excluded": pending,
    }


def _count(run):
    gifts, _, _, _, counted = RUNS[run]
    return {"balances": _lengths(gifts, counted), "total_cm": sum(counted)}


def _authority(run, correction):
    _, _, (signed, _, _), (pending, _, _), _ = RUNS[run]
    if correction == signed:
        return {"status": "signed"}
    if correction == pending:
        return {"status": "unsigned"}
    return {"status": "not found"}


def _cases(rng, count, *, match=None):
    keys = list(RUNS)
    if match is not None:
        keys = [run for run in keys if _agrees(run) == match]
    for _ in range(count):
        run = rng.choice(keys)
        yield {"run": run, "correction": rng.choice(RUNS[run][2:4])[0]}


def _agrees(run):
    _, opening, (signed, gift, delta), _, counted = RUNS[run]
    return _move(opening, gift, delta) == counted


OPENING = Call("opening", run="{run}", save_as="opened")
JOURNAL = Call("journal", run="{run}", save_as="journal")
REPLAY = Call("replay", run="{run}", correction="{journal.signed}", save_as="closed")
COUNT = Call("count", run="{run}", save_as="observed")
BALANCE = "Replayed: {closed.balances}, {closed.total_cm} cm total. Left draft {closed.excluded} out."
AUDIT = User(
    (
        "For {run}, replay the signed ribbon correction and check each balance against the separate allocation tally.",
        "Does the ribbon tally for {run} match the ledger after approved corrections only? Check gifts and shared.",
        "Verify {run}'s corrected gift and shared figures against the independent tally; leave unsigned changes out.",
    )
)


def _audit(match):
    verdict = (
        "The allocations agree"
        if match
        else "The allocations differ despite equal totals"
    )
    answer = Assistant(
        (f"{verdict}. Independent tally: {{observed.balances}}. " + BALANCE,)
    )
    return Task(
        "tally_matches" if match else "tally_differs",
        ((AUDIT, JOURNAL, REPLAY, COUNT, answer),),
        partial(_cases, match=match),
    )


RUN = Parameter(("run", "allocation_batch"))
CORRECTION = Parameter(("correction", "change_ref"))
SCHEMA = Schema(
    id="gift_wrap_ledger_shared_ribbon_remainder_allocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "opening",
            ("read_ribbon_opening", "get_start_lengths"),
            ("Read pre-correction lengths.", "Get original gift and shared balances."),
            (RUN,),
        ),
        Tool(
            "journal",
            ("read_ribbon_changes", "list_allocation_notes"),
            (
                "Read signed and draft corrections.",
                "Find scoped changes and their refs.",
            ),
            (RUN,),
        ),
        Tool(
            "replay",
            ("replay_ribbon_change", "simulate_length_balance"),
            (
                "Dry-run one signed correction.",
                "Recompute balances using an approved ref.",
            ),
            (RUN, CORRECTION),
        ),
        Tool(
            "count",
            ("read_ribbon_tally", "fetch_length_observations"),
            (
                "Read the independent allocation tally.",
                "Get observed lengths by allocation.",
            ),
            (RUN,),
        ),
        Tool(
            "authority",
            ("check_change_signoff", "get_ribbon_approval"),
            (
                "Read one correction's sign-off.",
                "Check approval status for a change ref.",
            ),
            (RUN, CORRECTION),
        ),
    ),
    tasks=(
        _audit(True),
        _audit(False),
        Task(
            "before_corrections",
            (
                (
                    User(
                        (
                            "What ribbon balance did {run} open with per gift and shared? No corrections yet.",
                            "Give me the original allocation for {run}, before the correction notes.",
                            "Read {run}'s starting lengths; I want the opening ledger, not the tally.",
                        )
                    ),
                    OPENING,
                    Assistant(
                        ("Opening: {opened.balances}, {opened.total_cm} cm total.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dry_recompute",
            (
                (
                    User(
                        (
                            "Recompute gift and shared ribbon for {run} using only signed corrections; no tally comparison.",
                            "What's the dry-run balance for {run} after authorized changes? Leave drafts out.",
                            "Replay the approved allocation for {run} without writing or checking the count.",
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
            "read_observation",
            (
                (
                    User(
                        (
                            "Just read the separate ribbon tally for {run}; no ledger math.",
                            "How many centimetres did the allocation tally report for {run}?",
                            "Get the observed lengths for {run}, not the expected balances.",
                        )
                    ),
                    COUNT,
                    Assistant(
                        (
                            "Observed: {observed.balances}, {observed.total_cm} cm total.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_change_signoff",
            (
                (
                    User(
                        (
                            "For {run}, check whether {correction} has sign-off. Don't post it.",
                            "Was {correction} signed for {run}? Do not change the ledger.",
                            "Read the sign-off status of {correction} in {run}, without replaying or posting it.",
                        )
                    ),
                    Call("authority", run="{run}", correction="{correction}"),
                    Assistant(("{correction} is {result.status}. Nothing posted.",)),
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
    "authority": (direct_case, _authority),
}
