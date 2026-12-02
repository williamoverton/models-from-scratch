"""Plan mixed gatherings from finite stock without operating equipment."""

from itertools import product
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


def _fixtures():
    rng = Random(709641)
    tickets, profiles, tallies = {}, {}, {}
    profile_ids = iter(rng.sample(range(10000, 99999), 768))
    proof_ids = iter(rng.sample(range(10000, 99999), 768))
    for number in rng.sample(range(10000, 99999), 768):
        ticket = f"G{number}"
        profile = f"F{next(profile_ids)}"
        proof = f"E{next(proof_ids)}"
        unit = rng.choice((2, 3, 4, 6))
        caps = (rng.randint(1, 4), rng.randint(2, 4), rng.randint(1, 3))
        stock = "/".join(f"{unit * size}x{cap}" for size, cap in zip((2, 3, 4), caps))
        capacity = unit * sum(size * cap for size, cap in zip((2, 3, 4), caps))
        leaves = rng.choice(
            (
                6 * unit,
                6 * unit,
                9 * unit,
                rng.randint(4 * unit, capacity + unit),
                2 * unit - 1,
                capacity + rng.randint(1, 2 * unit),
            )
        )
        limit = rng.randrange(unit + 1)
        if rng.randrange(9) == 0:
            limit = "unknown"
        observed = leaves + rng.choice((-unit, -1, 0, 0, 0, 1, unit))
        tickets[ticket] = (str(leaves), profile, proof)
        profiles[profile] = (stock, str(limit))
        tallies[proof] = str(observed)
    return tickets, profiles, tallies


TICKETS, PROFILES, TALLIES = _fixtures()


def _ticket(ticket):
    leaves, profile, proof = TICKETS[ticket]
    return {"leaves": leaves, "profile": profile, "proof": proof}


def _rules(profile):
    stock, limit = PROFILES[profile]
    return {"stock": stock, "max_loose": limit}


def _plan(leaves, stock, max_loose):
    sizes, caps = zip(*(tuple(map(int, item.split("x"))) for item in stock.split("/")))
    best = None
    plans = []
    for counts in product(*(range(cap + 1) for cap in caps)):
        loose = int(leaves) - sum(size * count for size, count in zip(sizes, counts))
        if loose < 0 or not any(counts):
            continue
        score = (loose, sum(counts))
        if best is None or score < best:
            best, plans = score, []
        if score == best:
            plans.append(
                " + ".join(
                    f"{count}×{size}" for size, count in zip(sizes, counts) if count
                )
            )
    if best is None:
        return {
            "finding": "No permitted signature fits without exceeding the leaf count."
        }
    loose, _ = best
    mixes = "; ".join(plans)
    if max_loose == "unknown" and loose:
        finding = f"Best mix(es): {mixes}; {loose} leaves left. The loose-leaf limit is missing, so eligibility is unresolved."
    elif max_loose != "unknown" and loose > int(max_loose):
        finding = f"No compliant mix: the minimum remainder is {loose} leaves, above the limit of {max_loose}."
    else:
        finding = f"Best permitted mix(es): {mixes}; {loose} leaves left."
    return {"finding": finding}


def _tally(proof):
    return {"counted": TALLIES[proof]}


def _difference(specified, counted):
    delta = int(counted) - int(specified)
    return {
        "finding": (
            f"The independent tally agrees at {counted} leaves."
            if delta == 0
            else f"The tally differs by {delta:+d} leaves: {counted} counted versus {specified} specified."
        )
    }


def _cases(rng, count):
    for ticket in rng.sample(tuple(TICKETS), count):
        leaves, profile, proof = TICKETS[ticket]
        stock, limit = PROFILES[profile]
        yield {
            "ticket": ticket,
            "profile": profile,
            "proof": proof,
            "leaves": leaves,
            "stock": stock,
            "max_loose": limit,
            "specified": leaves,
            "counted": TALLIES[proof],
        }


def _task(id, prompts, *steps):
    return Task(id, ((User(prompts), *steps),), _cases)


TICKET = Parameter(("ticket", "gather_job"))
PROFILE = Parameter(("profile", "fold_set"))
PROOF = Parameter(("proof", "bench_card"))
SCHEMA = Schema(
    "bookbinding_signature_gathering_remainder",
    (
        Tool(
            "ticket",
            ("read_gather_ticket", "gather_brief"),
            (
                "Read specified leaves and linked stock and proof records.",
                "Look up a gathering job and its references.",
            ),
            (TICKET,),
        ),
        Tool(
            "rules",
            ("read_signature_limits", "fold_stock"),
            (
                "Get permitted leaves per signature, available quantities and loose-leaf cap.",
                "Show the sizes, stock and remainder allowance for a fold set.",
            ),
            (PROFILE,),
        ),
        Tool(
            "plan",
            ("plan_signature_mix", "solve_gathering"),
            (
                "Find all minimum-remainder, then fewest-signature mixes; stock entries are leaves x capacity separated by /.",
                "Optimize a leaves x quantity stock list (slash separated), minimizing loose leaves then signatures; apply the loose cap or unknown.",
            ),
            (
                Parameter(("leaves", "target_leaves")),
                Parameter(("stock", "size_quantities")),
                Parameter(("max_loose", "remainder_cap")),
            ),
        ),
        Tool(
            "tally",
            ("read_bench_count", "proof_leaf_tally"),
            (
                "Read a bench proof's independently counted leaves.",
                "Get the hand tally recorded for a proof card.",
            ),
            (PROOF,),
        ),
        Tool(
            "difference",
            ("compare_leaf_counts", "check_gather_count"),
            (
                "Compare specified leaves with a separately counted total.",
                "Check a proof leaf tally against the job count.",
            ),
            (Parameter(("specified", "target")), Parameter(("counted", "observed"))),
        ),
    ),
    (
        _task(
            "plan_ticket",
            (
                "For {ticket}, find every best permitted mix: minimize leftover leaves, then number of signatures. Planning only.",
                "Work out the gathering for {ticket} from its limits. Fewest loose leaves first, fewest signatures second; keep ties.",
                "Can {ticket} fit its stock and loose-leaf limit? List all mixes tied on least remainder, then least signatures.",
            ),
            Call("ticket", ticket="{ticket}", save_as="job"),
            Call("rules", profile="{job.profile}", save_as="rules"),
            Call(
                "plan",
                leaves="{job.leaves}",
                stock="{rules.stock}",
                max_loose="{rules.max_loose}",
            ),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "verify_ticket",
            (
                "Check the actual proof leaf tally against ticket {ticket}; don't treat its specified count as a measurement.",
                "Did the proof for {ticket} come out with the specified number of leaves? Compare both records.",
                "Reconcile {ticket}'s required leaves with the hand count on its linked proof card.",
            ),
            Call("ticket", ticket="{ticket}", save_as="job"),
            Call("tally", proof="{job.proof}", save_as="bench"),
            Call("difference", specified="{job.leaves}", counted="{bench.counted}"),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "stock_only",
            (
                "What stock mix limits does fold set {profile} have? I don't have a job size yet, so no plan.",
                "Before I give you a leaf count, tell me the allowed capacities and remainder cap for {profile}.",
                "Read {profile}'s permitted signature sizes, quantities and loose-leaf cap; don't pick a mix.",
            ),
            Call("rules", profile="{profile}"),
            Assistant(
                (
                    "Stock (leaves × available): {result.stock}; loose-leaf cap: {result.max_loose}. No mix selected.",
                )
            ),
        ),
        _task(
            "plan_supplied_stock",
            (
                "Plan {leaves} leaves from {stock} (leaves x qty), cap {max_loose}. Minimize leftovers, then signatures; keep ties.",
                "With {stock} in leaves x qty and loose cap {max_loose}, find best mixes for {leaves} leaves by remainder, then signature count.",
                "Use stock {stock} (leaves x qty), target {leaves}, max loose {max_loose}. Give every mix tied on remainder, then signature count.",
            ),
            Call("plan", leaves="{leaves}", stock="{stock}", max_loose="{max_loose}"),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "proof_only",
            (
                "How many leaves were hand-counted on proof {proof}? I don't have the specified count to compare.",
                "Read the bench tally on {proof}; report the observation, not a correctness judgment.",
                "Just give me the observed leaf count for proof card {proof}. Don't infer that the gathering is correct.",
            ),
            Call("tally", proof="{proof}"),
            Assistant(
                (
                    "The bench tally is {result.counted} leaves; that alone doesn't verify the gathering.",
                )
            ),
        ),
        _task(
            "compare_supplied_counts",
            (
                "The job specifies {specified} leaves and the proof count is {counted}. Do they agree?",
                "Compare the hand count of {counted} leaves with the target of {specified}. Give any difference.",
                "For my count check: {specified} required, {counted} physically counted. Reconcile them.",
            ),
            Call("difference", specified="{specified}", counted="{counted}"),
            Assistant(("{result.finding}",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("ticket", _ticket),
        ("rules", _rules),
        ("plan", _plan),
        ("tally", _tally),
        ("difference", _difference),
    )
}
