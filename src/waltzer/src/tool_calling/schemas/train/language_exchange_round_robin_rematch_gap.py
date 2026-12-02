"""Preview capacity-constrained conversation rounds without breaking ties."""

from functools import partial
from itertools import combinations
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
    rng = Random(912684)
    rounds, histories = {}, {}
    keys = rng.sample(range(1000, 9999), 1200)
    for number, ledger in zip(keys[::2], keys[1::2], strict=True):
        size = rng.choice((3, 4, 4, 4))
        roster = tuple(
            sorted(
                rng.sample(
                    ("Ada", "Bo", "Cleo", "Dev", "Eli", "Flo", "Gus", "Hana"), size
                )
            )
        )
        seats = rng.choice(((2, 2), (2, 2), (2, 2), (1, 3), (1, 2)))
        gap = rng.randint(2, 4)
        last = {
            pair: rng.randint(1, 6)
            for pair in combinations(roster, 2)
            if rng.random() < 0.76
        }
        # The observation can include walk-ins or miss registrations.
        door_count = size - rng.choice((0, 0, 0, 1)) + rng.choice((0, 0, 0, 1))
        rounds[f"R{number}"] = (roster, seats, f"H{ledger}", gap, door_count)
        histories[f"H{ledger}"] = (roster, last)
    return rounds, histories


ROUNDS, HISTORIES = _catalog()


def _roster(round_id):
    roster, seats, history, gap, _ = ROUNDS[round_id]
    return {
        "people": ", ".join(roster),
        "registered": len(roster),
        "seats": "+".join(map(str, seats)),
        "history": history,
        "gap": gap,
    }


def _history(history):
    _, last = HISTORIES[history]
    return {
        "ages": ", ".join(f"{a}/{b}: {age}" for (a, b), age in last.items()) or "none"
    }


def _placements(round_id, history, gap):
    roster, seats, recorded_history, _, _ = ROUNDS[round_id]
    if recorded_history != history:
        raise ValueError("History does not belong to this round")
    if sum(seats) != len(roster):
        return None, ()
    _, last = HISTORIES[history]
    scored = []
    for first in combinations(roster, seats[0]):
        second = tuple(person for person in roster if person not in first)
        if seats[0] == seats[1] and first > second:
            continue
        # A pair whose last meeting was exactly gap rounds ago satisfies the gap.
        cost = sum(
            last.get(pair, gap) < gap
            for group in (first, second)
            for pair in combinations(group, 2)
        )
        scored.append((cost, " + ".join("/".join(group) for group in (first, second))))
    best = min(cost for cost, _ in scored)
    return best, tuple(plan for cost, plan in scored if cost == best)


def _preview(round_id, history, gap):
    best, plans = _placements(round_id, history, int(gap))
    return {"short_gaps": best, "plans": "; ".join(plans) or "none"}


def _pair(history, first, second):
    _, last = HISTORIES[history]
    return {"age": last.get(tuple(sorted((first, second))), "not recorded")}


def _door(round_id):
    return {"count": ROUNDS[round_id][-1]}


def _cases(rng, count, *, outcome=None, census=None, pair_status=None):
    pool = []
    for round_id, (_, _, history, gap, door_count) in ROUNDS.items():
        roster, last = HISTORIES[history]
        if outcome is not None:
            best, plans = _placements(round_id, history, gap)
            status = (
                "no_fit"
                if best is None
                else "repeat"
                if best
                else "tie"
                if len(plans) > 1
                else "unique"
            )
            if status != outcome:
                continue
        if census is not None and (door_count == len(roster)) != census:
            continue
        pairs = tuple(
            pair
            for pair in combinations(roster, 2)
            if pair_status is None or (pair in last) == pair_status
        )
        if pairs:
            pool.append((round_id, history, pairs))
    for _ in range(count):
        round_id, history, pairs = rng.choice(pool)
        first, second = rng.choice(pairs)
        yield {
            "round_id": round_id,
            "history": history,
            "first": first,
            "second": second,
        }


ROUND = Parameter(("round_id", "round"))
HISTORY = Parameter(("history", "pair_log"))
ROSTER = Call("roster", round_id="{round_id}", save_as="setup")
PREVIEW_PROMPTS = User(
    (
        "Preview round {round_id}: fill every group exactly and minimize pairs meeting sooner than the saved gap. Show all best plans; don't book.",
        "How could {round_id} fill its groups using the configured rematch gap? Give every minimum-violation plan, no bookings.",
        "For {round_id}, what are the fullest valid placements (exact sizes) with the fewest too-soon rematches? Preview all ties only.",
    )
)
CENSUS_PROMPTS = User(
    (
        "For {round_id}, does the independent door tally agree with the registration roster? Leave both unchanged.",
        "Compare the actual door count with the sign-ups for {round_id}, without adjusting either.",
        "Check sign-up headcount against the door tally in {round_id}; just report whether they agree.",
    )
)
PAIR_PROMPTS = User(
    (
        "How many rounds ago were {first} and {second} last in a group together in {history}?",
        "Check {history} just for {first} and {second}: when was their last pairing, in rounds ago?",
        "I only need the last recorded pairing age for {first}/{second} in {history}.",
    )
)

SCHEMA = Schema(
    id="language_exchange_round_robin_rematch_gap",
    tools=(
        Tool(
            "roster",
            ("round_roster", "group_setup"),
            (
                "Read registrations, seat sizes, and rematch rule.",
                "Fetch round headcount basis, capacities, log ID and gap.",
            ),
            (ROUND,),
        ),
        Tool(
            "history",
            ("pair_history", "recent_pair_log"),
            (
                "List all recorded pairing ages in a log.",
                "Read each pair's last meeting, in rounds ago.",
            ),
            (HISTORY,),
        ),
        Tool(
            "preview",
            ("preview_round_groups", "minimize_rematches"),
            (
                "Preview every exact-size grouping with fewest pairs below the gap.",
                "Find all minimum short-gap plans; does not book.",
            ),
            (ROUND, HISTORY, Parameter(("gap", "min_rounds"))),
        ),
        Tool(
            "pair",
            ("lookup_last_pairing", "pair_age"),
            (
                "Read the last recorded meeting age for one pair.",
                "Find a single pair in the history log.",
            ),
            (
                HISTORY,
                Parameter(("first", "person_a")),
                Parameter(("second", "person_b")),
            ),
        ),
        Tool(
            "door",
            ("round_door_tally", "count_arrivals"),
            (
                "Read the independent door headcount.",
                "Fetch observed arrivals, not registrations.",
            ),
            (ROUND,),
        ),
    ),
    tasks=(
        *(
            Task(
                outcome,
                (
                    (
                        PREVIEW_PROMPTS,
                        ROSTER,
                        Call(
                            "preview",
                            round_id="{round_id}",
                            history="{setup.history}",
                            gap="{setup.gap}",
                        ),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, outcome=outcome),
            )
            for outcome, reply in (
                (
                    "unique",
                    "The only zero-short-gap plan is {result.plans}. Nothing was booked.",
                ),
                (
                    "tie",
                    "These plans tie at zero short-gap pairs: {result.plans}. None was selected.",
                ),
                (
                    "repeat",
                    "Every feasible plan has a too-soon rematch. Minimum short-gap pairs: {result.short_gaps}. All minimum plans: {result.plans}. Nothing was booked.",
                ),
                (
                    "no_fit",
                    "No plan fills the specified {setup.seats} seats with the registered group; relaxing the gap won't fix the capacity mismatch.",
                ),
            )
        ),
        Task(
            "history_only",
            (
                (
                    User(
                        (
                            "Read the recorded pair ages in {history}; I'm not asking for a new round plan.",
                            "Show all last meetings in {history} in rounds ago. No grouping yet.",
                            "Before we decide about a rematch rule, what was logged in {history}?",
                        )
                    ),
                    Call("history", history="{history}"),
                    Assistant(("Recorded pairing ages in rounds: {result.ages}.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"pair_{known}",
                (
                    (
                        PAIR_PROMPTS,
                        Call(
                            "pair",
                            history="{history}",
                            first="{first}",
                            second="{second}",
                        ),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, pair_status=known),
            )
            for known, reply in (
                (True, "Their last pairing was {result.age} rounds ago."),
                (
                    False,
                    "No pairing for them is recorded in that log; it doesn't prove they never met.",
                ),
            )
        ),
        *(
            Task(
                f"census_{agrees}",
                (
                    (
                        CENSUS_PROMPTS,
                        ROSTER,
                        Call("door", round_id="{round_id}"),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, census=agrees),
            )
            for agrees, reply in (
                (
                    True,
                    "They agree: {setup.registered} registered and the door tally is {result.count}.",
                ),
                (
                    False,
                    "They differ: {setup.registered} registered, but the door tally is {result.count}. Neither record was changed.",
                ),
            )
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "roster": (direct_case, _roster),
    "history": (direct_case, _history),
    "preview": (direct_case, _preview),
    "pair": (direct_case, _pair),
    "door": (direct_case, _door),
}
