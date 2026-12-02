"""Evaluate fictional lineup swaps against explicit re-entry and stoppage rules."""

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


_BRANCHES = ("eligible", "unverified", "live", "reentry_denied")


def _fixtures():
    rng = Random(24391)
    branches = list(_BRANCHES) * 250
    rng.shuffle(branches)
    for number, branch in zip(
        rng.sample(range(1000, 10000), len(branches)), branches, strict=True
    ):
        outgoing, incoming = (f"P{n}" for n in rng.sample(range(1, 25), 2))
        if branch == "unverified":
            phase = rng.choice(("stopped", "stopped", "live"))
        else:
            phase = "live" if branch == "live" else "stopped"
        exits = rng.choice((1, 2) if branch == "reentry_denied" else (0, 0, 1, 2))
        if branch == "reentry_denied":
            returns = "not allowed"
        elif branch == "eligible" and exits:
            returns = "allowed"
        else:
            returns = rng.choice(("allowed", "not allowed"))
        entry = "returning" if exits else "unused"
        if branch == "unverified":
            observer = rng.choice(("unused" if exits else "returning", "unrecorded"))
        else:
            observer = entry
        yield f"S{number}", (outgoing, incoming, phase, exits, returns, entry, observer)


FIXTURES = dict(_fixtures())


def _lineup(match):
    outgoing, incoming, phase, _, _, entry, _ = FIXTURES[match]
    return {"active": outgoing, "bench": incoming, "phase": phase, "entry": entry}


def _rules(match):
    return {"window": "stopped play only", "returns": FIXTURES[match][4]}


def _marshal(match, player):
    _, incoming, _, _, _, _, observer = FIXTURES[match]
    return {"entry": observer if player == incoming else "unrecorded"}


def _history(match):
    _, incoming, _, exits, _, _, _ = FIXTURES[match]
    return {"player": incoming, "prior_exits": exits}


def _outcome(fixture):
    _, _, phase, _, returns, entry, observer = fixture
    if observer != entry:
        return "unverified"
    if phase == "live":
        return "live"
    if entry == "returning" and returns == "not allowed":
        return "reentry_denied"
    return "eligible"


def _preview(match, outgoing, incoming):
    fixture = FIXTURES[match]
    if (outgoing, incoming) != fixture[:2] or _outcome(fixture) != "eligible":
        return {"status": "not previewed"}
    return {"now_active": incoming, "now_benched": outgoing}


def _cases(rng, count, *, branch=None):
    matches = [
        match
        for match, fixture in FIXTURES.items()
        if branch is None or _outcome(fixture) == branch
    ]
    for match in rng.sample(matches, count):
        yield {"match": match}


MATCH = Parameter(("match", "fixture_ref"))
LINEUP = Call("lineup", match="{match}", save_as="lineup")
RULES = Call("rules", match="{match}", save_as="rules")
PREVIEW = User(
    (
        "For {match}, check the next planned swap against the rules and the marshal's bench record. Show the new lineup only if eligible, as a dry run.",
        "Can the nominated bench player go in on {match}? Verify the roster with the marshal and use the match rules. Preview the swap only if legal; don't change the lineup.",
        "On {match}, cross-check the proposed incoming player's entry status and apply the rules. If the swap is allowed, tell me who would be active and benched. No actual substitution.",
    )
)


def _preview_task(branch):
    trace = (
        PREVIEW,
        LINEUP,
        RULES,
        Call("marshal", match="{match}", player="{lineup.bench}", save_as="marshal"),
    )
    if branch == "eligible":
        trace += (
            Call(
                "preview",
                match="{match}",
                outgoing="{lineup.active}",
                incoming="{lineup.bench}",
            ),
            Assistant(
                (
                    "Eligible dry run: {result.now_active} would enter and {result.now_benched} would go to the bench. Nothing changed.",
                )
            ),
        )
    else:
        reply = {
            "unverified": "For {lineup.bench}, the lineup says {lineup.entry}; the marshal says {marshal.entry}. Without agreement I won't preview the swap.",
            "live": "Play is live and the substitution window is stopped play only. No swap preview.",
            "reentry_denied": "Both records show {lineup.bench} is returning; this match doesn't allow re-entry. No swap preview.",
        }[branch]
        trace += (Assistant((reply,)),)
    return Task(f"preview_{branch}", (trace,), partial(_cases, branch=branch))


SCHEMA = Schema(
    id="sports_substitution_eligibility_state",
    offer_all_tools=True,
    tools=(
        Tool(
            "lineup",
            ("read_proposed_swap", "get_lineup_queue"),
            (
                "Read the queued swap, play phase and bench entry status.",
                "Get nominated active and bench players plus current phase.",
            ),
            (MATCH,),
        ),
        Tool(
            "rules",
            ("read_swap_rules", "get_reentry_policy"),
            (
                "Read substitution window and return rules.",
                "Get fixture rules for when players can enter or return.",
            ),
            (MATCH,),
        ),
        Tool(
            "marshal",
            ("read_marshal_bench_sheet", "get_independent_entry_status"),
            (
                "Read the marshal's separate bench status for one player.",
                "Get an independent observation of whether the player has already played.",
            ),
            (MATCH, Parameter(("player", "bench_player"))),
        ),
        Tool(
            "history",
            ("read_prior_exits", "get_substitution_history"),
            (
                "Count prior exits for the nominated bench player.",
                "Get the queued entrant's exit history, not an eligibility decision.",
            ),
            (MATCH,),
        ),
        Tool(
            "preview",
            ("preview_lineup_swap", "sandbox_substitution"),
            (
                "Dry-run an eligible swap; never write a lineup.",
                "Show resulting roles after a corroborated legal substitution.",
            ),
            (
                MATCH,
                Parameter(("outgoing", "active_player")),
                Parameter(("incoming", "entrant")),
            ),
        ),
    ),
    tasks=(
        *(_preview_task(branch) for branch in _BRANCHES),
        Task(
            "queued_only",
            (
                (
                    User(
                        (
                            "What's the queued substitution for {match}? I don't want it enacted or assessed.",
                            "Read the proposed outgoing and incoming players and the current phase on {match}.",
                            "Just look at {match}'s lineup queue; who is active, who is nominated, and is play stopped?",
                        )
                    ),
                    LINEUP,
                    Assistant(
                        (
                            "Proposed: {lineup.active} off, {lineup.bench} on. Play is {lineup.phase}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rules_only",
            (
                (
                    User(
                        (
                            "Which substitution window and re-entry rules does {match} use?",
                            "For {match}, read the policy, not the current swap. When can players enter, and can they return?",
                            "Can you look up {match}'s timing and re-entry rules without applying them to anyone?",
                        )
                    ),
                    RULES,
                    Assistant(("Window: {rules.window}. Re-entry: {rules.returns}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "prior_exits",
            (
                (
                    User(
                        (
                            "How many times has {match}'s nominated entrant previously come off? No swap recommendation.",
                            "Give me the exit count for the queued bench player on {match}, not their eligibility.",
                            "I need the substitution history count for the next player coming in on {match}.",
                        )
                    ),
                    Call("history", match="{match}"),
                    Assistant(
                        (
                            "{result.player} has {result.prior_exits} prior exits in this match.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "lineup": (direct_case, _lineup),
    "rules": (direct_case, _rules),
    "marshal": (direct_case, _marshal),
    "history": (direct_case, _history),
    "preview": (direct_case, _preview),
}
