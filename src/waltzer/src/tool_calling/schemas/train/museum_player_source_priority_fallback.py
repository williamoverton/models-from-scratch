"""Resolve a player's approved source priority against independent readiness."""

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


SOURCES = ("local", "network", "standby")


def _eligible(order, approved, health):
    return next(
        (
            source
            for source in order
            if source in approved and health[source] == "ready"
        ),
        None,
    )


def _catalog():
    rng = Random(830611)
    configs, monitors, receipts, labels = {}, {}, {}, {}
    refs = iter(rng.sample(range(0x100000, 0x1000000), 30000))
    for _ in range(6000):
        player, monitor = (f"{next(refs):06x}" for _ in range(2))
        order = tuple(rng.sample(SOURCES, len(SOURCES)))
        approved = frozenset(source for source in SOURCES if rng.randrange(5) < 4)
        health = {
            source: rng.choice(("ready", "ready", "offline", "warming"))
            for source in SOURCES
        }
        old_input = rng.choice(SOURCES)
        operations = {}
        for source in SOURCES:
            receipt = f"{next(refs):06x}"
            if source in approved and health[source] == "ready":
                operations[source] = receipt
                receipts[receipt] = (player, source if rng.randrange(5) else old_input)
        configs[player] = (order, approved, monitor, operations)
        labels[player] = dict(
            zip(SOURCES, rng.sample(("A1", "A2", "B1", "B2", "C1", "C2"), len(SOURCES)))
        )
        monitors[monitor] = health
    return configs, monitors, receipts, labels


CONFIGS, MONITORS, RECEIPTS, LABELS = _catalog()


def _policy(player):
    order, approved, monitor, _ = CONFIGS[player]
    return {
        "priority": " > ".join(order),
        "approved": ", ".join(sorted(approved)) or "none",
        "monitor": monitor,
    }


def _health(monitor):
    return MONITORS[monitor]


def _switch(player, source):
    _, _, _, operations = CONFIGS[player]
    if source not in operations:
        return {"status": "rejected"}
    return {"status": "accepted", "receipt": operations[source]}


def _input(player, receipt):
    observed = RECEIPTS.get(receipt)
    if observed is None or observed[0] != player:
        return {"source": "not recorded"}
    return {"source": observed[1]}


def _selected(player):
    order, approved, monitor, _ = CONFIGS[player]
    return _eligible(order, approved, MONITORS[monitor])


def _activation_outcome(player):
    source = _selected(player)
    if source is None:
        return "no_eligible"
    order, _, _, operations = CONFIGS[player]
    if RECEIPTS[operations[source]][1] != source:
        return "readback_differs"
    return f"rank_{order.index(source) + 1}"


def _cases(rng, count, *, activation=None, eligible=None):
    pool = [
        player
        for player in CONFIGS
        if (activation is None or _activation_outcome(player) == activation)
        and (eligible is None or (_selected(player) is not None) == eligible)
    ]
    for player in rng.sample(pool, count):
        _, _, monitor, operations = CONFIGS[player]
        source = _selected(player)
        yield {
            "player": player,
            "monitor": monitor,
            "receipt": operations.get(source),
            "pick": source,
            "feed": rng.choice(SOURCES),
        }


PLAYER = Parameter(("player", "exhibit_player"))
SOURCE = Parameter(("source", "input_feed"))
MONITOR = Parameter(("monitor", "feed_monitor"))
RECEIPT = Parameter(("receipt", "switch_ref"))
POLICY = Call("policy", player="{player}", save_as="policy")
HEALTH = Call("health", monitor="{policy.monitor}", save_as="health")
ACTIVATE = User(
    (
        "On {player}, switch to the first source in its configured priority that is both approved and ready. Then verify the live route.",
        "Pick the highest-priority approved ready feed for {player}, activate it and check what the player actually took.",
        "Change only {player} to its first eligible feed in priority order, and confirm the actual input. Skip feeds that aren't approved or aren't ready.",
    )
)
RECOMMEND = User(
    (
        "Which feed should {player} use under its approved priority and current availability? Don't switch it.",
        "Check priority, approval and readiness on {player} and tell me the first eligible source. No changes.",
        "Recommend a source for {player} from the configured order; it must be approved and ready. Leave the live input alone.",
    )
)
NO_ELIGIBLE = (
    "None of {player}'s approved sources are ready. I didn't switch the input."
)


def _activate_task(outcome):
    trace = (ACTIVATE, POLICY, HEALTH)
    if outcome == "no_eligible":
        reply = NO_ELIGIBLE
    else:
        trace += (
            Call("switch", player="{player}", source="{pick}", save_as="switch"),
            Call(
                "input",
                player="{player}",
                receipt="{switch.receipt}",
                save_as="observed",
            ),
        )
        if outcome == "readback_differs":
            reply = "{pick} was the first approved ready source. The switch was accepted, but the route monitor still reports {observed.source}, so I can't confirm {pick} is live."
        else:
            reply = "{pick} was the first approved ready source for {player}, and the route monitor confirms {observed.source} is live."
    return Task(
        f"activate_{outcome}",
        (trace + (Assistant((reply,)),),),
        partial(_cases, activation=outcome),
    )


SCHEMA = Schema(
    id="museum_player_source_priority_fallback",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_player_source_policy", "get_input_priority_and_approval"),
            (
                "Read source order, approval list and monitor ref.",
                "Get configured feed priority and approved feeds, with the health monitor key.",
            ),
            (PLAYER,),
        ),
        Tool(
            "health",
            ("read_feed_readiness", "inspect_source_monitor"),
            (
                "Read readiness for each feed on the monitor.",
                "Report current readiness, including feeds not approved for use.",
            ),
            (MONITOR,),
        ),
        Tool(
            "switch",
            ("switch_player_input", "activate_player_source"),
            (
                "Request a source switch on one player; return an acceptance receipt.",
                "Submit a feed change for one player and return its operation key.",
            ),
            (PLAYER, SOURCE),
        ),
        Tool(
            "input",
            ("read_live_route_sample", "verify_player_input"),
            (
                "Read the route monitor's actual input for a switch receipt.",
                "Get the observed player input associated with the operation.",
            ),
            (PLAYER, RECEIPT),
        ),
        Tool(
            "label",
            ("read_feed_patch_label", "lookup_source_cable_tag"),
            (
                "Read the patch-panel label for a player's feed.",
                "Look up the physical cable tag for a player and source.",
            ),
            (PLAYER, SOURCE),
        ),
    ),
    tasks=(
        *(
            _activate_task(outcome)
            for outcome in (
                "rank_1",
                "rank_2",
                "rank_3",
                "no_eligible",
                "readback_differs",
            )
        ),
        Task(
            "recommend_eligible",
            (
                (
                    RECOMMEND,
                    POLICY,
                    HEALTH,
                    Assistant(
                        (
                            "{pick} is the first approved ready source for {player}. I left the live input alone.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "recommend_none",
            ((RECOMMEND, POLICY, HEALTH, Assistant((NO_ELIGIBLE,))),),
            partial(_cases, eligible=False),
        ),
        Task(
            "read_health",
            (
                (
                    User(
                        (
                            "What's ready according to monitor {monitor}? This is diagnostics only.",
                            "Read the source status on monitor {monitor}; don't select a feed.",
                            "Show each feed's readiness on {monitor}, regardless of approvals.",
                        )
                    ),
                    Call("health", monitor="{monitor}"),
                    Assistant(
                        (
                            "Monitor {monitor}: local {result.local}, network {result.network}, standby {result.standby}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_route_sample",
            (
                (
                    User(
                        (
                            "What input did the hardware report for {player} after switch receipt {receipt}?",
                            "Check the measured route for {player} against operation {receipt}; don't switch it again.",
                            "For receipt {receipt}, read the actual input on {player}, not the requested one.",
                        )
                    ),
                    Call("input", player="{player}", receipt="{receipt}"),
                    Assistant(
                        (
                            "The route monitor recorded {result.source} on {player} for {receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "physical_patch_label",
            (
                (
                    User(
                        (
                            "Which patch-panel label is the {feed} feed on {player}? I'm tracing the cable, not switching it.",
                            "Give me the cable tag for {player}'s {feed} feed. Leave the live route alone.",
                            "Look up the physical patch label for the {feed} source on {player}.",
                        )
                    ),
                    Call("label", player="{player}", source="{feed}"),
                    Assistant(
                        (
                            "{player}'s {feed} feed is labeled {result.label} at the patch panel.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)


def _label(player, source):
    return {"label": LABELS[player][source]}


SIMULATIONS = {
    "policy": (direct_case, _policy),
    "health": (direct_case, _health),
    "switch": (direct_case, _switch),
    "input": (direct_case, _input),
    "label": (direct_case, _label),
}
