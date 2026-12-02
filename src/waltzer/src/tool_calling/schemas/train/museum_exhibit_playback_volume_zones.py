"""Calculate an exhibit player's volume cap from nearby playback and zone rules."""

from functools import partial
from hashlib import blake2s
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


def _cap(normal, shared, adjacent):
    return shared if any(state == "playing" for _, state in adjacent) else normal


def _receipt(player, percent):
    return blake2s(f"{player}:{percent}".encode(), digest_size=6).hexdigest()


def _catalog():
    rng = Random(269561)
    policies, snapshots, samples = {}, {}, {}
    refs = iter(rng.sample(range(0x100000, 0x1000000), 28000))
    for _ in range(7000):
        player, snapshot, left, right = (f"{next(refs):06x}" for _ in range(4))
        normal = rng.randrange(50, 86, 5)
        shared = rng.randrange(30, normal, 5)
        adjacent = tuple(
            (neighbor, rng.choice(("playing", "paused", "idle")))
            for neighbor in (left, right)
        )
        requested = rng.randrange(25, 86, 5)
        receipt = _receipt(player, requested)
        previous = rng.randrange(25, 86, 5)
        applied = rng.randrange(5) != 0
        policies[player] = (normal, shared, snapshot, requested, receipt)
        snapshots[snapshot] = adjacent
        if requested <= _cap(normal, shared, adjacent):
            samples[player, receipt] = requested if applied else previous
    return policies, snapshots, samples


POLICIES, SNAPSHOTS, SAMPLES = _catalog()


def _policy(player):
    normal, shared, snapshot, _, _ = POLICIES[player]
    return {
        "alone_max_pct": normal,
        "if_neighbor_playing_max_pct": shared,
        "adjacent_snapshot": snapshot,
    }


def _adjacent(snapshot):
    return dict(SNAPSHOTS[snapshot])


def _set_level(player, percent):
    normal, shared, snapshot, requested, receipt = POLICIES[player]
    try:
        level = int(percent)
    except ValueError:
        return {"status": "expected a whole percent"}
    if not 0 <= level <= _cap(normal, shared, SNAPSHOTS[snapshot]):
        return {"status": "outside cap"}
    if level != requested or (player, receipt) not in SAMPLES:
        return {"status": "no recorded command for this level"}
    return {"status": "accepted", "receipt": receipt}


def _sample(player, receipt):
    return {"percent": SAMPLES.get((player, receipt))}


def _nearby(player):
    snapshot = POLICIES[player][2]
    return {"players": ", ".join(neighbor for neighbor, _ in SNAPSHOTS[snapshot])}


def _outcome(player):
    normal, shared, snapshot, requested, receipt = POLICIES[player]
    cap = _cap(normal, shared, SNAPSHOTS[snapshot])
    if requested > cap:
        return "over_cap"
    if SAMPLES[player, receipt] != requested:
        return "meter_differs"
    return "at_cap" if requested == cap else "below_cap"


def _cases(rng, count, *, outcome=None, shared_rule=None, has_sample=False):
    pool = [
        player
        for player, (normal, shared, snapshot, _, receipt) in POLICIES.items()
        if (outcome is None or _outcome(player) == outcome)
        and (
            shared_rule is None
            or (_cap(normal, shared, SNAPSHOTS[snapshot]) == shared) == shared_rule
        )
        and (not has_sample or (player, receipt) in SAMPLES)
    ]
    for player in rng.sample(pool, count):
        normal, shared, snapshot, requested, receipt = POLICIES[player]
        adjacent = SNAPSHOTS[snapshot]
        yield {
            "player": player,
            "snapshot": snapshot,
            "target": requested,
            "receipt": receipt,
            "cap": _cap(normal, shared, adjacent),
            "near_status": "; ".join(
                f"{neighbor} {state}" for neighbor, state in adjacent
            ),
        }


PLAYER = Parameter(("player", "exhibit_player"))
SNAPSHOT = Parameter(("snapshot", "adjacent_status_ref"))
RECEIPT = Parameter(("receipt", "command_ref"))
POLICY = Call("policy", player="{player}", save_as="rule")
ADJACENT = Call("adjacent", snapshot="{rule.adjacent_snapshot}", save_as="near")
REPORT = User(
    (
        "What's the loudest {player} is allowed to run right now? Read the adjacent players but don't adjust anything.",
        "Given who's playing near {player}, tell me its current volume ceiling. This is a check only.",
        "Calculate the permitted max level for {player} using its zone rule and current neighboring playback. No changes yet.",
    )
)
CHANGE = User(
    (
        "Set only {player} to {target}% if neighboring playback rules allow it. Check the actual level afterward; if it's over the cap, leave it alone.",
        "For {player} only, apply {target}% if permitted now and confirm it from the meter. If that level is not permitted, don't adjust anything.",
        "Can you set {player} to exactly {target}% and verify the output? Don't do it if the active adjoining players make that level too loud.",
    )
)
CHANGE_REPLIES = {
    "over_cap": "I left {player} unchanged. The zone currently allows at most {cap}%, below the requested {target}%.",
    "below_cap": "The cap is {cap}%, and the meter confirms {player} at {sample.percent}%. Only {player} received a volume command.",
    "at_cap": "{target}% is allowed exactly at the cap. The meter confirms {sample.percent}% on {player}; no command was sent to its neighbors.",
    "meter_differs": "{target}% is within the {cap}% cap, and {player} accepted the command, but its meter shows {sample.percent}%. I can't confirm the requested level.",
}


def _change_task(outcome):
    trace = (CHANGE, POLICY, ADJACENT)
    if outcome != "over_cap":
        trace += (
            Call("set", player="{player}", percent="{target}", save_as="command"),
            Call(
                "sample",
                player="{player}",
                receipt="{command.receipt}",
                save_as="sample",
            ),
        )
    return Task(
        f"change_{outcome}",
        (trace + (Assistant((CHANGE_REPLIES[outcome],)),),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="museum_exhibit_playback_volume_zones",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_volume_zone_policy", "get_player_volume_rule"),
            (
                "Read both volume caps and the adjacent playback snapshot ref.",
                "Get the limits for quiet and playing neighbors and the status key.",
            ),
            (PLAYER,),
        ),
        Tool(
            "adjacent",
            ("read_adjacent_playback", "inspect_neighbor_player_states"),
            (
                "Read playback state for each adjacent player.",
                "Get neighboring players' states from the zone snapshot.",
            ),
            (SNAPSHOT,),
        ),
        Tool(
            "set",
            ("set_exhibit_player_volume", "request_player_level"),
            (
                "Request the player's recorded target as a whole percent, subject to the current cap. Acceptance returns a meter receipt.",
                "Submit only the recorded target for one player if the current cap allows it. Use the returned receipt to check the measured level.",
            ),
            (PLAYER, Parameter(("percent", "volume_pct"))),
        ),
        Tool(
            "sample",
            ("read_output_meter", "verify_player_volume"),
            (
                "Read the measured player level for a command receipt.",
                "Get the reported volume for a player and operation after the command.",
            ),
            (PLAYER, RECEIPT),
        ),
        Tool(
            "nearby",
            ("list_adjacent_players", "get_zone_player_neighbors"),
            (
                "List the adjacent player IDs, without reading live status.",
                "Get the configured neighboring players for one exhibit player.",
            ),
            (PLAYER,),
        ),
    ),
    tasks=(
        Task(
            "cap_with_playback",
            (
                (
                    REPORT,
                    POLICY,
                    ADJACENT,
                    Assistant(
                        (
                            "The cap for {player} is {cap}% because at least one adjacent player is playing. No changes made.",
                        )
                    ),
                ),
            ),
            partial(_cases, shared_rule=True),
        ),
        Task(
            "cap_without_playback",
            (
                (
                    REPORT,
                    POLICY,
                    ADJACENT,
                    Assistant(
                        (
                            "The cap for {player} is {cap}% because none of its adjacent players is playing. No changes made.",
                        )
                    ),
                ),
            ),
            partial(_cases, shared_rule=False),
        ),
        *(_change_task(outcome) for outcome in CHANGE_REPLIES),
        Task(
            "neighbor_states_only",
            (
                (
                    User(
                        (
                            "Which adjacent players are playing in snapshot {snapshot}? Just read it for now.",
                            "Show each player's playback state on adjacent snapshot {snapshot}, without changing levels.",
                            "Read the neighboring playback snapshot {snapshot}; I haven't decided on a volume yet.",
                        )
                    ),
                    Call("adjacent", snapshot="{snapshot}"),
                    Assistant(("Snapshot {snapshot}: {near_status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "measure_existing_command",
            (
                (
                    User(
                        (
                            "What level did the meter see on {player} for receipt {receipt}? Don't send a command.",
                            "Check the actual output reading after operation {receipt} on {player}.",
                            "For {player}, pull the recorded meter percent for {receipt}, not the requested volume.",
                        )
                    ),
                    Call("sample", player="{player}", receipt="{receipt}"),
                    Assistant(
                        (
                            "The meter recorded {result.percent}% on {player} for {receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, has_sample=True),
        ),
        Task(
            "adjacent_roster_only",
            (
                (
                    User(
                        (
                            "Which players count as adjacent to {player}? I just need their IDs.",
                            "List the neighboring players configured for {player}; don't read or change volumes.",
                            "Who shares the acoustic boundary with {player}? Just pull the player roster.",
                        )
                    ),
                    Call("nearby", player="{player}"),
                    Assistant(("The adjacent players are {result.players}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "adjacent": (direct_case, _adjacent),
    "set": (direct_case, _set_level),
    "sample": (direct_case, _sample),
    "nearby": (direct_case, _nearby),
}
