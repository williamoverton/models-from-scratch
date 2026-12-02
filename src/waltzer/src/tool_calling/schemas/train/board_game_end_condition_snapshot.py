"""Separate the end trigger, closeout turns and certified final standings."""

from itertools import combinations, product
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


_PLAYERS = ("Ari", "Bea", "Cai", "Dee", "Eli", "Fay", "Gia", "Hal")
_OUTCOMES = (
    "no_trigger",
    "turns_due",
    "uncertified",
    "outright",
    "shared",
    "gallery_tie",
)
_FINAL = frozenset(("outright", "shared", "gallery_tie"))


def _fixture():
    rng = Random("tile garden closeout fixtures")
    display_rng = Random("tile garden scoreboard notices")
    specs = tuple(product(range(3, 25), combinations(_PLAYERS, 3), range(20, 43)))
    ids = iter(rng.sample(range(0x100000, 0xFFFFFF), 6 * 280 * 2))
    tables, snapshots = {}, {}
    for outcome in _OUTCOMES:
        for round_number, players, lead in rng.sample(specs, 280):
            table, snapshot = (f"{prefix}{next(ids):06X}" for prefix in "GS")
            triggered = outcome != "no_trigger"
            turns = rng.randrange(1, 8) if outcome == "turns_due" else 0
            score_round = round_number
            locked = True
            if outcome == "uncertified":
                if rng.randrange(2):
                    score_round -= 1
                else:
                    locked = False
            variant = {"shared": "classic", "gallery_tie": "gallery"}.get(
                outcome
            ) or rng.choice(("classic", "gallery"))
            order = rng.sample(players, 3)
            place_points = [
                lead,
                lead - rng.randrange(1, 8),
                lead - rng.randrange(8, 14),
            ]
            if outcome in ("shared", "gallery_tie") or (
                outcome not in _FINAL and rng.randrange(2)
            ):
                place_points[1] = lead
            elif rng.randrange(2):
                place_points[2] = place_points[1]
            scores = dict(zip(order, place_points))
            counts = {player: rng.randrange(2, 10) for player in players}
            # The display is a separate cached feed, not a rendering of the live closeout.
            tables[table] = {
                "outcome": outcome,
                "mode": variant,
                "round": str(round_number),
                "trigger": rng.choice(("path complete", "tiles exhausted"))
                if triggered
                else "none",
                "turns": str(turns),
                "snapshot": snapshot,
                "display": display_rng.choice(("final", "interim")),
            }
            snapshots[snapshot] = {
                "round": str(score_round),
                "lock": "locked" if locked else "working",
                "points": _encode(scores, rng),
                "variety": _encode(counts, rng),
                "mode": variant,
            }
    return tables, snapshots


def _encode(entries, rng):
    pairs = list(entries.items())
    rng.shuffle(pairs)
    return ",".join(f"{player}:{number}" for player, number in pairs)


_TABLES, _SNAPSHOTS = _fixture()


def _clock(table):
    row = _TABLES[table]
    return {key: row[key] for key in ("mode", "round", "trigger", "turns", "snapshot")}


def _snapshot(snapshot):
    row = _SNAPSHOTS[snapshot]
    return {key: row[key] for key in ("round", "lock", "points")}


def _variety(snapshot):
    row = _SNAPSHOTS[snapshot]
    if row["mode"] != "gallery":
        return {"status": "not a gallery snapshot"}
    return {
        "rule": "highest pattern variety among tied leaders",
        "counts": row["variety"],
    }


def _numbers(text):
    return {
        player: int(value)
        for player, value in (part.split(":") for part in text.split(","))
    }


def _rank(points, variety):
    scores = _numbers(points)
    top = max(scores.values())
    leaders = sorted(player for player, score in scores.items() if score == top)
    if len(leaders) > 1 and variety != "none":
        counts = _numbers(variety)
        best = max(counts[player] for player in leaders)
        leaders = [player for player in leaders if counts[player] == best]
    return {
        "leader": " and ".join(leaders),
        "top": str(top),
        "result": "Winner" if len(leaders) == 1 else "Shared first",
    }


def _notice(table):
    return {"label": _TABLES[table]["display"]}


def _cases(outcome=None, distinct=None):
    def cases(rng, count):
        pool = [
            table
            for table, row in _TABLES.items()
            if outcome is None or row["outcome"] == outcome
        ]
        if distinct is not None:
            rng.shuffle(pool)

            def visible(table):
                row = _TABLES[table]
                score = _SNAPSHOTS[row["snapshot"]]
                if distinct == "clock":
                    return tuple(
                        row[key] for key in ("mode", "round", "trigger", "turns")
                    )
                if distinct == "variety":
                    return tuple(sorted(_numbers(score["variety"]).items()))
                return (
                    score["round"],
                    score["lock"],
                    tuple(sorted(_numbers(score["points"]).items())),
                )

            pool = list({visible(table): table for table in pool}.values())
        for table in rng.sample(pool, count):
            row = _TABLES[table]
            score = _SNAPSHOTS[row["snapshot"]]
            final = (
                row["trigger"] != "none"
                and row["turns"] == "0"
                and score["round"] == row["round"]
                and score["lock"] == "locked"
            )
            label = "final" if final else "interim"
            yield {
                "table": table,
                "snapshot": row["snapshot"],
                "label": label,
                "finding": "agrees" if label == row["display"] else "disagrees",
            }

    return cases


_TABLE = Parameter(("table", "garden_table"))
_SNAPSHOT = Parameter(("snapshot", "score_ref"))
_CLOCK = Call("clock", save_as="clock", table="{table}")
_SCORE = Call("snapshot", save_as="scores", snapshot="{clock.snapshot}")
_TIE = Call("variety", save_as="tie", snapshot="{clock.snapshot}")
_STANDINGS = User(
    (
        "Is {table} finished? Give the result only if there are no turns left and scoring is final.",
        "Check closeout at {table}. Report final leaders only from the locked end-round snapshot; break ties by the table's rules.",
        "Can we call the result at {table} yet? Confirm the end trigger, remaining turns and correct score snapshot first.",
    )
)


def _standings(outcome, steps, answer):
    return Task(
        f"standings_{outcome}",
        ((_STANDINGS, _CLOCK, _SCORE, *steps, Assistant((answer,))),),
        _cases(outcome),
    )


SCHEMA = Schema(
    id="board_game_end_condition_snapshot",
    offer_all_tools=True,
    tools=(
        Tool(
            "clock",
            ("read_end_tracker", "inspect_closeout_clock"),
            (
                "Read mode, live round, end trigger, remaining closeout turns and score snapshot ref.",
                "Inspect the end cue and unplayed closeout turns without advancing play.",
            ),
            (_TABLE,),
        ),
        Tool(
            "snapshot",
            ("read_score_snapshot", "inspect_score_lock"),
            (
                "Read captured round, lock status and points; a lock alone does not certify the game end.",
                "Get the scoreboard snapshot's round, working/locked state and player points.",
            ),
            (_SNAPSHOT,),
        ),
        Tool(
            "variety",
            ("read_gallery_tiebreak", "get_pattern_variety"),
            (
                "For a Gallery snapshot, read the rule and pattern counts for a points tie.",
                "Read Gallery's higher-variety tiebreak data only; Classic shares a tied first place.",
            ),
            (_SNAPSHOT,),
        ),
        Tool(
            "rank",
            ("rank_certified_scores", "compute_final_leaders"),
            (
                "Rank certified final points. Supply Gallery variety for tied leaders only; otherwise use none.",
                "Find first place from final points and optional applicable tiebreak counts. Does not lock scores.",
            ),
            (
                Parameter(("points", "final_point_list")),
                Parameter(("variety", "gallery_counts_or_none")),
            ),
        ),
        Tool(
            "notice",
            ("read_scoreboard_label", "inspect_posted_finality"),
            (
                "Read the display's cached final/interim label.",
                "Get the posted scoreboard label; it can be stale.",
            ),
            (_TABLE,),
        ),
    ),
    tasks=(
        Task(
            "inspect_closeout_clock",
            (
                (
                    User(
                        (
                            "Has end play triggered at {table}; how many closeout turns are left?",
                            "Just read {table}'s end tracker, including its round and mode. Don't rank anyone.",
                            "Show the end cue and remaining post-trigger turns at {table}; skip the scores.",
                        )
                    ),
                    _CLOCK,
                    Assistant(
                        (
                            "Round {clock.round}, {clock.mode}. End trigger: {clock.trigger}; closeout turns left: {clock.turns}.",
                        )
                    ),
                ),
            ),
            _cases(distinct="clock"),
        ),
        Task(
            "inspect_snapshot",
            (
                (
                    User(
                        (
                            "Read saved score capture {snapshot}. Which round, lock state and points does it contain?",
                            "Show the raw points and lock on {snapshot}; don't call the game finished.",
                            "At snapshot {snapshot}, what was captured? I need its round and score lock, not a winner.",
                        )
                    ),
                    Call("snapshot", snapshot="{snapshot}"),
                    Assistant(
                        (
                            "Snapshot round {result.round}, {result.lock}: {result.points}. This does not certify the game end.",
                        )
                    ),
                ),
            ),
            _cases(distinct="snapshot"),
        ),
        Task(
            "inspect_gallery_rule",
            (
                (
                    User(
                        (
                            "For tied Gallery snapshot {snapshot}, what's the tiebreak and its pattern data?",
                            "Read the Gallery tiebreak record for {snapshot}, a tied snapshot; don't declare a winner.",
                            "Show the pattern counts for Gallery snapshot {snapshot}; the points leaders tied.",
                        )
                    ),
                    Call("variety", snapshot="{snapshot}"),
                    Assistant(
                        (
                            "The rule uses {result.rule}. Pattern counts: {result.counts}.",
                        )
                    ),
                ),
            ),
            _cases("gallery_tie", distinct="variety"),
        ),
        _standings(
            "no_trigger",
            (),
            "The end trigger has not fired. Zero queued closeout turns does not make these scores final.",
        ),
        _standings(
            "turns_due",
            (),
            "End triggered ({clock.trigger}), but {clock.turns} closeout turn(s) remain. No final result yet.",
        ),
        _standings(
            "uncertified",
            (),
            "The end triggered and turns are done, but round {clock.round} needs its own locked snapshot; the capture is {scores.lock}, round {scores.round}. No final result.",
        ),
        _standings(
            "outright",
            (Call("rank", points="{scores.points}", variety="none"),),
            "Final: {result.leader} wins with {result.top} points. No tiebreak was needed.",
        ),
        _standings(
            "shared",
            (Call("rank", points="{scores.points}", variety="none"),),
            "Final: {result.leader} share first with {result.top} points. Classic has no Gallery tiebreak.",
        ),
        _standings(
            "gallery_tie",
            (_TIE, Call("rank", points="{scores.points}", variety="{tie.counts}")),
            "Final: {result.result}: {result.leader} ({result.top} points), after applying Gallery pattern variety.",
        ),
        Task(
            "audit_final_label",
            (
                (
                    User(
                        (
                            "Is {table}'s final/interim display label justified by the live end tracker and score capture?",
                            "Compare the posted finality label at {table} with the closeout state and snapshot lock. No winner needed.",
                            "Audit {table}'s scoreboard label, not the standings. Has the game actually reached that state?",
                        )
                    ),
                    Call("notice", save_as="display", table="{table}"),
                    _CLOCK,
                    _SCORE,
                    Assistant(
                        (
                            "The live state and snapshot justify {label}; the displayed {display.label} label {finding}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "clock": (direct_case, _clock),
    "snapshot": (direct_case, _snapshot),
    "variety": (direct_case, _variety),
    "rank": (direct_case, _rank),
    "notice": (direct_case, _notice),
}
