"""Distinguish game-clock time from wall time across stops and an intermission."""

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


_BRANCHES = ("agree", "missing", "conflict", "wrong_period")


def _games():
    rng = Random(96212)
    branches = list(_BRANCHES) * 250
    rng.shuffle(branches)
    for number, branch in zip(
        rng.sample(range(1000, 10000), len(branches)), branches, strict=True
    ):
        length = rng.choice((120, 150, 180, 240))
        first_run = rng.randrange(20, length - 20)
        first_stop = rng.randrange(8, 46)
        interval = rng.randrange(40, 121)
        second_run = rng.randrange(10, length - 15)
        second_stop = rng.randrange(5, 41)
        left = length - second_run
        if branch == "missing":
            display = None
        elif branch == "conflict":
            display = (2, left + rng.randrange(1, 10))
        elif branch == "wrong_period":
            display = (1, left)
        else:
            display = (2, left)
        mark = f"K{rng.randrange(100, 1000)}"
        yield (
            f"C{number}",
            (
                length,
                first_run,
                first_stop,
                interval,
                second_run,
                second_stop,
                display,
                mark,
            ),
        )


GAMES = dict(_games())


def _ledger(game):
    length, first, stop, interval, second, pause, _, mark = GAMES[game]
    return {
        "segments_s": f"P1 run {first}, stop {stop}, run {length - first}; break {interval}; P2 run {second}, stop {pause}",
        "mark": mark,
        "clock": f"P2 {length - second}s left",
    }


def _display(game, mark):
    *_, observed, checkpoint = GAMES[game]
    if mark != checkpoint or observed is None:
        return {"clock": "no capture"}
    period, seconds = observed
    return {"clock": f"P{period} {seconds}s left"}


def _rules(game):
    return {
        "period_s": GAMES[game][0],
        "basis": "Countdown resets each period; it is frozen during stops and breaks.",
    }


def _break(game):
    return {"break_s": GAMES[game][3], "between": "P1 and P2"}


def _totals(game, mark):
    length, _, p1_stop, interval, p2_run, p2_stop, _, checkpoint = GAMES[game]
    if mark != checkpoint or _display(game, mark)["clock"] != _ledger(game)["clock"]:
        return {"status": "unverified"}
    play = length + p2_run
    stoppage = p1_stop + p2_stop
    return {
        "playing_s": play,
        "stoppage_s": stoppage,
        "break_s": interval,
        "wall_s": play + stoppage + interval,
    }


def _display_outcome(display, left):
    if display is None:
        return "missing"
    if display[0] != 2:
        return "wrong_period"
    return "agree" if display[1] == left else "conflict"


def _cases(rng, count, *, branch=None):
    games = [
        game
        for game, (length, _, _, _, p2, _, display, _) in GAMES.items()
        if branch is None or branch == _display_outcome(display, length - p2)
    ]
    for game in rng.sample(games, count):
        yield {"game": game}


GAME = Parameter(("game", "match_ref"))
MARK = Parameter(("mark", "checkpoint"))
LEDGER = Call("ledger", game="{game}", save_as="ledger")
VERIFIED = User(
    (
        "For {game}, give playing time, stoppage, break and wall time at the ledger checkpoint, but only if its clock agrees with the separate display capture.",
        "How much play and wall time had passed at {game}'s logged checkpoint? Split out stops and intermission. Withhold totals if the captured display doesn't confirm the ledger.",
        "Reconcile {game}'s ledger checkpoint with the display. If they match, give play, pauses, intermission and overall elapsed seconds. If not, just flag why.",
    )
)


def _verified_task(branch):
    trace = (
        VERIFIED,
        LEDGER,
        Call("display", game="{game}", mark="{ledger.mark}", save_as="display"),
    )
    if branch == "agree":
        trace += (
            Call("totals", game="{game}", mark="{ledger.mark}"),
            Assistant(
                (
                    "Verified at {ledger.clock}: {result.playing_s}s playing, {result.stoppage_s}s stopped, {result.break_s}s intermission, {result.wall_s}s wall time.",
                )
            ),
        )
    elif branch == "missing":
        trace += (
            Assistant(
                (
                    "The ledger reads {ledger.clock}, but there's no display capture at {ledger.mark}. I can't report verified totals.",
                )
            ),
        )
    elif branch == "wrong_period":
        trace += (
            Assistant(
                (
                    "The seconds remaining match, but the ledger reads {ledger.clock} and the capture reads {display.clock}. I withheld the totals because the periods differ.",
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    "Ledger: {ledger.clock}. Independent display: {display.clock}. I withheld the totals.",
                )
            ),
        )
    return Task(f"verified_{branch}", (trace,), partial(_cases, branch=branch))


SCHEMA = Schema(
    id="sports_game_clock_stoppage_ledger",
    offer_all_tools=True,
    tools=(
        Tool(
            "ledger",
            ("read_clock_ledger", "get_timekeeper_segments"),
            (
                "Read run, stop and break segments with the recorded checkpoint.",
                "Get recorded timing transitions and checkpoint clock.",
            ),
            (GAME,),
        ),
        Tool(
            "display",
            ("read_clock_capture", "get_board_at_checkpoint"),
            (
                "Read the independent board image transcription at a checkpoint.",
                "Get the captured display time for a checkpoint.",
            ),
            (GAME, MARK),
        ),
        Tool(
            "rules",
            ("read_period_rules", "get_game_clock_basis"),
            (
                "Read period length and countdown rules.",
                "Get the game's configured clock behavior.",
            ),
            (GAME,),
        ),
        Tool(
            "break",
            ("read_intermission", "get_interval_log"),
            (
                "Read only the wall time between periods.",
                "Get the intermission entry, excluding in-period pauses.",
            ),
            (GAME,),
        ),
        Tool(
            "totals",
            ("calculate_verified_times", "summarize_confirmed_clock"),
            (
                "Total play, stops, break and elapsed time through an agreed checkpoint.",
                "Compute durations only for corroborated clock checkpoints.",
            ),
            (GAME, MARK),
        ),
    ),
    tasks=(
        *(_verified_task(branch) for branch in _BRANCHES),
        Task(
            "segments_only",
            (
                (
                    User(
                        (
                            "Read {game}'s logged clock transitions through its checkpoint. No comparison or totals.",
                            "What are the timekeeper's raw run and stop segments on {game}, including the break?",
                            "I just need the segment ledger and recorded clock for {game}, not the board capture.",
                        )
                    ),
                    LEDGER,
                    Assistant(
                        (
                            "Logged seconds: {ledger.segments_s}. At {ledger.mark}: {ledger.clock}.",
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
                            "What is the period length for {game} and when does its clock stop or reset?",
                            "Find the rules for {game}'s countdown, not what the display actually showed.",
                            "For {game}, tell me the configured period duration and clock behavior between periods and during pauses.",
                        )
                    ),
                    Call("rules", game="{game}"),
                    Assistant(("Periods are {result.period_s}s. {result.basis}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "break_only",
            (
                (
                    User(
                        (
                            "How long was the intermission in {game}? Leave out the in-period pauses.",
                            "Just look up actual wall seconds between periods for {game}.",
                            "For {game}, pull the break entry. I don't need playing time or stoppage in either period.",
                        )
                    ),
                    Call("break", game="{game}"),
                    Assistant(
                        ("The break between {result.between} took {result.break_s}s.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "ledger": (direct_case, _ledger),
    "display": (direct_case, _display),
    "rules": (direct_case, _rules),
    "break": (direct_case, _break),
    "totals": (direct_case, _totals),
}
