"""Read repeat routes and corroborate pass-specific rehearsal cues."""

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
    rng = Random(47019)
    states = ["agrees", "conflicts", "missing"] * 480
    rng.shuffle(states)
    for number, first_pass, second_pass in zip(
        rng.sample(range(1000, 10000), 720), states[::2], states[1::2], strict=True
    ):
        start = rng.randrange(3, 49)
        fork = start + rng.randrange(1, 4)
        second = fork + rng.randrange(2, 4)
        after = second + rng.randrange(1, 3)
        # Separate player log: recorded landings for the two visits to the fork.
        visits = (fork + 1, second)
        logged = tuple(
            "not logged"
            if state == "missing"
            else landing + rng.choice((-1, 1))
            if state == "conflicts"
            else landing
            for landing, state in zip(visits, (first_pass, second_pass), strict=True)
        )
        yield f"R{number}", (start, fork, second, after, logged)


SCORES = dict(_catalog())


def _signs(score):
    start, fork, second, after, _ = SCORES[score]
    return {
        "repeat_start": start,
        "first_ending": f"{fork + 1}–{second - 1}",
        "second_ending": f"{second}–{after - 1}",
    }


def _next(score, bar, visit):
    start, fork, second, after, _ = SCORES[score]
    bar, visit = int(bar), int(visit)
    if not (
        (visit == 1 and start <= bar < second)
        or (visit == 2 and (start <= bar <= fork or second <= bar < after))
    ):
        return {"error": "bar is not played on the requested pass"}
    if bar == fork and visit == 2:
        landing = second
    elif bar == second - 1 and visit == 1:
        landing = start
    else:
        landing = bar + 1
    return {"next": landing}


def _walk(score):
    start, fork, second, after, _ = SCORES[score]
    bars = (*range(start, second), *range(start, fork + 1), *range(second, after + 1))
    return {"order": ", ".join(map(str, bars))}


def _player(score, bar, visit):
    _, fork, _, _, logged = SCORES[score]
    if int(bar) != fork:
        return {"heard_next": "not logged"}
    return {"heard_next": logged[int(visit) - 1]}


def _file_cue(score, bar, visit, next_bar):
    expected = _next(score, bar, visit).get("next")
    if expected is None:
        return {"status": "not saved"}
    heard = _player(score, bar, visit)["heard_next"]
    if heard != expected or next_bar != str(expected):
        return {"status": "not saved"}
    return {"status": "saved"}


def _score_cases(rng, count):
    for score in rng.sample(tuple(SCORES), count):
        yield {"score": score}


def _cases(rng, count, *, where="fork", outcome=None):
    pool = []
    for score, (_, fork, second, after, _) in SCORES.items():
        locations = {
            "fork": ((fork, 1), (fork, 2)),
            "ending": ((second - 1, 1), (after - 1, 2)),
        }
        for bar, visit in locations[where]:
            heard = _player(score, bar, visit)["heard_next"]
            branch = (
                "missing"
                if heard == "not logged"
                else (
                    "agrees"
                    if _next(score, bar, visit)["next"] == heard
                    else "conflicts"
                )
            )
            if (
                outcome is None
                or branch == outcome
                or (outcome == "recorded" and heard != "not logged")
            ):
                pool.append({"score": score, "bar": str(bar), "visit": str(visit)})
    yield from rng.sample(pool, count)


SCORE = Parameter(("score", "chart"))
BAR = Parameter(("bar", "measure"))
VISIT = Parameter(("visit", "pass"))
NEXT = Call("next", save_as="route", score="{score}", bar="{bar}", visit="{visit}")
PLAYER = Call("player", save_as="player", score="{score}", bar="{bar}", visit="{visit}")
CUE = User(
    (
        "Save a next-bar cue for {score}, bar {bar}, pass {visit}, only if the player log agrees with the score route.",
        "At bar {bar} of {score} on pass {visit}, record the landing as a rehearsal cue only if both route and player log show it.",
        "Compare the route and recorded landing for {score} at bar {bar}, pass {visit}. File a cue only on agreement.",
    )
)


SCHEMA = Schema(
    "music_repeat_ending_traversal",
    tools=(
        Tool(
            "next",
            ("next_played_bar", "repeat_step"),
            (
                "Find the next played bar on a given repeat pass.",
                "Follow repeat signs one bar at a time.",
            ),
            (SCORE, BAR, VISIT),
        ),
        Tool(
            "walk",
            ("unroll_repeat", "play_order"),
            (
                "List the played order through both endings.",
                "Expand both passes through the repeat exit.",
            ),
            (SCORE,),
        ),
        Tool(
            "signs",
            ("read_endings", "printed_brackets"),
            (
                "Read printed ending spans and repeat start.",
                "Inspect the score's repeat start and ending brackets.",
            ),
            (SCORE,),
        ),
        Tool(
            "player",
            ("player_landing", "logged_transition"),
            (
                "Read the player's logged next bar for a visit.",
                "Look up the recorded landing after a bar on a pass.",
            ),
            (SCORE, BAR, VISIT),
        ),
        Tool(
            "cue",
            ("save_repeat_cue", "file_landing"),
            (
                "Save a corroborated next-bar cue.",
                "File a rehearsal landing after the route and log agree.",
            ),
            (SCORE, BAR, VISIT, Parameter(("next_bar", "landing"))),
        ),
    ),
    tasks=(
        Task(
            "fork_next",
            (
                (
                    User(
                        (
                            "In {score}, what do I play right after bar {bar} on pass {visit}? Just the next bar.",
                            "One step in {score}: where does bar {bar} lead on pass {visit}?",
                            "Which measure follows bar {bar} of {score} on repeat pass {visit}?",
                        )
                    ),
                    NEXT,
                    Assistant(("Play bar {route.next} next.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ending_exit",
            (
                (
                    User(
                        (
                            "Where do I go after playing the last bar {bar} of the ending on pass {visit} in {score}?",
                            "I'm leaving the ending at bar {bar}, pass {visit}, in {score}. What bar comes next?",
                            "In {score}, tell me the landing from ending bar {bar} on pass {visit}, not the whole sequence.",
                        )
                    ),
                    NEXT,
                    Assistant(("The ending leads to bar {route.next}.",)),
                ),
            ),
            partial(_cases, where="ending"),
        ),
        Task(
            "full_order",
            (
                (
                    User(
                        (
                            "Unroll the repeat in {score} from the repeat start through the first bar after the second ending.",
                            "What is the complete played order for both passes of {score}, including the bar where we rejoin?",
                            "Give me the bar-by-bar route in {score} across both endings, through the first bar outside the repeat.",
                        )
                    ),
                    Call("walk", score="{score}"),
                    Assistant(("Played order: {result.order}.",)),
                ),
            ),
            _score_cases,
        ),
        Task(
            "printed_endings",
            (
                (
                    User(
                        (
                            "Which bars are under each printed ending bracket in {score}, and where does the repeat start?",
                            "Read off the two ending spans and repeat start for {score}; no playback order needed.",
                            "For {score}, I need the notated repeat start and the bar ranges for both endings.",
                        )
                    ),
                    Call("signs", score="{score}"),
                    Assistant(
                        (
                            "The repeat starts at {result.repeat_start}; the first ending is {result.first_ending} and the second is {result.second_ending}.",
                        )
                    ),
                ),
            ),
            _score_cases,
        ),
        Task(
            "player_only",
            (
                (
                    User(
                        (
                            "In the player log for {score}, what bar was recorded after {bar}, pass {visit}?",
                            "Tell me where the player actually landed from bar {bar} on pass {visit} of {score}.",
                            "For {score}, check the recorded transition after bar {bar} on pass {visit}; I don't need the printed route.",
                        )
                    ),
                    PLAYER,
                    Assistant(
                        ("The player log shows a landing at bar {player.heard_next}.",)
                    ),
                ),
            ),
            partial(_cases, outcome="recorded"),
        ),
        Task(
            "cue_agrees",
            (
                (
                    CUE,
                    NEXT,
                    PLAYER,
                    Call(
                        "cue",
                        score="{score}",
                        bar="{bar}",
                        visit="{visit}",
                        next_bar="{route.next}",
                    ),
                    Assistant(
                        ("Both show bar {route.next}; the cue was {result.status}.",)
                    ),
                ),
            ),
            partial(_cases, outcome="agrees"),
        ),
        Task(
            "cue_conflicts",
            (
                (
                    CUE,
                    NEXT,
                    PLAYER,
                    Assistant(
                        (
                            "I didn't save a cue. The route leads to {route.next}, but the player log shows {player.heard_next}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflicts"),
        ),
        Task(
            "cue_unlogged",
            (
                (
                    CUE,
                    NEXT,
                    PLAYER,
                    Assistant(
                        (
                            "The score leads to bar {route.next}, but that visit has no player log entry. I didn't save the cue.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="missing"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "next": (direct_case, _next),
    "walk": (direct_case, _walk),
    "signs": (direct_case, _signs),
    "player": (direct_case, _player),
    "cue": (direct_case, _file_cue),
}
