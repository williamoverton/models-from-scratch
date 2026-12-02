"""Replay a corrected arena-game log without altering its official result."""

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


_BRANCHES = ("agree", "missing", "conflict", "wrong_event", "wrong_team")


def _matches():
    rng = Random(68490)
    branches = list(_BRANCHES) * 250
    rng.shuffle(branches)
    for number, branch in zip(
        rng.sample(range(1000, 10000), len(branches)), branches, strict=True
    ):
        opening = (rng.randrange(10, 28), rng.randrange(10, 28))
        events = [(rng.choice(("home", "away")), rng.randint(1, 3)) for _ in range(3)]
        idx = rng.randrange(3)
        team, old = events[idx]
        points = rng.choice([n for n in range(4) if n != old])
        ruling = (idx, team, points)
        if branch == "agree":
            observed = ruling
        elif branch == "missing":
            observed = None
        elif branch == "wrong_event":
            other_idx = (idx + rng.randrange(1, 3)) % 3
            observed = (other_idx, team, points)
        elif branch == "wrong_team":
            other_team = "away" if team == "home" else "home"
            observed = (idx, other_team, points)
        else:
            observed = (idx, team, old)
        yield f"G{number}", (opening, events, ruling, observed)


MATCHES = dict(_matches())


def _score(home, away):
    return f"{home}-{away}"


def _run(opening, events):
    home, away = opening
    states = []
    for team, points in events:
        home += points if team == "home" else 0
        away += points if team == "away" else 0
        states.append(_score(home, away))
    return states


def _line(idx, team, points):
    return f"E{idx + 1} {team} +{points}"


def _feed(game):
    opening, events, _, _ = MATCHES[game]
    return {
        "start": _score(*opening),
        "events": "; ".join(_line(i, *e) for i, e in enumerate(events)),
    }


def _ruling(game):
    idx, team, points = MATCHES[game][2]
    return {"event": f"E{idx + 1}", "note": _line(idx, team, points), "points": points}


def _observer(game):
    observed = MATCHES[game][3]
    return {"note": "not recorded" if observed is None else _line(*observed)}


def _official(game):
    opening, events, _, _ = MATCHES[game]
    return {"score": _run(opening, events)[-1]}


def _replay(game, event, points):
    opening, events, ruling, observed = MATCHES[game]
    idx, team, corrected = ruling
    if observed != ruling or (event, points) != (f"E{idx + 1}", str(corrected)):
        return {"status": "not replayed"}
    amended = events.copy()
    amended[idx] = team, corrected
    states = _run(opening, amended)
    return {
        "log": "; ".join(_line(i, *e) for i, e in enumerate(amended)),
        "scores": ", ".join(f"E{i + 1}: {states[i]}" for i in range(idx, len(states))),
    }


def _observer_outcome(ruling, observed):
    if observed is None:
        return "missing"
    if observed == ruling:
        return "agree"
    if observed[0] != ruling[0]:
        return "wrong_event"
    if observed[1] != ruling[1]:
        return "wrong_team"
    return "conflict"


def _cases(rng, count, *, branch=None):
    games = [
        game
        for game, (_, _, ruling, observed) in MATCHES.items()
        if branch is None or branch == _observer_outcome(ruling, observed)
    ]
    for game in rng.sample(games, count):
        yield {"game": game}


GAME = Parameter(("game", "match_ref"))
FEED = Call("feed", game="{game}", save_as="feed")
RULING = Call("ruling", game="{game}", save_as="ruling")
OBSERVER = Call("observer", game="{game}", save_as="observer")
OFFICIAL = Call("official", game="{game}", save_as="official")
PREVIEW = User(
    (
        "For {game}, preview the corrected log and subsequent scores only if the signed ruling matches the independent tally. Leave the official score alone.",
        "Can you show what the correction would do to the event log and score states for {game}? Check the ruling against the observer first; don't post it.",
        "Replay {game} on paper from the corrected event onward, including the amended log. Only do it if the ruling and observer agree. No official changes.",
    )
)


def _preview_task(branch):
    trace = (PREVIEW, RULING, OBSERVER)
    if branch == "agree":
        trace += (
            Call(
                "replay",
                game="{game}",
                event="{ruling.event}",
                points="{ruling.points}",
            ),
            Assistant(
                (
                    "Preview log: {result.log}. Home-away scores from the edit: {result.scores}. Official score unchanged.",
                )
            ),
        )
    elif branch == "missing":
        trace += (
            Assistant(
                (
                    "The ruling says {ruling.note}, but the observer has no entry. I didn't replay or change the official result.",
                )
            ),
        )
    elif branch == "wrong_event":
        trace += (
            Assistant(
                (
                    "The points match, but the observer's {observer.note} is for a different event than the ruling's {ruling.note}. No replay or official change.",
                )
            ),
        )
    elif branch == "wrong_team":
        trace += (
            Assistant(
                (
                    "The observer's {observer.note} agrees on the event and points, but not the team in the ruling's {ruling.note}. No replay or official change.",
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    "The ruling says {ruling.note}; the observer says {observer.note}. No replay or official change.",
                )
            ),
        )
    return Task(f"preview_{branch}", (trace,), partial(_cases, branch=branch))


SCHEMA = Schema(
    id="sports_score_correction_replay",
    offer_all_tools=True,
    tools=(
        Tool(
            "feed",
            ("read_score_log", "get_scoring_feed"),
            (
                "Read raw scoring events and opening score.",
                "Get the unamended log with its starting score.",
            ),
            (GAME,),
        ),
        Tool(
            "ruling",
            ("read_score_ruling", "get_signed_correction"),
            (
                "Read the signed scoring correction.",
                "Get the adjudicated replacement points and event.",
            ),
            (GAME,),
        ),
        Tool(
            "observer",
            ("read_observer_tally", "get_independent_score_note"),
            (
                "Read the observer's independent scoring note.",
                "Get the second-source tally for the disputed play.",
            ),
            (GAME,),
        ),
        Tool(
            "official",
            ("read_official_score", "get_published_result"),
            (
                "Read the official score as published.",
                "Get the filed result, not a correction preview.",
            ),
            (GAME,),
        ),
        Tool(
            "replay",
            ("preview_scoring_replay", "sandbox_score_correction"),
            (
                "Preview log and scores for a corroborated replacement; never publish.",
                "Replay with replacement event points after agreement; no official writes.",
            ),
            (
                GAME,
                Parameter(("event", "play_ref")),
                Parameter(("points", "replacement_points")),
            ),
        ),
    ),
    tasks=(
        *(_preview_task(branch) for branch in _BRANCHES),
        Task(
            "raw_events",
            (
                (
                    User(
                        (
                            "Read the raw scoring log for {game}, starting score included. Don't apply the ruling.",
                            "What did the original feed for {game} show before any correction? Include the opening score.",
                            "Just the unamended scoring events and the opening home-away score for {game}, please.",
                        )
                    ),
                    FEED,
                    Assistant(
                        ("Opening home-away: {feed.start}. Raw events: {feed.events}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observer_only",
            (
                (
                    User(
                        (
                            "What did the observer record for {game}? Not the signed ruling.",
                            "Read the independent note for {game}; don't replay anything.",
                            "I only need the second-source scoring entry on {game}.",
                        )
                    ),
                    OBSERVER,
                    Assistant(("Observer's entry: {observer.note}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "official_only",
            (
                (
                    User(
                        (
                            "What result is officially on file for {game}, not the replay?",
                            "Just give me the published home-away score for {game}.",
                            "Look up {game}'s filed score. Don't apply any pending correction.",
                        )
                    ),
                    OFFICIAL,
                    Assistant(("Published home-away score: {official.score}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "feed": (direct_case, _feed),
    "ruling": (direct_case, _ruling),
    "observer": (direct_case, _observer),
    "official": (direct_case, _official),
    "replay": (direct_case, _replay),
}
