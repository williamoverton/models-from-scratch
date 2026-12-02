"""Replay affected standings after a void ruling without changing published records."""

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


def _totals(clubs, points, played):
    """Format a pair of club totals consistently for audit comparisons."""
    return "; ".join(
        f"{club} {p} pts/{n} GP" for club, p, n in zip(clubs, points, played)
    )


def _records():
    """Seed score archives, pre-ruling tables, and separately tallied comparison sheets."""
    rng = Random(29043)
    clubs = ("Terns", "Pines", "Gulls", "Ferns", "Hares", "Larks", "Moths", "Loons")
    fixtures, decisions, sheets = {}, {}, {}
    ruling_codes = rng.sample(range(1000, 9999), 640)
    for serial, ruling_code in zip(rng.sample(range(1000, 9999), 640), ruling_codes):
        fixture, ruling = f"F{serial}", f"V{ruling_code}"
        pair = tuple(sorted(rng.sample(clubs, 2)))
        a, b = (rng.randrange(6) for _ in pair)
        if a != b:
            earned = (3, 0) if a > b else (0, 3)
        else:
            earned = (1, 1)
        before_games = tuple(rng.randint(4, 15) for _ in pair)
        before_points = tuple(sum(rng.choices((0, 1, 3), k=n)) for n in before_games)
        base_games = tuple(n + 1 for n in before_games)
        base_points = tuple(p + e for p, e in zip(before_points, earned))
        status, points, games = rng.choice(
            (
                ("final", False, False),
                ("final", False, True),
                ("appeal pending", True, True),
                ("appeal pending", False, True),
                ("appeal pending", True, False),
                ("appeal pending", False, False),
            )
        )
        fixtures[fixture] = (pair, (a, b), earned, base_points, base_games, ruling)
        decisions[ruling] = (fixture, status, points, games)
        # The desk adds to the pre-fixture totals using its own treatment of the ruling.
        desk_points, desk_games = points, games
        drift = rng.random()
        if drift < 0.14:
            desk_points = not desk_points
        elif drift < 0.28:
            desk_games = not desk_games
        filed_points = tuple(
            p + (e if desk_points else 0) for p, e in zip(before_points, earned)
        )
        filed_games = tuple(n + int(desk_games) for n in before_games)
        sheets[fixture] = _totals(pair, filed_points, filed_games)
    return fixtures, decisions, sheets


FIXTURES, DECISIONS, SHEETS = _records()


def _published(fixture):
    """Read the last published totals, which still include the archived score."""
    clubs, _, _, points, games, _ = FIXTURES[fixture]
    return {"totals": _totals(clubs, points, games), "snapshot": "before void ruling"}


def _history(fixture):
    """Read the original score and retain the void decision in its history."""
    (home, away), (a, b), _, _, _, ruling = FIXTURES[fixture]
    return {
        "score": f"{home} {a}-{b} {away}",
        "record": f"void ruling {ruling} retained",
    }


def _decision(fixture):
    """Look up the current decision and its separate points and game-count instructions."""
    ruling = FIXTURES[fixture][-1]
    _, status, points, games = DECISIONS[ruling]
    return {
        "ruling": ruling,
        "status": status,
        "points": "keep" if points else "remove",
        "played": "keep" if games else "remove",
    }


def _replay(ruling):
    """Subtract each archived contribution independently from the frozen table."""
    fixture, _, keep_points, keep_game = DECISIONS[ruling]
    clubs, _, earned, points, games, _ = FIXTURES[fixture]
    points = tuple(p if keep_points else p - e for p, e in zip(points, earned))
    games = tuple(n if keep_game else n - 1 for n in games)
    return {"totals": _totals(clubs, points, games)}


def _check(fixture, replayed):
    """Compare replayed totals to the desk sheet without assuming equality."""
    filed = SHEETS[fixture]
    return {"desk": filed, "comparison": "agrees" if filed == replayed else "disagrees"}


def _cases(rng, count):
    """Sample shared archives without exposing the ruling outcome in any code."""
    for fixture in rng.sample(tuple(FIXTURES), count):
        yield {"fixture": fixture}


FIXTURE = Parameter(("fixture", "match_ref"))
RULING = Call("decision", fixture="{fixture}", save_as="decision")
PREVIEW = Call("replay", ruling="{decision.ruling}", save_as="preview")
SCHEMA = Schema(
    id="league_standings_voided_fixture_recompute",
    offer_all_tools=True,
    tools=(
        Tool(
            "published",
            ("read_published_tallies", "get_frozen_standings"),
            (
                "Get the last published totals for the match clubs.",
                "Read the standings before the void ruling.",
            ),
            (FIXTURE,),
        ),
        Tool(
            "history",
            ("read_void_history", "get_archived_score"),
            (
                "Read the original score and void history.",
                "Find the archived score, including the retained ruling link.",
            ),
            (FIXTURE,),
        ),
        Tool(
            "decision",
            ("read_void_ruling", "get_appeal_decision"),
            (
                "Read appeal status and what to keep or remove.",
                "Find the decision on points and games played.",
            ),
            (FIXTURE,),
        ),
        Tool(
            "replay",
            ("preview_void_tallies", "replay_under_ruling"),
            (
                "Recompute standings under a ruling without publishing.",
                "Preview both clubs' totals from the cited decision.",
            ),
            (Parameter(("ruling", "decision_ref")),),
        ),
        Tool(
            "check",
            ("compare_desk_tallies", "verify_match_replay"),
            (
                "Compare the replay with the desk's separate tallies.",
                "Check a replayed total against the clerk's sheet.",
            ),
            (FIXTURE, Parameter(("replayed", "computed_totals"))),
        ),
    ),
    tasks=(
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Replay the clubs' points and games played for {fixture} under the current ruling. Don't publish.",
                            "If we apply the operative void decision for {fixture}, what are the new totals? Preview only.",
                            "Show affected standings for {fixture} under its decision today, including any provisional treatment.",
                        )
                    ),
                    RULING,
                    PREVIEW,
                    Assistant(
                        (
                            "{decision.status}: {decision.points} points, {decision.played} the game count. Preview: {preview.totals}. Nothing published.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "desk_audit",
            (
                (
                    User(
                        (
                            "Recompute both clubs for {fixture} and check the desk sheet under the current void ruling.",
                            "Do the desk totals for {fixture} match a fresh replay of the operative ruling? No changes.",
                            "Compare the clerk's standings for {fixture} with a replay under its current decision.",
                        )
                    ),
                    RULING,
                    PREVIEW,
                    Call(
                        "check",
                        fixture="{fixture}",
                        replayed="{preview.totals}",
                        save_as="audit",
                    ),
                    Assistant(
                        (
                            "Replay: {preview.totals}. The desk {audit.comparison}: {audit.desk}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "history",
            (
                (
                    User(
                        (
                            "Pull the recorded score of {fixture} and its void link; don't recalculate anything.",
                            "What result is preserved in the archive for {fixture}?",
                            "For {fixture}, read the historical score even if it no longer counts.",
                        )
                    ),
                    Call("history", fixture="{fixture}"),
                    Assistant(("{result.score}; {result.record}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "published",
            (
                (
                    User(
                        (
                            "What are the last published standings totals for the two clubs in {fixture}?",
                            "For {fixture}, I want the table as it was published, not a replay.",
                            "Show the published points and game counts for the clubs in {fixture}, unchanged.",
                        )
                    ),
                    Call("published", fixture="{fixture}"),
                    Assistant(("{result.totals} ({result.snapshot}).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ruling",
            (
                (
                    User(
                        (
                            "What does {fixture}'s void decision say about points and games while it stands?",
                            "Read the ruling and appeal status for {fixture}; hold off on recomputing.",
                            "Do the instructions for {fixture} say to keep or remove each contribution? Just the decision.",
                        )
                    ),
                    RULING,
                    Assistant(
                        (
                            "{decision.ruling}: {decision.status}; {decision.points} points and {decision.played} the game count.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "published": _published,
        "history": _history,
        "decision": _decision,
        "replay": _replay,
        "check": _check,
    }.items()
}
