"""Resolve fictional three-way ties under edition-specific mini-league rules."""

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


def _tables():
    """Build balanced cycle results and a separate desk worksheet for each table."""
    rng = Random(29041)
    clubs = ("Kites", "Ibis", "Pines", "Moths", "Lynx", "Ferns", "Loons", "Hares")
    tables, rules, desks = {}, {}, {}
    for serial in rng.sample(range(1000, 9999), 640):
        a, b, c, outside = rng.sample(clubs, 4)
        mode = rng.choice(("restart", "continue"))
        shape = rng.choices(("cycle", "split", "partial"), (2, 5, 3))[0]
        base = rng.randrange(3)
        margins = (1, 1, 1) if shape == "cycle" else (1, 2, 3)
        starts = (base + int(shape == "partial"), base, base)
        games = tuple(
            (home, away, start + margin, start)
            for home, away, start, margin in zip((a, b, c), (b, c, a), starts, margins)
        )
        games += ((outside, a, rng.randrange(5), rng.randrange(5)),)
        table, rule = f"T{serial}", f"D{rng.randrange(10000, 99999)}"
        while rule in rules:
            rule = f"D{rng.randrange(10000, 99999)}"
        points = rng.randrange(8, 25)
        standings = {
            a: points,
            b: points,
            c: points,
            outside: points + rng.choice((-3, -1, 2, 4)),
        }
        # The desk transcribes a ranking independently of the calculation from scores.
        if shape == "cycle":
            worksheet = " = ".join(sorted((a, b, c)))
        elif mode == "restart":
            worksheet = f"{b} > {c} > {a}"
        elif shape == "partial":
            worksheet = f"{' = '.join(sorted((b, c)))} > {a}"
        else:
            worksheet = f"{c} > {b} > {a}"
        desks[table] = worksheet if rng.random() < 0.78 else f"{a} > {c} > {b}"
        tables[table] = (standings, games, rule)
        rules[rule] = mode
    return tables, rules, desks


TABLES, RULES, DESKS = _tables()


def _tied(points):
    """Return the cohort sharing a points total with two other clubs."""
    return {
        club
        for club, value in points.items()
        if sum(p == value for p in points.values()) == 3
    }


def _standings(table):
    """Identify the sole three-team points tie and its attached rules edition."""
    points, _, edition = TABLES[table]
    tied = sorted(_tied(points))
    return {"tied": ", ".join(tied), "points": points[tied[0]], "edition": edition}


def _scores(table):
    """Read the logged scores between tied clubs without ranking them."""
    points, games, _ = TABLES[table]
    tied = _tied(points)
    return {
        "scores": "; ".join(
            f"{a} {x}-{y} {b}" for a, b, x, y in games if a in tied and b in tied
        )
    }


def _rules(edition):
    """Read the head-to-head criteria and their split procedure."""
    mode = RULES[edition]
    return {
        "mode": mode,
        "criteria": "H2H points (3/1/0), goal difference, goals scored; unresolved if exhausted.",
        "split": (
            "Restart at points using only the remaining tied clubs."
            if mode == "restart"
            else "Continue with the next criterion on the original mini-table."
        ),
    }


def _rank(table, mode):
    """Apply the requested split rule to head-to-head fixtures, preserving equal ranks."""
    points, games, _ = TABLES[table]
    clubs = _tied(points)

    def rank(group, pool, criterion):
        if len(group) == 1 or criterion == 3:
            return [" = ".join(sorted(group))]
        stats = {club: [0, 0, 0] for club in pool}
        for a, b, x, y in games:
            if a not in pool or b not in pool:
                continue
            for club, scored, conceded in ((a, x, y), (b, y, x)):
                stats[club][0] += 3 if scored > conceded else int(scored == conceded)
                stats[club][1] += scored - conceded
                stats[club][2] += scored
        bands = {}
        for club in group:
            bands.setdefault(stats[club][criterion], set()).add(club)
        if len(bands) == 1:
            return rank(group, pool, criterion + 1)
        order = []
        for value in sorted(bands, reverse=True):
            band = bands[value]
            order.extend(
                rank(band, band, 0)
                if mode == "restart"
                else rank(band, pool, criterion + 1)
            )
        return order

    return {"order": " > ".join(rank(clubs, clubs, 0))}


def _desk(table, calculated):
    """Compare a computed order with the desk's independently filed order."""
    filed = DESKS[table]
    return {
        "filed": filed,
        "comparison": "agrees" if filed == calculated else "disagrees",
    }


def _cases(rng, count):
    """Sample table and edition identifiers without encoding the outcome in them."""
    for table in rng.sample(tuple(TABLES), count):
        yield {"table": table, "edition": TABLES[table][2]}


TABLE = Parameter(("table", "snapshot"))
EDITION = Parameter(("edition", "rule_card"))
LOOKUP = Call("standings", table="{table}", save_as="standing")
MATCH = Call("rules", edition="{standing.edition}", save_as="policy")
REPLAY = Call("rank", table="{table}", mode="{policy.mode}", save_as="calc")

SCHEMA = Schema(
    id="league_standings_three_way_minileague",
    offer_all_tools=True,
    tools=(
        Tool(
            "standings",
            ("find_points_tie", "read_tied_clubs"),
            (
                "Find the three-way points tie and linked rule edition.",
                "Read the tied cohort from the table.",
            ),
            (TABLE,),
        ),
        Tool(
            "scores",
            ("list_tie_scores", "read_head_to_head"),
            (
                "Read the tied clubs' raw results.",
                "List scores without ranking the tie.",
            ),
            (TABLE,),
        ),
        Tool(
            "rules",
            ("read_tie_edition", "get_minileague_rule"),
            (
                "Read criteria and split behavior by edition.",
                "Look up a mini-league rule card.",
            ),
            (EDITION,),
        ),
        Tool(
            "rank",
            ("replay_minileague", "calculate_tie_order"),
            (
                "Rank the tied clubs using the given split mode.",
                "Replay head-to-head with restart or continue.",
            ),
            (TABLE, Parameter(("mode", "split_behavior"))),
        ),
        Tool(
            "desk",
            ("check_desk_order", "compare_filed_ranking"),
            (
                "Compare a calculated order to the desk worksheet.",
                "Check the independent filed order against a calculation.",
            ),
            (TABLE, Parameter(("calculated", "computed_order"))),
        ),
    ),
    tasks=(
        Task(
            "official_order",
            (
                (
                    User(
                        (
                            "Work out {table}'s three-way tie using its own edition. Leave any dead heat tied.",
                            "How does the mini-table for {table} rank under the attached rules? Don't force a winner.",
                            "Apply the edition linked to {table} and give me the order, including any shared rank.",
                        )
                    ),
                    LOOKUP,
                    MATCH,
                    REPLAY,
                    Assistant(
                        (
                            "Using {policy.mode}: {calc.order}. An equals sign means a shared rank.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_split_modes",
            (
                (
                    User(
                        (
                            "For {table}, replay the same fixtures in both restart and continue mode. This is just a comparison.",
                            "What orders would restart and continue give on {table}? Run both, regardless of the official edition.",
                            "Show me the restart-versus-continue result for {table}, with any unresolved ranks left tied.",
                        )
                    ),
                    Call("rank", table="{table}", mode="restart", save_as="restart"),
                    Call(
                        "rank", table="{table}", mode="continue", save_as="continuation"
                    ),
                    Assistant(
                        ("Restart: {restart.order}. Continue: {continuation.order}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_desk",
            (
                (
                    User(
                        (
                            "Replay {table} under its linked rules and check whether the desk got the same order.",
                            "Does the desk worksheet for {table} agree with a fresh mini-table under its own rules?",
                            "Compare the filed order for {table} with the order from its attached edition. Don't edit either.",
                        )
                    ),
                    LOOKUP,
                    MATCH,
                    REPLAY,
                    Call(
                        "desk",
                        table="{table}",
                        calculated="{calc.order}",
                        save_as="audit",
                    ),
                    Assistant(
                        (
                            "Replay: {calc.order}. The desk {audit.comparison}: {audit.filed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cohort",
            (
                (
                    User(
                        (
                            "Who shares the points tie in {table}? Don't break the tie.",
                            "Just identify the clubs level on points in {table}.",
                            "For {table}, which clubs are in the three-way tie and on how many points?",
                        )
                    ),
                    LOOKUP,
                    Assistant(("{standing.tied} share {standing.points} points.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "fixtures",
            (
                (
                    User(
                        (
                            "Pull the head-to-head scores behind {table}; I don't need the ranking.",
                            "What were the scorelines between the tied clubs in {table}?",
                            "List the mini-league results for {table} as played, without sorting the standings.",
                        )
                    ),
                    Call("scores", table="{table}"),
                    Assistant(("{result.scores}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_text",
            (
                (
                    User(
                        (
                            "What does edition {edition} say to do when the mini-table splits?",
                            "Read the tie criteria and split procedure in {edition}, not the standings.",
                            "Does {edition} start the criteria over for a remaining tie? Give me the rule.",
                        )
                    ),
                    Call("rules", edition="{edition}"),
                    Assistant(("{result.criteria} {result.split}",)),
                ),
            ),
            _cases,
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "standings": _standings,
        "scores": _scores,
        "rules": _rules,
        "rank": _rank,
        "desk": _desk,
    }.items()
}
