"""Keep a fictional played score separate from an administrative forfeit award."""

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


_BRANCHES = ("standings", "record", "missing", "conflict", "wrong_score")


def _files():
    rng = Random(12893)
    branches = list(_BRANCHES) * 250
    rng.shuffle(branches)
    for number, branch in zip(
        rng.sample(range(1000, 10000), len(branches)), branches, strict=True
    ):
        played = (rng.randrange(6), rng.randrange(6))
        award_to = rng.choice(("home", "away"))
        goals = rng.choice((2, 3, 4))
        if branch == "standings":
            scope = "record and standings"
        elif branch == "record":
            scope = "record only"
        else:
            scope = rng.choice(("record only", "record and standings"))
        award = (award_to, goals, scope)
        if branch == "missing":
            register = None
        elif branch == "wrong_score":
            register = (
                award_to,
                rng.choice([score for score in (2, 3, 4) if score != goals]),
                scope,
            )
        elif branch == "conflict":
            other_side = "away" if award_to == "home" else "home"
            other_scope = (
                "record only"
                if scope == "record and standings"
                else "record and standings"
            )
            register = rng.choice(
                ((other_side, goals, scope), (award_to, goals, other_scope))
            )
        else:
            register = award
        policy = (rng.choice((2, 3, 4)), rng.choice((0, 1)))
        docket = f"D{rng.randrange(100, 1000)}"
        yield f"F{number}", (played, award, register, policy, docket)


FILES = dict(_files())


def _pair(home, away):
    return f"{home}-{away}"


def _describe(award):
    winner, goals, scope = award
    score = _pair(goals, 0) if winner == "home" else _pair(0, goals)
    return f"{winner} by forfeit ({score} home-away); {scope}"


def _played(game):
    return {"played": _pair(*FILES[game][0])}


def _decision(game):
    _, award, _, _, docket = FILES[game]
    return {"docket": docket, "entry": _describe(award)}


def _register(game, docket):
    _, _, award, _, filed_docket = FILES[game]
    return {
        "entry": "no entry"
        if award is None or docket != filed_docket
        else _describe(award)
    }


def _policy(game):
    win, loss = FILES[game][3]
    return {"winner_pts": win, "loser_pts": loss}


def _outcome(file):
    _, award, register, _, _ = file
    if register is None:
        return "missing"
    if register[0] == award[0] and register[2] == award[2] and register[1] != award[1]:
        return "wrong_score"
    if register != award:
        return "conflict"
    return "record" if award[2] == "record only" else "standings"


def _project(game, docket):
    played, award, _, (win, loss), filed_docket = FILES[game]
    if docket != filed_docket or _outcome(FILES[game]) != "standings":
        return {"status": "not authorized"}
    points = (win, loss) if award[0] == "home" else (loss, win)
    return {"played": _pair(*played), "table_pts": _pair(*points)}


def _cases(rng, count, *, branch=None):
    games = [
        game
        for game, file in FILES.items()
        if branch is None or _outcome(file) == branch
    ]
    for game in rng.sample(games, count):
        yield {"game": game}


GAME = Parameter(("game", "match_ref"))
DOCKET = Parameter(("docket", "order_ref"))
PLAYED = Call("played", game="{game}", save_as="played")
DECISION = Call("decision", game="{game}", save_as="decision")
PREVIEW = User(
    (
        "For {game}, show the played score separately from the forfeit entry. Check the signed order against the register; project table points only if both authorize them. Don't post anything.",
        "What should {game}'s forfeit look like on paper without overwriting the played score? Compare the order and register, and show standings points only if they agree and permit it.",
        "I need a read-only result preview for {game}: played score, corroborated administrative result, and table points if the signed decision and register both allow them.",
    )
)


def _preview_task(branch):
    trace = (
        PREVIEW,
        DECISION,
        Call("register", game="{game}", docket="{decision.docket}", save_as="register"),
    )
    if branch == "standings":
        trace += (
            Call("project", game="{game}", docket="{decision.docket}"),
            Assistant(
                (
                    "Played (home-away): {result.played}. Administrative: {decision.entry}. Projected standings points (home-away): {result.table_pts}. Nothing posted.",
                )
            ),
        )
    else:
        reply = {
            "record": "Played (home-away): {played.played}. Administrative: {decision.entry}. No standings points authorized.",
            "missing": "Played (home-away): {played.played}. The signed order has no register entry, so I can't confirm the forfeit or project standings points.",
            "conflict": "Played (home-away): {played.played}. Order: {decision.entry}. Register: {register.entry}. I can't confirm the administrative result or project points.",
            "wrong_score": "Played (home-away): {played.played}. The order and register agree on winner and scope, but give different scores: {decision.entry} vs. {register.entry}. No points projected or posted.",
        }[branch]
        trace += (PLAYED, Assistant((reply,)))
    return Task(f"preview_{branch}", (trace,), partial(_cases, branch=branch))


SCHEMA = Schema(
    id="sports_forfeit_record_representation",
    offer_all_tools=True,
    tools=(
        Tool(
            "played",
            ("read_played_score", "get_score_at_abandonment"),
            (
                "Read the score on the field before the forfeit.",
                "Get played goals, excluding any administrative award.",
            ),
            (GAME,),
        ),
        Tool(
            "decision",
            ("read_forfeit_order", "get_signed_award"),
            (
                "Read signed forfeit winner, score, scope and docket.",
                "Get the administrative order, including permitted uses.",
            ),
            (GAME,),
        ),
        Tool(
            "register",
            ("read_forfeit_register", "get_filed_disposition"),
            (
                "Read the separately kept register entry for an order.",
                "Get the clerk's independent entry on award and scope.",
            ),
            (GAME, DOCKET),
        ),
        Tool(
            "policy",
            ("read_forfeit_points_rule", "get_awarded_match_points"),
            (
                "Read table points for winner and loser when authorized.",
                "Get the forfeit points schedule, not the approval.",
            ),
            (GAME,),
        ),
        Tool(
            "project",
            ("preview_forfeit_points", "project_table_award"),
            (
                "Project points under a corroborated standings order; no writes.",
                "Compute authorized table points and retain the separate played score.",
            ),
            (GAME, DOCKET),
        ),
    ),
    tasks=(
        *(_preview_task(branch) for branch in _BRANCHES),
        Task(
            "played_only",
            (
                (
                    User(
                        (
                            "What was the score in play for {game}, not the forfeit award?",
                            "Just give me the home-away score when {game} was called off.",
                            "Read the on-field result for {game}; ignore the administrative score.",
                        )
                    ),
                    PLAYED,
                    Assistant(("Played home-away score: {played.played}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "order_only",
            (
                (
                    User(
                        (
                            "What did the signed order for {game} award, and what's its docket? No register check.",
                            "Read {game}'s signed forfeit order only. Include the scope and reference.",
                            "Give me the administrative decision as signed for {game}, not the score on the field.",
                        )
                    ),
                    DECISION,
                    Assistant(("Signed order {decision.docket}: {decision.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "points_rule_only",
            (
                (
                    User(
                        (
                            "What does {game}'s competition give the winner and loser of an authorized forfeit? Don't apply it.",
                            "Read the forfeit points rule for {game}, not whether it's authorized in this case.",
                            "Just look up the table points schedule for an authorized forfeit on {game}.",
                        )
                    ),
                    Call("policy", game="{game}"),
                    Assistant(
                        (
                            "When the forfeit applies to standings, the winner gets {result.winner_pts} points and the loser {result.loser_pts}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "played": (direct_case, _played),
    "decision": (direct_case, _decision),
    "register": (direct_case, _register),
    "policy": (direct_case, _policy),
    "project": (direct_case, _project),
}
