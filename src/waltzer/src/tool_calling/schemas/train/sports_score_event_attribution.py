"""Correct individual basketball credits without reversing valid team points."""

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


PLAYERS = (
    "Alvarez",
    "Blake",
    "Chen",
    "Diaz",
    "Ellis",
    "Foster",
    "Gupta",
    "Hayes",
    "Ito",
    "Jones",
)
BOTH_CONFIRMED = (True, True)
SCORER_CONFIRMED = (True, False)
ASSIST_CONFIRMED = (False, True)
NEITHER_CONFIRMED = (False, False)


def _games():
    rng = Random(70918)
    branches = [
        BOTH_CONFIRMED,
        SCORER_CONFIRMED,
        ASSIST_CONFIRMED,
        NEITHER_CONFIRMED,
    ] * 300
    refs = rng.sample(range(10000, 99999), 2 * len(branches))
    rng.shuffle(branches)
    for index, (scorer_confirmed, assist_confirmed) in enumerate(branches):
        play, receipt = map(str, refs[2 * index : 2 * index + 2])
        a, b, c, d = rng.sample(PLAYERS, 4)
        old = a, rng.choice((b, "unassisted"))
        official = rng.choice((a, c)), rng.choice((d, "unassisted"))
        if official == old:
            official = c, d
        # A delayed stats feed can still carry all or part of the old credit.
        posted = rng.choice((official, official, (official[0], old[1]), old))
        team = rng.choice(("Owls", "Sparks", "Rockets", "Foxes", "Comets"))
        points = rng.choice((1, 2, 2, 3) if assist_confirmed else (2, 2, 3))
        if points == 1:
            old = old[0], "unassisted"
            official = c, "unassisted"
            posted = rng.choice((official, official, old))
        evidence = (
            official[0] if scorer_confirmed else None,
            official[1] if assist_confirmed else None,
        )
        yield (
            play,
            (team, points, rng.randrange(22, 110), old, evidence, receipt),
            receipt,
            posted,
        )


PLAYS, POSTINGS = {}, {}
for _play, _row, _receipt, _posted in _games():
    PLAYS[_play] = _row
    POSTINGS[_receipt] = _posted


def _credit(play):
    scorer, assist = PLAYS[play][3]
    return {"scorer": scorer, "assist": assist}


def _team(play):
    team, points, total, *_ = PLAYS[play]
    return {"team": team, "points": points, "total": total}


def _review(play):
    scorer, assist = PLAYS[play][4]
    result = {}
    findings = []
    for role, value in (("scorer", scorer), ("assist", assist)):
        if value is None:
            findings.append(f"{role} not confirmed")
        else:
            result[role] = value
            findings.append(f"{role} {value} confirmed")
    return {**result, "finding": "; ".join(findings)}


def _edit(play, scorer, assist):
    _, _, _, _, verified, receipt = PLAYS[play]
    if None in verified or verified != (scorer, assist):
        return {"status": "not saved: both credits require verified evidence"}
    return {
        "receipt": receipt,
        "status": "individual credits saved; no team adjustment",
    }


def _posted(receipt, scorer, assist):
    posted_scorer, posted_assist = POSTINGS[receipt]
    return {
        "scorer": posted_scorer,
        "assist": posted_assist,
        "check": "matches"
        if (posted_scorer, posted_assist) == (scorer, assist)
        else "does not match",
    }


def _cases(confirmed=None):
    def cases(rng, count):
        eligible = [
            play
            for play, row in PLAYS.items()
            if confirmed is None
            or tuple(value is not None for value in row[4]) == confirmed
        ]
        for play in rng.sample(eligible, count):
            yield {"play": play}

    return cases


PLAY = Parameter(("play", "event_ref"))
SCORER = Parameter(("scorer", "made_by"))
ASSIST = Parameter(("assist", "assisted_by"))
REVIEW = Call("review", play="{play}")
CORRECT = User(
    (
        "Leave the team points for play {play} in place. If review confirms both individual credits, save them and check what's posted.",
        "Fix who's credited for {play} only if the review settles both scorer and assist. Don't touch the score. Verify the posting.",
        "For play {play}, check the scorer and assist. Apply and verify the individual correction only if both are confirmed; keep team points.",
    )
)

SCHEMA = Schema(
    "sports_score_event_attribution",
    tools=(
        Tool(
            "credit",
            ("event_box_credit", "read_attribution"),
            (
                "Read the scorer and assist currently credited.",
                "Show listed individual credits for one play.",
            ),
            (PLAY,),
        ),
        Tool(
            "team",
            ("team_points_for_play", "scoreboard_event"),
            (
                "Read the team's points and total for a play.",
                "Find the team scorebook entry, not player credit.",
            ),
            (PLAY,),
        ),
        Tool(
            "review",
            ("review_stat_evidence", "official_credit_check"),
            (
                "Read the video review's scorer and assist finding.",
                "Check which individual credits the review confirms.",
            ),
            (PLAY,),
        ),
        Tool(
            "edit",
            ("save_player_credits", "correct_attribution"),
            (
                "Replace scorer and assist without changing team points.",
                "Save verified individual credits only.",
            ),
            (PLAY, SCORER, ASSIST),
        ),
        Tool(
            "posted",
            ("verify_box_posting", "readback_player_credits"),
            (
                "Compare public box credits with the expected pair.",
                "Check the posted scorer and assist by receipt.",
            ),
            (Parameter(("receipt", "change_ref")), SCORER, ASSIST),
        ),
    ),
    tasks=(
        Task(
            "team_only",
            (
                (
                    User(
                        (
                            "What team got the points for {play}, how many, and what was its running total? No player stats needed.",
                            "For play {play}, read the team scorebook line, including the post-play total.",
                            "Check the team points for {play} and the new total. I'm not asking who scored.",
                        )
                    ),
                    Call("team", play="{play}"),
                    Assistant(
                        (
                            "{result.team} added {result.points}; its total became {result.total}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "credit_only",
            (
                (
                    User(
                        (
                            "Who's listed as scorer and assist for {play}? Don't review or change anything.",
                            "Read today's box credit on play {play}: scorer and assist, as entered.",
                            "For event {play}, tell me the individual credits on file without correcting them.",
                        )
                    ),
                    Call("credit", play="{play}"),
                    Assistant(("Scorer: {result.scorer}. Assist: {result.assist}.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "score_and_credit",
            (
                (
                    User(
                        (
                            "Read the team scorebook for play {play} first, then the scorer and assist in the box. Don't reconcile or edit either.",
                            "For {play}, start with the team points and running total, then report the listed scorer and assist.",
                            "Check the team entry for {play}, then pull both player credits as listed. This is read-only.",
                        )
                    ),
                    Call("team", save_as="scoreline", play="{play}"),
                    Call("credit", play="{play}"),
                    Assistant(
                        (
                            "{scoreline.team} gained {scoreline.points}, bringing its total to {scoreline.total}. The box lists scorer {result.scorer} and assist {result.assist}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "review_only",
            (
                (
                    User(
                        (
                            "Has the video review settled the scorer and assist for {play}? Just report its finding.",
                            "Read the official attribution review for play {play}. Don't save a correction.",
                            "What did the review find about the individual credits on {play}? Leave both records alone.",
                        )
                    ),
                    REVIEW,
                    Assistant(("Review: {result.finding}. Nothing was changed.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "confirmed_correction",
            (
                (
                    CORRECT,
                    REVIEW,
                    Call(
                        "edit",
                        save_as="change",
                        play="{play}",
                        scorer="{result.scorer}",
                        assist="{result.assist}",
                    ),
                    Call(
                        "posted",
                        save_as="public",
                        receipt="{change.receipt}",
                        scorer="{result.scorer}",
                        assist="{result.assist}",
                    ),
                    Assistant(
                        (
                            "Saved scorer {result.scorer} and assist {result.assist}; team points are unchanged. The posting ({public.scorer}, {public.assist}) {public.check} the correction.",
                        )
                    ),
                ),
            ),
            _cases(BOTH_CONFIRMED),
        ),
        Task(
            "scorer_only_confirmation",
            (
                (
                    CORRECT,
                    REVIEW,
                    Assistant(
                        (
                            "Review confirmed {result.scorer} as the scorer but did not confirm the assist. I left both individual credits and team points unchanged.",
                        )
                    ),
                ),
            ),
            _cases(SCORER_CONFIRMED),
        ),
        Task(
            "assist_only_confirmation",
            (
                (
                    CORRECT,
                    REVIEW,
                    Assistant(
                        (
                            "Review confirmed the assist as {result.assist} but did not confirm the scorer. I left both individual credits and team points unchanged.",
                        )
                    ),
                ),
            ),
            _cases(ASSIST_CONFIRMED),
        ),
        Task(
            "pending_correction",
            (
                (
                    CORRECT,
                    REVIEW,
                    Assistant(
                        (
                            "The review hasn't confirmed either the scorer or the assist. I left the individual credits and team points unchanged.",
                        )
                    ),
                ),
            ),
            _cases(NEITHER_CONFIRMED),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "credit": (direct_case, _credit),
    "team": (direct_case, _team),
    "review": (direct_case, _review),
    "edit": (direct_case, _edit),
    "posted": (direct_case, _posted),
}
