"""Separate board-league eligibility and official rank from audience visibility."""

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


STYLES = {
    "competition": "Ties share a rank and leave gaps (1, 1, 3).",
    "dense": "Ties share a rank without gaps (1, 1, 2).",
}
AUDIENCES = ("club", "visitor")


def _rank(points, style):
    ordered = sorted(points, key=lambda name: (-points[name], name))
    ranks = {}
    previous = None
    rank = 0
    for index, name in enumerate(ordered, 1):
        score = points[name]
        if score != previous:
            rank = index if style == "competition" else rank + 1
        ranks[name] = rank
        previous = score
    return ranks


def _display(ranks, hidden):
    return (
        ", ".join(
            f"{name}={place}" for name, place in ranks.items() if name not in hidden
        )
        or "none"
    )


def _boards():
    rng = Random(402404)
    for ref in rng.sample(range(1000, 9999), 240):
        names = rng.sample(
            ("Elm", "Kite", "Moth", "Loom", "Fern", "Reed", "Oak", "Ash"), 6
        )
        ineligible = rng.choice(names)
        tally = {name: rng.randint(4, 8) for name in names}
        points = {name: score for name, score in tally.items() if name != ineligible}
        style = rng.choice(tuple(STYLES))
        hidden = {
            audience: set(rng.sample(names, size))
            for audience, size in zip(AUDIENCES, (1, 3), strict=True)
        }
        exports = {}
        for audience, mask in hidden.items():
            # The saved export records can come from an earlier display implementation.
            method = rng.choice(("full", "full", "visible", "other"))
            source = (
                {name: score for name, score in points.items() if name not in mask}
                if method == "visible"
                else points
            )
            used_style = (
                next(s for s in STYLES if s != style) if method == "other" else style
            )
            exports[audience] = _display(_rank(source, used_style), mask)
        yield f"D{ref}", (style, points, ineligible, tally[ineligible], hidden, exports)


BOARDS = dict(_boards())


def _policy(board):
    style = BOARDS[board][0]
    return {
        "style": style,
        "rule": STYLES[style] + " Rank all eligible teams by points, then hide rows.",
    }


def _eligible(board):
    _, points, name, score, _, _ = BOARDS[board]
    return {
        "eligible": ", ".join(
            f"{team} {value}" for team, value in sorted(points.items())
        ),
        "excluded": f"{name} {score}",
    }


def _masks(board):
    return {
        "hidden": "; ".join(
            f"{audience}: {', '.join(sorted(mask))}"
            for audience, mask in BOARDS[board][4].items()
        )
    }


def _preview(board, audience, style):
    _, points, _, _, hidden, _ = BOARDS[board]
    return {"rows": _display(_rank(points, style), hidden[audience])}


def _audit(board, audience, expected):
    saved = BOARDS[board][5][audience]
    return {
        "saved": saved,
        "finding": "agrees with" if saved == expected else "differs from",
    }


def _cases(rng, count):
    for ref in rng.sample(tuple(BOARDS), count):
        yield {"board": ref, "audience": rng.choice(AUDIENCES)}


BOARD = Parameter(("board", "standings_id"))
AUDIENCE = Parameter(("audience", "view"))
POLICY = Call("policy", board="{board}", save_as="rules")
PREVIEW = Call(
    "preview",
    board="{board}",
    audience="{audience}",
    style="{rules.style}",
    save_as="draft",
)

SCHEMA = Schema(
    "board_league_leaderboard_rank_visibility_policy",
    tools=(
        Tool(
            "policy",
            ("read_board_rank_rule", "standings_rank_policy"),
            (
                "Read the official ranking convention.",
                "Look up the board's tie and visibility rule.",
            ),
            (BOARD,),
        ),
        Tool(
            "eligible",
            ("board_points_roster", "standings_eligibility"),
            (
                "Show eligible points and the excluded entry.",
                "Read entrants' points and eligibility, not ranks.",
            ),
            (BOARD,),
        ),
        Tool(
            "masks",
            ("audience_filters", "read_hidden_rows"),
            (
                "List which names each audience hides.",
                "Read the club and visitor row masks.",
            ),
            (BOARD,),
        ),
        Tool(
            "preview",
            ("preview_visible_ranks", "dry_run_board_rows"),
            (
                "Rank the full eligible board, then apply an audience mask.",
                "Preview visible rows with their full-population ranks.",
            ),
            (BOARD, AUDIENCE, Parameter(("style", "tie_rule"))),
        ),
        Tool(
            "audit",
            ("compare_saved_board", "check_export_ranks"),
            (
                "Compare expected visible rows to the saved export.",
                "Audit the audience export against an expected ranking.",
            ),
            (BOARD, AUDIENCE, Parameter(("expected", "expected_rows"))),
        ),
    ),
    tasks=(
        Task(
            "ranking_rule",
            (
                (
                    User(
                        (
                            "Does {board} use dense or competition ranks?",
                            "Read how ties and hidden rows work on {board}.",
                            "Which ranking convention is official for {board}?",
                        )
                    ),
                    POLICY,
                    Assistant(("{rules.style}: {rules.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "eligibility",
            (
                (
                    User(
                        (
                            "Show the points and eligibility for {board}; no audience filter.",
                            "Who is in the ranking pool on {board}, and who is ineligible?",
                            "For {board}, give the raw eligible tally, not a display preview.",
                        )
                    ),
                    Call("eligible", board="{board}"),
                    Assistant(
                        ("Eligible: {result.eligible}. Ineligible: {result.excluded}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "view_not_chosen",
            (
                (
                    User(
                        (
                            "I haven't picked a view for {board}. Which rows would each audience hide?",
                            "Before I choose a {board} preview, list the rows hidden per audience.",
                            "Don't prepare a single view for {board} yet; show both visibility masks.",
                        )
                    ),
                    Call("masks", board="{board}"),
                    Assistant(
                        (
                            "Hidden rows — {result.hidden}. These masks don't change eligibility.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Preview the {audience} standings on {board} using the official ranks. Don't publish.",
                            "What rank numbers would the {audience} view of {board} display under the actual rule?",
                            "Dry-run {board} for the {audience} audience. Keep ranks from the full eligible set.",
                        )
                    ),
                    POLICY,
                    PREVIEW,
                    Assistant(
                        (
                            "{audience} preview ({rules.style} ranks): {draft.rows}. Nothing published.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_export",
            (
                (
                    User(
                        (
                            "Check the saved {audience} export for {board} against a fresh official-rank preview.",
                            "Does the existing {board} export for {audience} preserve the right ranks? Verify only.",
                            "Audit {board}'s saved {audience} rows against the roster and official rule; don't publish.",
                        )
                    ),
                    POLICY,
                    PREVIEW,
                    Call(
                        "audit",
                        board="{board}",
                        audience="{audience}",
                        expected="{draft.rows}",
                    ),
                    Assistant(
                        (
                            "Saved {result.saved} {result.finding} expected {draft.rows}. Nothing published.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("policy", _policy),
        ("eligible", _eligible),
        ("masks", _masks),
        ("preview", _preview),
        ("audit", _audit),
    )
}
