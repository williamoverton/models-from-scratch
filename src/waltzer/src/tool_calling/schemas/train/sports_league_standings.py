from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        win_points = rng.randint(2, 5)
        draw_points = rng.randint(0, win_points - 1)
        yield {
            "wins": str(rng.randint(0, 15)),
            "draws": str(rng.randint(0, 8)),
            "win_points": str(win_points),
            "draw_points": str(draw_points),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(wins, draws, win_points, draw_points):
    return str(int(wins) * int(win_points) + int(draws) * int(draw_points))


_DEDUCTIONS = {
    ("Alder Rovers", "2025"): 3,
    ("Alder Rovers", "2026"): 0,
    ("West Bay", "2025"): 0,
    ("West Bay", "2026"): 6,
    ("Vale Town", "2026"): 2,
}


def win_record_cases(rng, count):
    for _ in range(count):
        matches = rng.randrange(1, 39)
        wins = rng.randrange(matches + 1)
        draws = rng.randrange(matches - wins + 1)
        yield {
            "wins": str(wins),
            "draws": str(draws),
            "losses": str(matches - wins - draws),
        }


def draw_subtotal_cases(rng, count):
    for _ in range(count):
        yield {"draws": str(rng.randrange(13)), "draw_points": str(rng.randrange(4))}


def deduction_cases(rng, count):
    for _ in range(count):
        team, season = rng.choice(tuple(_DEDUCTIONS))
        yield {"team": team, "season": season}


def goals_cases(rng, count):
    for _ in range(count):
        yield {
            "goals_for": str(rng.randrange(91)),
            "goals_against": str(rng.randrange(91)),
        }


def resolve_win_percentage(wins, draws, losses):
    win_count = int(wins)
    matches = win_count + int(draws) + int(losses)
    percent = f"{100 * win_count / matches:.2f}".rstrip("0").rstrip(".")
    return f"{percent}%"


def resolve_draw_subtotal(draws, draw_points):
    return f"{int(draws) * int(draw_points)} points"


def resolve_deduction(team, season):
    return f"{_DEDUCTIONS[team, season]} points"


def resolve_goal_balance(goals_for, goals_against):
    balance = int(goals_for) - int(goals_against)
    return f"{balance:+d}" if balance else "0"


SCHEMA = Schema(
    id="sports_league_standings",
    tools=(
        Tool(
            id="sports_league_standings",
            names=(
                "calculate_league_points",
                "compute_standings_points",
                "calculate_standings_points",
                "compute_league_points",
                "total_league_points",
                "calculate_team_points",
                "compute_team_points",
                "sum_standings_points",
                "derive_league_points",
                "determine_team_points",
            ),
            descriptions=(
                "Calculate points from wins, draws, and the supplied points per result.",
                "Compute league points using the given scoring system.",
                "Multiply wins and draws by their respective point values and add them.",
                "Find a team's total points from wins and draws using the supplied rates.",
                "Calculate standings points from the counts and points per result.",
                "Determine league points under the specified win and draw values.",
                "Sum points earned for wins and draws.",
                "Compute a team's points using its wins, draws, and scoring rates.",
                "Derive the points total from win and draw counts and their values.",
                "Return the total points awarded for the given wins and draws.",
            ),
            parameters=(
                Parameter(names=("wins", "win_count")),
                Parameter(names=("draws", "draw_count")),
                Parameter(names=("win_points", "points_per_win")),
                Parameter(names=("draw_points", "points_per_draw")),
            ),
        ),
        Tool(
            id="calculate_win_percentage",
            names=("calculate_win_percentage",),
            descriptions=("Divide wins by total matches to give a win percentage.",),
            parameters=(
                Parameter(("wins",)),
                Parameter(("draws",)),
                Parameter(("losses",)),
            ),
        ),
        Tool(
            id="calculate_draw_point_subtotal",
            names=("calculate_draw_point_subtotal",),
            descriptions=("Return the points contributed by drawn matches alone.",),
            parameters=(Parameter(("draws",)), Parameter(("draw_points",))),
        ),
        Tool(
            id="lookup_league_point_deductions",
            names=("lookup_league_point_deductions",),
            descriptions=("Read disciplinary point deductions applied to a team.",),
            parameters=(Parameter(("team",)), Parameter(("season",))),
        ),
        Tool(
            id="calculate_goal_balance",
            names=("calculate_goal_balance",),
            descriptions=("Subtract goals conceded from goals scored.",),
            parameters=(Parameter(("goals_for",)), Parameter(("goals_against",))),
        ),
    ),
    tasks=(
        Task(
            id="points",
            traces=(
                (
                    User(
                        (
                            "A team has {wins} wins and {draws} draws. A win earns {win_points} points and a draw earns {draw_points}; losses earn zero. Calculate its points.",
                            "Calculate league points for {wins} wins and {draws} draws, at {win_points} per win and {draw_points} per draw; losses score zero.",
                            "What is the team's total with {wins} wins worth {win_points} points each and {draws} draws worth {draw_points} each? Losses earn zero.",
                            "A team's record includes {wins} wins and {draws} draws. Wins give {win_points}, draws {draw_points}, and losses zero points. Find its total.",
                            "Using {win_points} points per win, {draw_points} per draw, and zero per loss, total the points for {wins} wins and {draws} draws.",
                            "Work out the standings points: {wins} wins, {draws} draws, {win_points} points for a win, {draw_points} for a draw, zero for a loss.",
                            "How many points does a team with {wins} wins and {draws} draws have if wins are worth {win_points}, draws {draw_points}, and losses zero?",
                            "Find the league total for {wins} wins at {win_points} points and {draws} draws at {draw_points} points; losses have no points.",
                            "The scoring system gives {win_points} for a win, {draw_points} for a draw, and zero for a loss. Calculate points for {wins} wins and {draws} draws.",
                            "For {wins} wins and {draws} draws, sum the points at {win_points} per win and {draw_points} per draw; losses earn zero.",
                            "Determine the team's points from {wins} wins and {draws} draws, with {win_points} points per win, {draw_points} per draw, and none for losses.",
                        )
                    ),
                    Call("sports_league_standings"),
                    Assistant(("The team has {result} points.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_win_percentage",
            traces=(
                (
                    User(
                        (
                            "A team finished with {wins} wins, {draws} draws, and {losses} losses. What percentage of all matches did it win, to at most two decimals?",
                            "Given {wins} victories, {draws} ties, and {losses} defeats, express the share of matches won as a percent, rounded to two decimal places if needed.",
                        )
                    ),
                    Call("calculate_win_percentage"),
                    Assistant(
                        ("Win rate: {result}.", "It won {result} of all matches.")
                    ),
                ),
            ),
            cases=win_record_cases,
        ),
        Task(
            id="calculate_draw_point_subtotal",
            traces=(
                (
                    User(
                        (
                            "With {draws} draws worth {draw_points} points apiece, how many standings points came from draws alone?",
                            "Subtotal the points earned from the {draws} drawn matches at {draw_points} points each. Ignore wins and losses.",
                        )
                    ),
                    Call("calculate_draw_point_subtotal"),
                    Assistant(
                        (
                            "Subtotal from draws: {result}.",
                            "The draws contributed {result}.",
                        )
                    ),
                ),
            ),
            cases=draw_subtotal_cases,
        ),
        Task(
            id="lookup_league_point_deductions",
            traces=(
                (
                    User(
                        (
                            "How many points were deducted from {team} in the sample {season} league season?",
                            "For {team} in {season}, read the penalty in points from the sample league records.",
                        )
                    ),
                    Call("lookup_league_point_deductions"),
                    Assistant(
                        (
                            "Disciplinary deduction: {result}.",
                            "The league deducted {result}.",
                        )
                    ),
                ),
            ),
            cases=deduction_cases,
        ),
        Task(
            id="calculate_goal_balance",
            traces=(
                (
                    User(
                        (
                            "A team scored {goals_for} goals and conceded {goals_against}. Give its signed goal difference.",
                            "Subtract {goals_against} goals against from {goals_for} goals for. What is the goal differential?",
                        )
                    ),
                    Call("calculate_goal_balance"),
                    Assistant(
                        (
                            "Goal difference: {result}.",
                            "The goal differential is {result}.",
                        )
                    ),
                ),
            ),
            cases=goals_cases,
        ),
    ),
)


SIMULATIONS = {
    "sports_league_standings": (prepare, resolve),
    "calculate_win_percentage": (direct_case, resolve_win_percentage),
    "calculate_draw_point_subtotal": (direct_case, resolve_draw_subtotal),
    "lookup_league_point_deductions": (direct_case, resolve_deduction),
    "calculate_goal_balance": (direct_case, resolve_goal_balance),
}
