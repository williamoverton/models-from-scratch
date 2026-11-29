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
        names = rng.sample(("Aces", "Bears", "Comets", "Dragons", "Eagles"), 2)
        seeds = rng.sample(range(1, 9), 2)
        scores = [rng.randint(0, 5), rng.randint(0, 5)]
        yield {
            "team_a": names[0],
            "team_b": names[1],
            "score_a": str(scores[0]),
            "score_b": str(scores[1]),
            "seed_a": str(seeds[0]),
            "seed_b": str(seeds[1]),
        }


def prepare(*, task_id, case):
    a = (int(case["score_a"]), -int(case["seed_a"]))
    b = (int(case["score_b"]), -int(case["seed_b"]))
    return Decision(
        fields=case, arguments={"team": case["team_a"] if a > b else case["team_b"]}
    )


def resolve(team):
    return f"Advanced team: {team}."


_BRACKET_SLOTS = {
    "QF-A": "Oak Arena, Saturday 14:00",
    "QF-B": "Creek Court, Saturday 16:30",
    "SF-A": "Hill Pavilion, Sunday 11:15",
    "SF-B": "Oak Arena, Sunday 15:00",
}


def bracket_slot_cases(rng, count):
    for _ in range(count):
        yield {"slot_id": rng.choice(tuple(_BRACKET_SLOTS))}


def elimination_cases(rng, count):
    for _ in range(count):
        yield {
            "team": rng.choice(("Aces", "Bears", "Comets", "Dragons", "Eagles")),
            "round": rng.choice(("group stage", "quarterfinal", "semifinal")),
        }


def seed_order_cases(rng, count):
    for index, case in enumerate(cases(rng, count)):
        if index % 2 == 0:
            behind, ahead = sorted(rng.sample(range(6), 2))
            score_a, score_b = (
                (behind, ahead)
                if int(case["seed_a"]) < int(case["seed_b"])
                else (ahead, behind)
            )
            case.update(score_a=str(score_a), score_b=str(score_b))
        yield case


def prepare_seed_order(*, task_id, case):
    return Decision(
        fields=case,
        arguments={key: case[key] for key in ("team_a", "seed_a", "team_b", "seed_b")},
    )


def prepare_scoreline(*, task_id, case):
    return Decision(
        fields=case,
        arguments={
            key: case[key] for key in ("team_a", "score_a", "team_b", "score_b")
        },
    )


def resolve_seed_order(team_a, seed_a, team_b, seed_b):
    ordered = sorted(((int(seed_a), team_a), (int(seed_b), team_b)))
    return ", ".join(team for _, team in ordered)


def resolve_scoreline(team_a, score_a, team_b, score_b):
    return f"{team_a} {int(score_a)}–{int(score_b)} {team_b}"


def resolve_bracket_slot(slot_id):
    return _BRACKET_SLOTS[slot_id]


def resolve_elimination(team, round):
    return f"{team} eliminated in the {round}"


SCHEMA = Schema(
    id="sports_tournament_advancement",
    tools=(
        Tool(
            id="sports_tournament_advancement",
            names=(
                "advance_tournament_team",
                "record_advancing_team",
                "report_advancing_team",
                "submit_advancing_team",
                "register_advancing_team",
                "announce_advancing_team",
                "declare_advancing_team",
                "save_advancing_team",
                "set_advancing_team",
                "mark_team_advanced",
            ),
            descriptions=(
                "Advance the selected team by name.",
                "Record the selected team as advancing.",
                "Report the name of the advancing team.",
                "Submit the chosen team as the team that advanced.",
                "Register the selected team for advancement.",
                "Announce which named team advances.",
                "Declare the selected team as advancing.",
                "Save the name of the team advancing.",
                "Set the advancing team to the supplied name.",
                "Mark the specified team as having advanced.",
            ),
            parameters=(Parameter(names=("team", "team_id")),),
        ),
        Tool(
            id="record_tournament_scoreline",
            names=("record_tournament_scoreline",),
            descriptions=(
                "Record the scores for both teams without assigning advancement.",
            ),
            parameters=(
                Parameter(("team_a",)),
                Parameter(("score_a",)),
                Parameter(("team_b",)),
                Parameter(("score_b",)),
            ),
        ),
        Tool(
            id="rank_teams_by_seed",
            names=("rank_teams_by_seed",),
            descriptions=(
                "Order two teams by their existing seed numbers without using scores.",
            ),
            parameters=(
                Parameter(("team_a",)),
                Parameter(("seed_a",)),
                Parameter(("team_b",)),
                Parameter(("seed_b",)),
            ),
        ),
        Tool(
            id="get_next_bracket_slot",
            names=("get_next_bracket_slot",),
            descriptions=(
                "Read the scheduled next-round venue and time for a bracket slot.",
            ),
            parameters=(Parameter(("slot_id",)),),
        ),
        Tool(
            id="record_tournament_elimination",
            names=("record_tournament_elimination",),
            descriptions=("Record a named team as eliminated from the tournament.",),
            parameters=(Parameter(("team",)), Parameter(("round",))),
        ),
    ),
    tasks=(
        Task(
            id="advance",
            traces=(
                (
                    User(
                        (
                            "Tournament match: {team_a} scored {score_a} with seed {seed_a}; {team_b} scored {score_b} with seed {seed_b}. Advance the higher-scoring team. If scores tie, advance the team with the lower seed number. Which team advances?",
                            "Who advances between {team_a} ({score_a}, seed {seed_a}) and {team_b} ({score_b}, seed {seed_b})? Higher score wins; a tie goes to the lower seed number.",
                            "Select the advancing team: {team_a} scored {score_a} and is seed {seed_a}; {team_b} scored {score_b} and is seed {seed_b}. Use higher score, then lower seed number on a tie.",
                            "In this tournament, {team_a} has {score_a} points and seed {seed_a}, while {team_b} has {score_b} points and seed {seed_b}. Advance the higher scorer, breaking ties by lower seed number.",
                            "Determine who advances: {team_a}, score {score_a}, seed {seed_a}; {team_b}, score {score_b}, seed {seed_b}. Higher score takes precedence; tied scores favor the lower seed number.",
                            "A match ends {team_a} {score_a}, {team_b} {score_b}; their seeds are {seed_a} and {seed_b}, respectively. Which advances on higher score, or lower seed number if tied?",
                            "Choose the team to advance from {team_a} (score {score_a}, seed {seed_a}) and {team_b} (score {score_b}, seed {seed_b}). Highest score wins; tied scores go to the lower seed number.",
                            "With {team_a} at {score_a} and seed {seed_a}, and {team_b} at {score_b} and seed {seed_b}, identify the advancing team. Higher score advances, with lower seed number deciding ties.",
                            "Tournament result: {team_a} scored {score_a} as seed {seed_a}; {team_b} scored {score_b} as seed {seed_b}. Advance the higher score, or the lower seed number if tied.",
                            "Which team progresses? {team_a}: {score_a}, seed {seed_a}; {team_b}: {score_b}, seed {seed_b}. The higher score advances, and a score tie favors the lower seed number.",
                            "Apply the advancement rule to {team_a} ({score_a}, seed {seed_a}) versus {team_b} ({score_b}, seed {seed_b}): higher score first, then lower seed number if tied.",
                        )
                    ),
                    Call("sports_tournament_advancement"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="rank_teams_by_seed",
            traces=(
                (
                    User(
                        (
                            "For the bracket listing, put {team_a} (seed {seed_a}, scored {score_a}) and {team_b} (seed {seed_b}, scored {score_b}) in ascending seed order. Ignore the scores.",
                            "Even after a {score_a}–{score_b} match, order {team_a} (seed {seed_a}) and {team_b} (seed {seed_b}) by seed number, lowest first.",
                        )
                    ),
                    Call("rank_teams_by_seed"),
                    Assistant(
                        (
                            "Seed order: {result}.",
                            "From lowest seed number to highest: {result}.",
                        )
                    ),
                ),
            ),
            cases=seed_order_cases,
        ),
        Task(
            id="record_tournament_scoreline",
            traces=(
                (
                    User(
                        (
                            "Enter the result {team_a} {score_a}, {team_b} {score_b} in the tournament scoresheet without advancing a team.",
                            "Save only the match scores: {team_a} scored {score_a} and {team_b} scored {score_b}. Leave the bracket alone.",
                        )
                    ),
                    Call("record_tournament_scoreline"),
                    Assistant(
                        ("Recorded scoreline: {result}.", "Scores logged: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_next_bracket_slot",
            traces=(
                (
                    User(
                        (
                            "In the sample bracket, when and where is game slot {slot_id} scheduled?",
                            "Check the scheduled venue and local start time for sample bracket slot {slot_id}.",
                        )
                    ),
                    Call("get_next_bracket_slot"),
                    Assistant(
                        ("Scheduled slot: {result}.", "The bracket lists {result}.")
                    ),
                ),
            ),
            cases=bracket_slot_cases,
        ),
        Task(
            id="record_tournament_elimination",
            traces=(
                (
                    User(
                        (
                            "Record that {team} went out in the {round} of the tournament.",
                            "Mark {team} as eliminated in the {round} without advancing a replacement.",
                        )
                    ),
                    Call("record_tournament_elimination"),
                    Assistant(("{result}.", "Bracket record: {result}.")),
                ),
            ),
            cases=elimination_cases,
        ),
    ),
)


SIMULATIONS = {
    "sports_tournament_advancement": (prepare, resolve),
    "rank_teams_by_seed": (prepare_seed_order, resolve_seed_order),
    "record_tournament_scoreline": (prepare_scoreline, resolve_scoreline),
    "get_next_bracket_slot": (direct_case, resolve_bracket_slot),
    "record_tournament_elimination": (direct_case, resolve_elimination),
}
