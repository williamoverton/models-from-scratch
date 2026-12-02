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


_SCORES = {
    "Tideglass": ("flute", "clarinet", "cello"),
    "Autumn Steps": ("clarinet", "viola", "cello"),
    "Lantern Waltz": ("flute", "viola", "piano"),
}
_ROSTERS = {
    "Quay Trio": {
        "Mina Lo": ("QT-4", "flute"),
        "Paz Reed": ("QT-7", "cello"),
        "Nell Shaw": ("QT-9", "clarinet"),
    },
    "Fern Players": {
        "Mina Lo": ("FP-3", "flute"),
        "Oren Moss": ("FP-6", "viola"),
        "Luz Pike": ("FP-8", "piano"),
    },
    "Bridge Group": {
        "Paz Reed": ("BG-1", "cello"),
        "Nell Shaw": ("BG-3", "clarinet"),
        "Oren Moss": ("BG-5", "viola"),
    },
}
_SLOTS = {
    "Quay Trio": {
        "Tuesday": ("18:30–19:15", "20:00–20:30"),
        "Thursday": ("18:00–19:00",),
    },
    "Fern Players": {"Tuesday": ("17:00–18:30",), "Thursday": ()},
    "Bridge Group": {"Tuesday": (), "Thursday": ("16:30–17:00", "18:00–19:30")},
}


def _score_cases(rng, count):
    for _ in range(count):
        yield {"piece": rng.choice(tuple(_SCORES))}


def _coverage_cases(rng, count):
    for _ in range(count):
        yield {
            "piece": rng.choice(tuple(_SCORES)),
            "ensemble": rng.choice(tuple(_ROSTERS)),
        }


def _slot_cases(rng, count):
    for _ in range(count):
        yield {
            "ensemble": rng.choice(tuple(_ROSTERS)),
            "day": rng.choice(("Tuesday", "Thursday")),
            "minutes": rng.choice(("30", "45", "60", "75")),
        }


def _member_cases(rng, count):
    for _ in range(count):
        ensemble = rng.choice(tuple(_ROSTERS))
        members = ", ".join(rng.sample(tuple(_ROSTERS[ensemble]), 2))
        yield {
            "ensemble": ensemble,
            "members": members,
            "notice": rng.choice(
                (
                    "Bring a pencil.",
                    "Use the stage door.",
                    "Bring a folding stand.",
                    "Bring both score editions.",
                )
            ),
        }


def _instrumentation(piece):
    return f"{piece} calls for {', '.join(_SCORES[piece])}."


def _coverage(ensemble, piece):
    roster_parts = {part: member for member, (_, part) in _ROSTERS[ensemble].items()}
    staffed = [
        f"{part}: {roster_parts[part]}"
        for part in _SCORES[piece]
        if part in roster_parts
    ]
    gaps = [part for part in _SCORES[piece] if part not in roster_parts]
    return f"{ensemble}, {piece}: {'; '.join(staffed)}. Uncovered: {', '.join(gaps) or 'none'}."


def _minutes(clock):
    hour, minute = map(int, clock.split(":"))
    return 60 * hour + minute


def _availability(ensemble, day, minutes):
    fits = []
    for window in _SLOTS[ensemble][day]:
        start, end = window.split("–")
        if _minutes(end) - _minutes(start) >= int(minutes):
            fits.append(window)
    if not fits:
        return f"{ensemble} has no free {minutes}-minute block on {day}."
    return (
        f"{ensemble} on {day}, free for at least {minutes} minutes: {', '.join(fits)}."
    )


def _member_ids(ensemble, members):
    roster = _ROSTERS[ensemble]
    names = members.split(", ")
    return {
        "ids": ", ".join(roster[name][0] for name in names),
        "listing": "; ".join(f"{name}: {roster[name][0]}" for name in names),
    }


def _send_notice(ensemble, recipients, notice):
    by_id = {member_id: name for name, (member_id, _) in _ROSTERS[ensemble].items()}
    names = ", ".join(by_id[member_id] for member_id in recipients.split(", "))
    return f"Sent to {names} on the {ensemble} roster only: {notice}"


SCHEMA = Schema(
    id="music_ensemble_rehearsal",
    tools=(
        Tool(
            "score",
            ("read_score_parts", "score_instruments"),
            (
                "List the instruments prescribed by a score.",
                "Get written instrumentation for a piece, regardless of roster.",
            ),
            (Parameter(("piece", "score_title")),),
        ),
        Tool(
            "coverage",
            ("check_roster_coverage", "rehearsal_part_matches"),
            (
                "Match an ensemble roster to a score and report uncovered parts.",
                "Check who can cover each written part in a named group.",
            ),
            (Parameter(("ensemble", "group")), Parameter(("piece", "work"))),
        ),
        Tool(
            "time",
            ("find_rehearsal_windows", "rehearsal_free_blocks"),
            (
                "Find a group's free blocks on a day that fit a given duration.",
                "Read available rehearsal times by weekday and minimum minutes.",
            ),
            (
                Parameter(("ensemble", "group_name")),
                Parameter(("day", "weekday")),
                Parameter(("minutes", "duration_minutes")),
            ),
        ),
        Tool(
            "roster",
            ("resolve_roster_members", "member_codes_by_name"),
            (
                "Resolve specific names to member IDs within an ensemble.",
                "Look up codes for a comma-separated list of players on one roster.",
            ),
            (
                Parameter(("ensemble", "roster_name")),
                Parameter(("members", "player_names")),
            ),
        ),
        Tool(
            "notice",
            ("send_player_notice", "deliver_rehearsal_message"),
            (
                "Send a notice only to the supplied comma-separated roster IDs.",
                "Deliver a rehearsal message to exact member codes within a group.",
            ),
            (
                Parameter(("ensemble", "group_name")),
                Parameter(("recipients", "member_ids")),
                Parameter(("notice", "message")),
            ),
        ),
    ),
    tasks=(
        Task(
            "written_parts",
            (
                (
                    User(
                        (
                            "What instruments does {piece} call for?",
                            "Before I pick the players, tell me the parts written in {piece}.",
                            "What's the original scoring for {piece}, independently of our lineup?",
                        )
                    ),
                    Call("score"),
                    Assistant(("{result}",)),
                ),
            ),
            _score_cases,
        ),
        Task(
            "missing_parts",
            (
                (
                    User(
                        (
                            "With {ensemble} playing {piece}, who's covering which part, and what's missing?",
                            "Can {ensemble}'s current players cover {piece}? Tell me which parts still need someone.",
                            "Match {piece} to the players already in {ensemble}; are any parts open?",
                        )
                    ),
                    Call("coverage"),
                    Assistant(("{result}",)),
                ),
            ),
            _coverage_cases,
        ),
        Task(
            "available_time",
            (
                (
                    User(
                        (
                            "Where can {ensemble} fit {minutes} minutes of rehearsal on {day}?",
                            "On {day} I need at least {minutes} minutes with {ensemble}. Which free windows work?",
                            "Give me the {day} time blocks long enough for a {minutes}-minute run with {ensemble}.",
                        )
                    ),
                    Call("time"),
                    Assistant(("{result}",)),
                ),
            ),
            _slot_cases,
        ),
        Task(
            "recipient_preview",
            (
                (
                    User(
                        (
                            "Which {ensemble} member codes go with these names: {members}?",
                            "Before I prepare the note, confirm the IDs for {members} on the {ensemble} roster.",
                            "For the {ensemble} entries for {members}, give me just the names and roster codes.",
                        )
                    ),
                    Call("roster", ensemble="{ensemble}", members="{members}"),
                    Assistant(("{result.listing}",)),
                ),
            ),
            _member_cases,
        ),
        Task(
            "send_to_exact_players",
            (
                (
                    User(
                        (
                            "Only these players in {ensemble} should get the note: {members}. Send: {notice}",
                            "Tell {members} on the {ensemble} roster, and nobody else: {notice}",
                            "Please deliver '{notice}' to {members} in {ensemble}, not the whole group.",
                        )
                    ),
                    Call(
                        "roster",
                        ensemble="{ensemble}",
                        members="{members}",
                        save_as="targets",
                    ),
                    Call(
                        "notice",
                        ensemble="{ensemble}",
                        recipients="{targets.ids}",
                        notice="{notice}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _member_cases,
        ),
        Task(
            "coverage_then_unspecified_audience",
            (
                (
                    User(
                        (
                            "Check part coverage for {ensemble} on {piece} and send the relevant people a reminder.",
                            "Who is covering {piece} in {ensemble}? Please also remind whoever needs it.",
                            "Find the covered and uncovered parts for {piece} with {ensemble}, then let the right people know.",
                        )
                    ),
                    Call("coverage"),
                    Assistant(
                        (
                            "{result} Who exactly should I notify, and what should the note say? Nothing was sent.",
                        )
                    ),
                ),
            ),
            _coverage_cases,
        ),
    ),
)

SIMULATIONS = {
    "score": (direct_case, _instrumentation),
    "coverage": (direct_case, _coverage),
    "time": (direct_case, _availability),
    "roster": (direct_case, _member_ids),
    "notice": (direct_case, _send_notice),
}
