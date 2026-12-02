"""Find maximum-weight whole-session attendance without registering anyone."""

from itertools import combinations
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


def _forums():
    rng = Random(67241)
    titles = ("Kelp", "Slate", "Ink", "Wind", "Beams", "Pollen", "Snow", "Waves")
    for number in rng.sample(range(10000, 99999), 320):
        names = rng.sample(titles, 5)
        start = rng.randrange(540, 841, 15)
        block = rng.choice((20, 25, 30))
        split, close = start + block, start + 2 * block
        second = rng.choice(
            ((start, split), (start + 5, split - 5), (start + 5, split + 5))
        )
        fourth = rng.choice(
            ((split, close), (split + 5, close + 5), (split - 5, close - 5))
        )
        option = rng.choice(
            (
                (start + 5, close - 5),
                (split - 5, split + 5),
                (close, close + 15),
                (start, start + 10),
                (close - 10, close + 5),
            )
        )
        listed = list(
            zip(names, ((start, split), second, (split, close), fourth, option))
        )
        rng.shuffle(listed)
        slots = dict(listed)
        weights = dict(
            zip(
                names,
                rng.choice(
                    (
                        (6, 6, 4, 4, 10),
                        (8, 4, 7, 3, 12),
                        (2, 6, 2, 5, 14),
                        (9, 3, 5, 5, 7),
                    )
                ),
            )
        )
        mandatory = rng.choice(
            ((), (names[0],), (names[0], names[2]), (names[0], names[1]), (names[4],))
        )
        board = listed[0][1][0] + rng.choice((-5, 0, 0, 0, 5))
        yield f"F{number}", (slots, weights, mandatory, board)


FORUMS = dict(_forums())


def _time(minutes):
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}"


def _agenda(forum):
    slots, _, _, _ = FORUMS[forum]
    first = next(iter(slots))
    return {
        "windows": "; ".join(
            f"{name} {_time(start)}–{_time(end)}"
            for name, (start, end) in slots.items()
        ),
        "first": first,
        "start": _time(slots[first][0]),
    }


def _preferences(forum):
    _, weights, mandatory, _ = FORUMS[forum]
    ranked = sorted(weights, key=weights.get, reverse=True)
    return {
        "weights": ",".join(f"{name}={weights[name]}" for name in ranked),
        "mandatory": ",".join(mandatory) or "none",
    }


def _overlaps(slots, names):
    return [
        (a, b)
        for a, b in combinations(names, 2)
        if max(slots[a][0], slots[b][0]) < min(slots[a][1], slots[b][1])
    ]


def _compatibility(forum, sessions):
    slots = FORUMS[forum][0]
    conflicts = _overlaps(slots, sessions.split(","))
    return {
        "finding": "; ".join(f"{a} overlaps {b}" for a, b in conflicts)
        or "all fit as whole sessions"
    }


def _optimize(forum, weights, mandatory):
    slots = FORUMS[forum][0]
    points = {
        name: int(value)
        for name, value in (item.split("=") for item in weights.split(","))
    }
    required = set() if mandatory == "none" else set(mandatory.split(","))
    conflicts = _overlaps(slots, sorted(required))
    if conflicts:
        return {
            "finding": "No feasible plan: mandatory clash "
            + "; ".join(f"{a}/{b}" for a, b in conflicts)
        }
    best = -1
    ties = []
    for count in range(len(slots) + 1):
        for plan in combinations(slots, count):
            if not required.issubset(plan) or _overlaps(slots, plan):
                continue
            score = sum(points.get(name, 0) for name in plan)
            if score > best:
                best, ties = score, []
            if score == best:
                ties.append(
                    " + ".join(sorted(plan, key=lambda name: slots[name][0])) or "empty"
                )
    return {"finding": f"Best {best} pts: {'; '.join(ties)}"}


def _board(forum, session, printed_start):
    slots, _, _, observed = FORUMS[forum]
    if session != next(iter(slots)):
        return {"finding": f"No board observation for {session}"}
    actual = _time(observed)
    return {
        "finding": f"{session}: program {printed_start}, board {actual}; {'match' if actual == printed_start else 'disagree'}"
    }


def _cases(rng, count):
    for forum in rng.sample(list(FORUMS), count):
        names = list(FORUMS[forum][0])
        yield {
            "forum": forum,
            "sessions": ",".join(rng.sample(names, 2)),
            "required": rng.choice(names),
        }


KEY = Parameter(("forum", "agenda_id"))
AGENDA = Call("agenda", forum="{forum}", save_as="agenda")
PROFILE = Call("profile", forum="{forum}", save_as="pref")

SCHEMA = Schema(
    "seminar_timetable_parallel_session_attendance",
    (
        Tool(
            "agenda",
            ("read_parallel_agenda", "get_session_windows"),
            (
                "List session start and end times in the program.",
                "Read scheduled windows without planning attendance.",
            ),
            (KEY,),
        ),
        Tool(
            "profile",
            ("read_ranked_preferences", "get_attendance_weights"),
            (
                "Read saved weights and mandatory sessions.",
                "Fetch ranked point values and required talks from the preference card.",
            ),
            (KEY,),
        ),
        Tool(
            "fit",
            ("check_whole_session_fit", "list_attendance_clashes"),
            (
                "Check a comma-separated selection for overlaps; touching endpoints fit.",
                "Compare named session windows for whole-session conflicts.",
            ),
            (KEY, Parameter(("sessions", "selection"))),
        ),
        Tool(
            "optimize",
            ("optimize_whole_session_plan", "find_top_attendance_routes"),
            (
                "Maximize summed weights (name=points pairs) with mandatory names or 'none'; report all ties.",
                "Find every best nonoverlapping whole-session plan with given weights and required talks.",
            ),
            (
                KEY,
                Parameter(("weights", "session_scores")),
                Parameter(("mandatory", "required_talks")),
            ),
        ),
        Tool(
            "board",
            ("reconcile_displayed_start", "compare_room_board"),
            (
                "Compare a printed start to an independently logged room board.",
                "Verify the supplied program start against the physical board record.",
            ),
            (
                KEY,
                Parameter(("session", "talk")),
                Parameter(("printed_start", "program_start")),
            ),
        ),
    ),
    (
        Task(
            "agenda_first",
            (
                (
                    User(
                        (
                            "Show me {forum}'s session windows. I haven't picked preferences; don't plan or register anything.",
                            "I'm undecided about {forum}; just look up what runs when, without using my saved preferences.",
                            "Read the program times for {forum} so I can choose what matters. No recommendations or sign-ups yet.",
                        )
                    ),
                    AGENDA,
                    Assistant(("{agenda.windows}. No attendance selection was made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_profile",
            (
                (
                    User(
                        (
                            "Read my saved session weights and must-attends for {forum}, but don't build a plan.",
                            "What ranking did I save for {forum}? Include required sessions.",
                            "For {forum}, give me the preference card as filed: points and mandatory talks, not an optimized route.",
                        )
                    ),
                    PROFILE,
                    Assistant(
                        ("Weights: {pref.weights}. Required: {pref.mandatory}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "will_it_fit",
            (
                (
                    User(
                        (
                            "Can I attend all of {sessions} at {forum}, every minute of both? Just check for clashes.",
                            "For {forum}, see whether my selection {sessions} is compatible without leaving early.",
                            "Check whole-session overlap for {sessions} at {forum}; don't suggest a replacement.",
                        )
                    ),
                    Call("fit", forum="{forum}", sessions="{sessions}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "optimize_saved_card",
            (
                (
                    User(
                        (
                            "Use my saved weights and must-attends at {forum} to find the highest-scoring whole-session plans. Show ties; no registration.",
                            "Plan {forum} from my preference card: every required talk in full, highest total points, and all winners if tied.",
                            "For {forum}, optimize whole-session attendance with the saved points and requirements. Leave sign-ups untouched.",
                        )
                    ),
                    PROFILE,
                    Call(
                        "optimize",
                        forum="{forum}",
                        weights="{pref.weights}",
                        mandatory="{pref.mandatory}",
                    ),
                    Assistant(("{result.finding}. No registration made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "replace_requirements",
            (
                (
                    User(
                        (
                            "Keep my saved point values for {forum}, but make only {required} mandatory for this preview. Show all best whole-session plans.",
                            "Find the best whole-session routes at {forum}, using saved weights but replacing the required list with just {required}.",
                            "What ties for best at {forum} if {required} is the only must-attend? Use my saved scores; don't update the card.",
                        )
                    ),
                    PROFILE,
                    Call(
                        "optimize",
                        forum="{forum}",
                        weights="{pref.weights}",
                        mandatory="{required}",
                    ),
                    Assistant(("{result.finding}. Preference card unchanged.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "board_check",
            (
                (
                    User(
                        (
                            "Verify the first listed talk's start on the {forum} program against the room board; don't correct it.",
                            "For {forum}, does the separate board record agree with the print program's first listing?",
                            "Cross-check the first printed session start for {forum} with the observed board time.",
                        )
                    ),
                    AGENDA,
                    Call(
                        "board",
                        forum="{forum}",
                        session="{agenda.first}",
                        printed_start="{agenda.start}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("agenda", _agenda),
        ("profile", _preferences),
        ("fit", _compatibility),
        ("optimize", _optimize),
        ("board", _board),
    )
}
