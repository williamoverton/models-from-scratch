"""Find complete topic sets with distinct facilitators and distinct meeting slots."""

from itertools import combinations, product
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


def _pack(entries):
    return (
        ",".join(
            f"{topic}{''.join(sorted(slots))}"
            for topic, slots in sorted(entries.items())
            if slots
        )
        or "-"
    )


def _unpack(row):
    return {entry[0]: entry[1:] for entry in row.split(",") if entry != "-"}


def _series():
    rng = Random(27019)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    refs = rng.sample(range(1000, 9999), 600)
    records = {}
    for serial in refs:
        topics = sorted(rng.sample(letters, 4))
        a, b = rng.sample(topics, 2)
        size = rng.choice((2, 3))
        required = rng.choice((a, a + b, "-"))
        times = {topic: set(rng.sample("1234", rng.randint(1, 4))) for topic in topics}
        people = [
            {
                topic: set(slot for slot in "1234" if rng.random() < 0.42)
                for topic in topics
            }
            for _ in range(3)
        ]
        mode = rng.choice(
            ("random", "random", "random", "slot", "facilitator", "tied", "unique")
        )
        if mode in ("slot", "facilitator"):
            required = a + b
            slot, other = rng.sample("1234", 2)
            times[a], times[b] = {slot}, {slot if mode == "slot" else other}
            first, second = rng.sample(range(3), 2)
            for row in people:
                row[a], row[b] = set(), set()
            people[first][a] = times[a].copy()
            people[second if mode == "slot" else first][b] = times[b].copy()
        elif mode in ("tied", "unique"):
            # Only the designated options can pair with the required topic.
            size, required = 2, a
            slot, other = rng.sample("1234", 2)
            times = {topic: {slot if topic == a else other} for topic in topics}
            first, second = rng.sample(range(3), 2)
            optional = {b}
            if mode == "tied":
                optional.add(
                    rng.choice([topic for topic in topics if topic not in (a, b)])
                )
            for row in people:
                for topic in topics:
                    row[topic].difference_update(times[topic])
            people[first][a].add(slot)
            for topic in optional:
                people[second][topic].add(other)
        records[f"R{serial}"] = (
            f"{size}/{required}",
            _pack(times),
            ";".join(map(_pack, people)),
        )
    return records


SERIES = _series()


def _cases(rng, count):
    for ref in rng.sample(list(SERIES), count):
        yield {"ref": ref}


def _brief(ref):
    return {
        "goal": SERIES[ref][0],
        "key": "size/required topics (- = none); distinct staff and slots",
    }


def _topic_windows(ref):
    return {"windows": SERIES[ref][1]}


def _staff_windows(ref):
    return {
        "staff": SERIES[ref][2],
        "key": "one row per facilitator, topic followed by slot digits",
    }


def _matrix(ref):
    return {
        "windows": SERIES[ref][1],
        "staff": SERIES[ref][2],
        "key": "topic then slot digits; semicolons split facilitators",
    }


def _coverage(goal, windows, staff):
    size, required = goal.split("/")
    topics = _unpack(windows)
    people = [_unpack(row) for row in staff.split(";")]
    choices = {
        topic: [
            (index, slot)
            for index, person in enumerate(people)
            for slot in slots
            if slot in person.get(topic, "")
        ]
        for topic, slots in topics.items()
    }
    eligible = []
    for selected in combinations(sorted(topics), int(size)):
        if required != "-" and not set(required).issubset(selected):
            continue
        if any(
            len(set(indices)) == len(set(slots)) == len(selected)
            for indices, slots in (
                zip(*assignment)
                for assignment in product(*(choices[t] for t in selected))
            )
        ):
            eligible.append("".join(selected))
    if not eligible:
        detail = (
            "Each required topic works alone, but no full set works."
            if required != "-" and all(choices.get(t) for t in required)
            else "No set meets the brief and both availability lists."
        )
    elif len(eligible) == 1:
        detail = f"Only {eligible[0]} works."
    else:
        detail = f"These sets tie: {', '.join(eligible)}."
    return {"finding": detail}


REF = Parameter(("ref", "series_code"))
TOOLS = (
    Tool(
        "brief",
        ("read_series_brief", "coverage_requirements"),
        ("Read size and required topics.", "Get the series coverage brief."),
        (REF,),
    ),
    Tool(
        "topics",
        ("topic_windows", "read_topic_slots"),
        ("Read topic availability by slot.", "Get slots in which each topic can run."),
        (REF,),
    ),
    Tool(
        "staff",
        ("facilitator_windows", "qualified_staff_slots"),
        (
            "Read each facilitator's usable slots by qualified topic.",
            "Get facilitator and topic pair availability.",
        ),
        (REF,),
    ),
    Tool(
        "matrix",
        ("coverage_availability", "read_both_window_lists"),
        (
            "Return both availability lists.",
            "Load topic and facilitator matrices together.",
        ),
        (REF,),
    ),
    Tool(
        "coverage",
        ("enumerate_coverage_sets", "find_series_topic_sets"),
        (
            "From size/required, topic slots and staff rows, enumerate sets with distinct staff and slots.",
            "Find all sets meeting the brief given both availability lists; no reservations.",
        ),
        (
            Parameter(("goal", "size_and_required")),
            Parameter(("windows", "topic_slots")),
            Parameter(("staff", "facilitator_rows")),
        ),
    ),
)


def _read_task(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


SCHEMA = Schema(
    "reading_room_program_series_coverage_matrix",
    TOOLS,
    (
        Task(
            "find_sets",
            (
                (
                    User(
                        (
                            "Which topic sets could cover {ref}? Follow its brief and use distinct slots and facilitators; don't book anything.",
                            "For {ref}, give all sets that fit the posted requirements and both availability lists, no hold needed.",
                            "Can {ref} meet its topic coverage brief without reusing a slot or facilitator? List any equally valid sets.",
                        )
                    ),
                    Call("brief", ref="{ref}", save_as="brief"),
                    Call("matrix", ref="{ref}", save_as="matrix"),
                    Call(
                        "coverage",
                        goal="{brief.goal}",
                        windows="{matrix.windows}",
                        staff="{matrix.staff}",
                    ),
                    Assistant(("{result.finding} No slots reserved.",)),
                ),
            ),
            _cases,
        ),
        _read_task(
            "topics",
            (
                "Show topic slots for {ref}, without staff availability.",
                "When can each topic in {ref} run? Leave staffing out.",
                "I just need the topic-side availability for {ref}.",
            ),
            "Topic followed by slot numbers: {result.windows}.",
        ),
        _read_task(
            "staff",
            (
                "Which topics can each facilitator cover in which slots for {ref}?",
                "Read only the qualified staff's slot list for {ref}.",
                "Give me the facilitator side of the availability for {ref}.",
            ),
            "Facilitator rows (topic followed by slot numbers): {result.staff}.",
        ),
        _read_task(
            "matrix",
            (
                "Show both availability lists for {ref}; I'll work out the sets myself.",
                "Give the topic windows and facilitator windows together for {ref}.",
                "Pull both sides of the coverage matrix for {ref}, without selecting topics.",
            ),
            "Topic windows: {result.windows}. Facilitator rows: {result.staff}.",
        ),
        _read_task(
            "brief",
            (
                "We haven't decided whether to hold anything for {ref}. What's the posted coverage brief?",
                "Before I choose topics for {ref}, check the required size and must-have topics.",
                "I might ask for a booking later. For now, what does the brief for {ref} require?",
            ),
            "Brief (size/required topics, - means none): {result.goal}. Nothing reserved.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "brief": (direct_case, _brief),
    "topics": (direct_case, _topic_windows),
    "staff": (direct_case, _staff_windows),
    "matrix": (direct_case, _matrix),
    "coverage": (direct_case, _coverage),
}
