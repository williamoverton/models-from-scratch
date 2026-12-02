"""Schedule furniture milestones from supplied waiting times only."""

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


def _projects():
    rng = Random(82931)
    ids, logs, witnesses, cards = (
        rng.sample(range(1000, 10000), 960) for _ in range(4)
    )
    for number, log, observation, card in zip(ids, logs, witnesses, cards, strict=True):
        item = rng.choice(
            ("end table", "dresser", "footstool", "bookcase", "sideboard", "desk")
        )
        finish = rng.randrange(8, 151)
        witness = rng.choice(
            (finish, finish, finish + rng.choice((-3, -1, 1, 2)), None)
        )
        recoat = rng.choice((2, 4, 6, 8, 12))
        use = recoat + rng.choice((12, 24, 36, 48, 72))
        yield (
            f"P{number}",
            (
                item,
                finish,
                witness,
                recoat,
                use,
                f"L{log}",
                f"W{observation}",
                f"C{card}",
            ),
        )


PROJECTS = dict(_projects())
BY_LOG = {row[5]: row for row in PROJECTS.values()}


def _coat_log(project):
    return {"finish_hour": PROJECTS[project][1], "log": PROJECTS[project][5]}


def _witness_log(project):
    _, _, hour, _, _, _, witness, _ = PROJECTS[project]
    return {"finish_hour": hour, "witness": witness if hour is not None else None}


def _windows(project):
    _, _, _, recoat, use, _, _, card = PROJECTS[project]
    return {"recoat": recoat, "use": use, "unit": "hours after finish", "card": card}


def _ready(finish_hour, wait_hours):
    return {"hour": int(finish_hour) + int(wait_hours)}


def _booking(log, witness, card, stage):
    row = BY_LOG.get(log)
    if row is None or (witness, card) != row[6:]:
        return {"status": "unmatched records"}
    _, finish, observed, recoat, use, _, _, _ = row
    if observed != finish or stage not in ("recoat", "use"):
        return {"status": "not booked"}
    return {"status": "booked", "hour": finish + (recoat if stage == "recoat" else use)}


def _outcome(row):
    if row[2] is None:
        return "missing"
    return "confirmed" if row[1] == row[2] else "disputed"


def _cases(rng, count, *, outcome=None):
    pool = [
        key
        for key, row in PROJECTS.items()
        if outcome is None or _outcome(row) == outcome
    ]
    for project in rng.sample(pool, count):
        item, finish, _, recoat, use, *_ = PROJECTS[project]
        stage = rng.choice(("recoat", "use"))
        yield {
            "project": project,
            "item": item,
            "stage": stage,
            "finish": str(finish),
            "wait": str(recoat if stage == "recoat" else use),
        }


PROJECT = Parameter(("project", "job_ref"))
FINISH = Parameter(("finish_hour", "coat_end"))
WAIT = Parameter(("wait_hours", "delay_hours"))
LOG = Parameter(("log", "coat_entry"))
WITNESS = Parameter(("witness", "observer_entry"))
CARD = Parameter(("card", "window_ref"))
STAGE = Parameter(("stage", "milestone"))
COAT = Call("coat_log", project="{project}", save_as="coat")
WITNESSED = Call("witness", project="{project}", save_as="observation")
WINDOW = Call("windows", project="{project}", save_as="window")
REQUEST_BOOK = User(
    (
        "Book the earliest {stage} slot for the {item} ({project}) only if both finish records agree. Use the supplied window.",
        "For {project}, schedule {stage} at the first hour allowed by the window card. Book it only with matching finish reports.",
        "Can you book {stage} for the {item}, ref {project}? Use the card and don't book without two agreeing coat-finish records.",
    )
)


def _book_task(outcome):
    evidence = (REQUEST_BOOK, COAT, WITNESSED)
    if outcome == "confirmed":
        trace = (
            *evidence,
            WINDOW,
            Call(
                "booking",
                log="{coat.log}",
                witness="{observation.witness}",
                card="{window.card}",
                stage="{stage}",
            ),
            Assistant(("Booked {stage} at project hour {result.hour}.",)),
        )
    elif outcome == "missing":
        trace = (
            *evidence,
            Assistant(
                ("The independent finish entry is missing. I didn't book {stage}.",)
            ),
        )
    else:
        trace = (
            *evidence,
            Assistant(
                (
                    "No booking: the coat log says hour {coat.finish_hour}, but the observer logged hour {observation.finish_hour}.",
                )
            ),
        )
    return Task(f"book_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="household_paint_curing_sequence",
    offer_all_tools=True,
    tools=(
        Tool(
            "coat_log",
            ("coat_finish_log", "read_painter_entry"),
            (
                "Read the painter's finish entry.",
                "Get the coat log's finish hour and ref.",
            ),
            (PROJECT,),
        ),
        Tool(
            "witness",
            ("finish_observation", "read_observer_entry"),
            (
                "Read the independent finish observation.",
                "Get the observer's finish hour and ref if filed.",
            ),
            (PROJECT,),
        ),
        Tool(
            "windows",
            ("furniture_wait_card", "read_drying_windows"),
            (
                "Read supplied hours to recoat and use.",
                "Get the project's two waiting windows and card ref.",
            ),
            (PROJECT,),
        ),
        Tool(
            "ready",
            ("compute_ready_hour", "add_wait_window"),
            (
                "Add a supplied wait to the finish hour.",
                "Calculate a milestone hour without booking.",
            ),
            (FINISH, WAIT),
        ),
        Tool(
            "booking",
            ("book_furniture_slot", "schedule_paint_milestone"),
            (
                "Book the earliest milestone using matching finish refs and a window card.",
                "Reserve recoat or use after the supplied wait; requires both agreeing records and card.",
            ),
            (LOG, WITNESS, CARD, STAGE),
        ),
    ),
    tasks=(
        *(_book_task(outcome) for outcome in ("confirmed", "missing", "disputed")),
        Task(
            "supplied_windows",
            (
                (
                    User(
                        (
                            "What's on the waiting card for the {item}, {project}? Just the supplied recoat and use intervals.",
                            "Show me the two drying windows entered for {project}; leave its calendar alone.",
                            "I'm checking {project}'s card. How many hours after the coat ends for another coat and for use?",
                        )
                    ),
                    WINDOW,
                    Assistant(
                        (
                            "The card says {window.recoat} hours for recoat and {window.use} hours for use, both after finish.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "painter_record",
            (
                (
                    User(
                        (
                            "What finish hour did the painter log for {project}? I don't want the witness entry.",
                            "Pull just the coat log for the {item} ({project}); no booking.",
                            "Which hour did the painter mark the coat done on {project}, and what's the entry reference?",
                        )
                    ),
                    COAT,
                    Assistant(
                        (
                            "The painter recorded finish at hour {coat.finish_hour} in {coat.log}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "calculate_only",
            (
                (
                    User(
                        (
                            "The {item} finished at project hour {finish}; the supplied wait for {stage} is {wait} hours. Calculate, don't book.",
                            "For {stage}, what's {wait} hours after finish hour {finish} on our project clock? No calendar change.",
                            "Use my numbers for {stage}: coat end {finish}, wait {wait} hours. What hour does that give?",
                        )
                    ),
                    Call("ready", finish_hour="{finish}", wait_hours="{wait}"),
                    Assistant(
                        (
                            "The calculated {stage} hour is {result.hour}. Nothing was booked.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "coat_log": (direct_case, _coat_log),
    "witness": (direct_case, _witness_log),
    "windows": (direct_case, _windows),
    "ready": (direct_case, _ready),
    "booking": (direct_case, _booking),
}
