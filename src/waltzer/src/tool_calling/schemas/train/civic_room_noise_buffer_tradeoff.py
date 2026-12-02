"""Rank fictional noise buffers only among rooms meeting the stated hard constraints."""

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


ROOMS = ("Oak", "Ash")


def _files():
    """Assign capacity, access, audit, and sound records to opaque brief refs."""
    rng = Random(87043)
    for number in rng.sample(range(1000, 10000), 800):
        limits = {room: rng.randrange(18, 61) for room in ROOMS}
        register = {
            room: rng.choice(("step-free", "step-free", "step-free", "stepped"))
            for room in ROOMS
        }
        audit = {
            room: rng.choice((mark, mark, mark, "unknown", "stepped", "step-free"))
            for room, mark in register.items()
        }
        scores = dict(zip(ROOMS, rng.sample(range(1, 10), 2), strict=True))
        for record, prefix in (
            (limits, "L"),
            (register, "R"),
            (audit, "A"),
            (scores, "S"),
        ):
            record["ref"] = f"{prefix}{rng.randrange(100, 1000)}"
        yield f"N{number}", (limits, register, audit, scores)


FILES = dict(_files())
BRIEFS = tuple(FILES)


def _limits(brief):
    """Read signed capacity limits for the two candidates."""
    return FILES[brief][0]


def _register(brief):
    """Read the planned access register."""
    return FILES[brief][1]


def _audit(brief):
    """Read independent access observations, including unobserved rooms."""
    return FILES[brief][2]


def _scores(brief):
    """Read buffer scores; higher means better sound separation."""
    return FILES[brief][3]


def _rank(brief, people):
    """Filter by capacity and corroborated step-free access before scoring."""
    limits, register, audit, scores = FILES[brief]
    feasible = [
        room
        for room in ROOMS
        if 0 < people <= limits[room] and register[room] == audit[room] == "step-free"
    ]
    return tuple(sorted(feasible, key=scores.__getitem__, reverse=True))


def _draft(brief, room, people, limit, register, audit, score):
    """Simulate a draft nomination only for the top eligible room with valid refs."""
    if (limit, register, audit, score) != tuple(
        record["ref"] for record in FILES[brief]
    ):
        return {"status": "not drafted"}
    if _rank(brief, int(people))[:1] != (room,):
        return {"status": "not drafted"}
    return {"status": "drafted", "room": room}


def _cases(rng, count, *, rank=None, missing=False):
    """Draw room files and vary group size independently of file identifiers."""
    n = 0
    while n < count:
        brief = rng.choice(BRIEFS)
        people = rng.randrange(14, 70)
        if rank is None or _rank(brief, people) == rank:
            yield {"brief": brief, "people": "unknown" if missing else people}
            n += 1


BRIEF = Parameter(("brief", "plan_ref"))
LIMITS = Call("limits", brief="{brief}", save_as="limits")
REGISTER = Call("register", brief="{brief}", save_as="register")
AUDIT = Call("audit", brief="{brief}", save_as="audit")
SCORES = Call("scores", brief="{brief}", save_as="scores")
NOMINATE = User(
    (
        "Brief {brief}, confirmed count: {people}. Rank rooms by noise buffer only after checking signed capacity and confirming step-free access in both access records. Draft the top pick if eligible.",
        "Make a practice nomination on {brief}. Head count: {people}. Only rank rooms that fit and show step-free access in the register and the independent audit; best noise buffer wins.",
        "For {brief}, count {people}. Can you rank the qualifying rooms and draft the quietest pick? First require signed capacity and step-free marks from both the register and audit. No draft without a count.",
    )
)


def _nomination(rank):
    """Render the feasible ranking without offering disqualified rooms as fallbacks."""
    trace = (NOMINATE, LIMITS, REGISTER, AUDIT)
    if rank:
        display = " > ".join(f"{room} ({{scores.{room}}})" for room in rank)
        trace += (
            SCORES,
            Call(
                "draft",
                brief="{brief}",
                room=rank[0],
                people="{people}",
                limit="{limits.ref}",
                register="{register.ref}",
                audit="{audit.ref}",
                score="{scores.ref}",
            ),
            Assistant(
                (
                    f"Eligible by buffer: {display}. {{result.room}} was {{result.status}}.",
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    "No eligible room for {people}. Oak: limit {limits.Oak}, register {register.Oak}, audit {audit.Oak}. "
                    "Ash: limit {limits.Ash}, register {register.Ash}, audit {audit.Ash}. No ranking or draft.",
                )
            ),
        )
    return Task(
        f"nominate_{'_'.join(rank).lower() or 'none'}",
        (trace,),
        partial(_cases, rank=rank),
    )


SCHEMA = Schema(
    id="civic_room_noise_buffer_tradeoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "limits",
            ("read_signed_room_limits", "get_occupancy_caps"),
            ("Read signed room limits.", "Get signed capacity and sheet ref."),
            (BRIEF,),
        ),
        Tool(
            "register",
            ("read_access_register", "get_planned_access"),
            (
                "Read registered step-free access.",
                "Get access marks from the register.",
            ),
            (BRIEF,),
        ),
        Tool(
            "audit",
            ("read_access_audit", "get_independent_access_marks"),
            (
                "Read independent access observations.",
                "Get the access audit, not the register.",
            ),
            (BRIEF,),
        ),
        Tool(
            "scores",
            ("read_noise_buffers", "get_sound_separation_scores"),
            (
                "Read noise buffer scores; higher is better.",
                "Get sound separation ratings, best at the high end.",
            ),
            (BRIEF,),
        ),
        Tool(
            "draft",
            ("draft_room_nomination", "record_practice_pick"),
            (
                "Draft the top eligible room with count and all four source refs.",
                "Record the best eligible room using count, limit, register, audit and score refs.",
            ),
            (
                BRIEF,
                Parameter(("room", "candidate")),
                Parameter(("people", "head_count")),
                Parameter(("limit", "capacity_ref")),
                Parameter(("register", "access_ref")),
                Parameter(("audit", "observation_ref")),
                Parameter(("score", "buffer_ref")),
            ),
        ),
    ),
    tasks=(
        *(_nomination(rank) for rank in ((), ("Oak",), ("Ash",), ROOMS, ROOMS[::-1])),
        Task(
            "missing_count",
            (
                (
                    NOMINATE,
                    LIMITS,
                    Assistant(
                        (
                            "Signed limits: Oak {limits.Oak}, Ash {limits.Ash}. I need a confirmed count before ranking or drafting.",
                        )
                    ),
                ),
            ),
            partial(_cases, missing=True),
        ),
        Task(
            "limits_only",
            (
                (
                    User(
                        (
                            "What room capacities were signed off for {brief}?",
                            "Read the occupancy limits on {brief}; I don't need the noise scores.",
                            "Can you give me Oak and Ash's official head-count limits from {brief}?",
                        )
                    ),
                    LIMITS,
                    Assistant(
                        ("Signed {limits.ref}: Oak {limits.Oak}; Ash {limits.Ash}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "register_only",
            (
                (
                    User(
                        (
                            "What access was listed in the register on {brief}?",
                            "Pull only the planned access marks for {brief}, not the site audit.",
                            "Give me the recorded step-free entries from {brief}'s register, without recommending a room.",
                        )
                    ),
                    REGISTER,
                    Assistant(
                        (
                            "Register {register.ref}: Oak {register.Oak}; Ash {register.Ash}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_only",
            (
                (
                    User(
                        (
                            "On {brief}, what did the independent audit observe for access?",
                            "Read the step-free check from {brief}'s audit, not the plan.",
                            "Which access marks did the auditor record on {brief}? No shortlist yet.",
                        )
                    ),
                    AUDIT,
                    Assistant(
                        ("Audit {audit.ref}: Oak {audit.Oak}; Ash {audit.Ash}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "scores_only",
            (
                (
                    User(
                        (
                            "Can you quote the raw buffer scores on {brief}? I'm not picking a room yet.",
                            "What are the measured sound separation ratings for {brief}, before any filtering?",
                            "For {brief}, give me both noise buffer scores only, not a room recommendation.",
                        )
                    ),
                    SCORES,
                    Assistant(
                        (
                            "Raw ratings: Oak {scores.Oak}, Ash {scores.Ash}; higher means better separation.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "limits": (direct_case, _limits),
    "register": (direct_case, _register),
    "audit": (direct_case, _audit),
    "scores": (direct_case, _scores),
    "draft": (direct_case, _draft),
}
