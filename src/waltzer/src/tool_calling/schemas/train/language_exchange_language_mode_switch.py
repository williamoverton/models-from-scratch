"""Calculate read-only language-switch timing from start and pause records."""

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


def _catalog():
    rng = Random(261503)
    sessions, clocks = {}, {}
    keys = rng.sample(range(1000, 9999), 1200)
    for number, record in zip(keys[::2], keys[1::2], strict=True):
        start = rng.choice((0, 2, 3, 4, 5, 7))
        cue = rng.choice((8, 10, 12, 15))
        pauses = tuple(
            sorted(
                (left, left + rng.randint(1, 6))
                for left in rng.sample(range(start + 1, start + 17), rng.randrange(4))
            )
        )
        logged = pauses[1:] if pauses and rng.random() < 0.30 else pauses
        minute = start + rng.randint(6, 21)
        # The independent stopwatch accumulates actual conversation ticks, not logged intervals.
        watched = sum(
            not any(left <= tick < right for left, right in pauses)
            for tick in range(start, minute)
        )
        clock = f"T{record}"
        sessions[f"S{number}"] = (clock, cue, minute, watched)
        clocks[clock] = (start, logged)
    return sessions, clocks


SESSIONS, CLOCKS = _catalog()


def _profile(session):
    clock, cue, _, _ = SESSIONS[session]
    return {"clock": clock, "switch_after": cue}


def _timing(clock, minute):
    minute = int(minute)
    start, pauses = CLOCKS[clock]
    if minute < start:
        return {"start": start, "wall": 0, "active": 0, "started": False}
    # Clip to the observation window and count overlapping pause intervals only once.
    paused = 0
    end = start
    for left, right in pauses:
        left = max(left, end)
        right = min(right, minute)
        if left < right:
            paused += right - left
            end = right
    wall = minute - start
    return {"start": start, "wall": wall, "active": wall - paused, "started": True}


def _pauses(clock):
    _, pauses = CLOCKS[clock]
    return {
        "intervals": ", ".join(f"{left}–{right}" for left, right in pauses) or "none"
    }


def _rule(session):
    return {"active_minutes": SESSIONS[session][1], "pauses_count": False}


def _watch(session):
    _, _, minute, watched = SESSIONS[session]
    return {"minute": minute, "active": watched}


def _cases(rng, count, *, stage=None, agrees=None):
    pool = []
    for session, (clock, cue, check, watched) in SESSIONS.items():
        start, _ = CLOCKS[clock]
        if (
            agrees is not None
            and (_timing(clock, check)["active"] == watched) != agrees
        ):
            continue
        minutes = []
        for minute in range(start + 27):
            active = _timing(clock, minute)["active"]
            outcome = (
                "not_started"
                if minute < start
                else "under"
                if active < cue
                else "boundary"
                if active == cue
                else "past"
            )
            if (
                stage is None
                or stage == outcome
                or (stage == "started" and outcome != "not_started")
            ):
                minutes.append(minute)
        if minutes:
            pool.append((session, clock, minutes))
    for _ in range(count):
        session, clock, minutes = rng.choice(pool)
        yield {"session": session, "clock": clock, "minute": str(rng.choice(minutes))}


SESSION = Parameter(("session", "exchange_session"))
CLOCK = Parameter(("clock", "timing_record"))
PROFILE = Call("profile", session="{session}", save_as="setup")
TIMING = Call("timing", clock="{setup.clock}", minute="{minute}")
CUE = User(
    (
        "At minute {minute} from scheduled start in {session}, how much conversation time has accrued and is the language switch due? Don't send a cue.",
        "For {session} at schedule minute {minute}, check the switch threshold using actual start and excluding pauses. Read only.",
        "Has {session} hit its language-switch threshold by minute {minute} on the schedule clock? Base it on talking time, not wall time. No edits or cue.",
    )
)
VERIFY = User(
    (
        "Compare the independent stopwatch for {session} with active time from the log at the same checkpoint. Don't edit either.",
        "Does the saved stopwatch reading in {session} agree with the timing log at its recorded minute? Just report.",
        "For {session}, cross-check the stopwatch against the start and pause record at the saved observation. No changes.",
    )
)

SCHEMA = Schema(
    id="language_exchange_language_mode_switch",
    tools=(
        Tool(
            "profile",
            ("switch_timing_profile", "read_session_clock_link"),
            (
                "Read the session's timing record key and active switch threshold.",
                "Find the start/pause record reference and cue setting.",
            ),
            (SESSION,),
        ),
        Tool(
            "timing",
            ("calculate_conversation_minutes", "elapsed_time_at_minute"),
            (
                "Calculate wall and active minutes from actual start at a schedule minute.",
                "Use the record's start and pauses to get elapsed times at a checkpoint.",
            ),
            (CLOCK, Parameter(("minute", "schedule_minute"))),
        ),
        Tool(
            "pauses",
            ("read_pause_log", "recorded_breaks"),
            (
                "List recorded pauses as schedule-minute intervals.",
                "Read the pauses without interpreting switch timing.",
            ),
            (CLOCK,),
        ),
        Tool(
            "rule",
            ("language_switch_rule", "read_active_cue_threshold"),
            (
                "Read the configured switch criterion only.",
                "Get the active-minute target and whether pauses count.",
            ),
            (SESSION,),
        ),
        Tool(
            "watch",
            ("stopwatch_observation", "read_facilitator_stopwatch"),
            (
                "Read independent stopwatch minutes and its checkpoint.",
                "Fetch saved conversation ticks and the observation's schedule minute.",
            ),
            (SESSION,),
        ),
    ),
    tasks=(
        *(
            Task(
                stage,
                ((CUE, PROFILE, TIMING, Assistant((reply,))),),
                partial(_cases, stage=stage),
            )
            for stage, reply in (
                (
                    "not_started",
                    "Conversation hasn't started at that checkpoint; the recorded start is minute {result.start}. Active time is zero and no switch is due.",
                ),
                (
                    "under",
                    "{result.active} active minutes ({result.wall} wall minutes since actual start). That's below {setup.switch_after}, so the switch isn't due.",
                ),
                (
                    "boundary",
                    "Exactly {result.active} active minutes ({result.wall} wall minutes since actual start): equality meets the {setup.switch_after}-minute threshold. No cue sent.",
                ),
                (
                    "past",
                    "{result.active} active minutes ({result.wall} wall minutes since actual start): the {setup.switch_after}-minute switch threshold has passed. No cue sent.",
                ),
            )
        ),
        Task(
            "wall_only",
            (
                (
                    User(
                        (
                            "At schedule minute {minute} in {session}, how many wall minutes have elapsed since actual start? Count breaks; no cue check.",
                            "Give me elapsed wall time from actual start to minute {minute} of {session}, including pauses.",
                            "I need the unadjusted time since people began {session} as of schedule minute {minute}, not speaking time.",
                        )
                    ),
                    PROFILE,
                    TIMING,
                    Assistant(
                        (
                            "{result.wall} wall minutes have elapsed since actual start at minute {result.start}, including pauses.",
                        )
                    ),
                ),
            ),
            partial(_cases, stage="started"),
        ),
        Task(
            "pause_log",
            (
                (
                    User(
                        (
                            "Read the recorded break intervals from {clock}. Don't edit or infer when to switch.",
                            "When were the pauses logged in {clock}? Raw intervals only.",
                            "List the pause windows from timing record {clock} without making a cue decision.",
                        )
                    ),
                    Call("pauses", clock="{clock}"),
                    Assistant(
                        (
                            "Recorded pause intervals in schedule minutes: {result.intervals}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_only",
            (
                (
                    User(
                        (
                            "What is the saved language-switch rule in {session}? I haven't picked a checkpoint, so don't decide whether it's due.",
                            "For {session}, tell me only the configured active-time cue rule; don't issue a cue.",
                            "Is the switch in {session} based on active minutes, and what is its threshold? No timer reading needed.",
                        )
                    ),
                    Call("rule", session="{session}"),
                    Assistant(
                        (
                            "The rule is to switch at {result.active_minutes} active minutes; pauses do not count. No due-time assessment was made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"watch_{agrees}",
                (
                    (
                        VERIFY,
                        Call("watch", session="{session}", save_as="observed"),
                        PROFILE,
                        Call(
                            "timing", clock="{setup.clock}", minute="{observed.minute}"
                        ),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, agrees=agrees),
            )
            for agrees, reply in (
                (
                    True,
                    "At schedule minute {observed.minute}, both sources give {result.active} active minutes.",
                ),
                (
                    False,
                    "At minute {observed.minute}, the stopwatch shows {observed.active} active minutes and the log gives {result.active}. They disagree; neither was changed.",
                ),
            )
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "profile": (direct_case, _profile),
    "timing": (direct_case, _timing),
    "pauses": (direct_case, _pauses),
    "rule": (direct_case, _rule),
    "watch": (direct_case, _watch),
}
