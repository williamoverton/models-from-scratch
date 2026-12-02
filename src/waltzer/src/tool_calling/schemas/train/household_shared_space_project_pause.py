"""Pause or resume simulated work around independently observed shared access."""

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


WORK = {
    "quiet": ("sort labels", "fold drop cloths", "measure shelves", "sketch a layout"),
    "disruptive": (
        "move furniture through the room",
        "stage bulky boxes",
        "rearrange the display tables",
        "roll in the storage cart",
    ),
}
# Board state, calendar state, and host check are separate observations.
SCENES = (
    ("disruptive", "running", "active", "in use"),
    ("disruptive", "running", "active", "clear"),
    ("disruptive", "running", "ended", "in use"),
    ("disruptive", "running", "not started", "unchecked"),
    ("quiet", "running", "active", "in use"),
    ("disruptive", "paused", "ended", "clear"),
    ("disruptive", "paused", "active", "in use"),
    ("disruptive", "paused", "ended", "in use"),
    ("disruptive", "paused", "active", "clear"),
    ("quiet", "paused", "ended", "clear"),
    ("quiet", "paused", "ended", "unchecked"),
)


def _projects():
    rng = Random(50137)
    ids, slots, checks = (rng.sample(range(1000, 10000), 3600) for _ in range(3))
    for number, slot, check in zip(ids, slots, checks, strict=True):
        kind, state, calendar, host = rng.choice(SCENES)
        space = rng.choice(
            ("den", "hall", "craft room", "shared study", "playroom", "sitting room")
        )
        work = rng.choice(WORK[kind])
        start = rng.randrange(9, 17)
        end = start + rng.randrange(1, 4)
        hour = {
            "active": rng.randrange(start, end),
            "ended": end + rng.randrange(3),
            "not started": start - rng.randrange(1, 3),
        }[calendar]
        yield (
            f"S{number}",
            (space, work, kind, state, start, end, hour, host, f"A{slot}", f"H{check}"),
        )


PROJECTS = dict(_projects())


def _work(project):
    _, work, kind, state, *_ = PROJECTS[project]
    return {"work": work, "kind": kind, "state": state}


def _calendar_state(start, end, hour):
    if hour < start:
        return "not started"
    return "active" if hour < end else "ended"


def _access(project):
    _, _, _, _, start, end, hour, _, slot, _ = PROJECTS[project]
    return {
        "hours": f"{start}:00–{end}:00",
        "now": f"{hour}:00",
        "state": _calendar_state(start, end, hour),
        "slot": slot,
    }


def _host(project):
    _, _, _, _, _, _, hour, host, _, check = PROJECTS[project]
    return {
        "state": host,
        "at": f"{hour}:00",
        "check": check if host != "unchecked" else None,
    }


def _pause_outcome(row):
    _, _, kind, state, start, end, hour, host, *_ = row
    if kind == "quiet":
        return "quiet"
    if state == "paused":
        return "already_paused"
    if start <= hour < end and host == "in use":
        return "confirmed"
    return "unconfirmed"


def _resume_outcome(row):
    _, _, _, state, _, end, hour, host, *_ = row
    if state == "running":
        return "not_paused"
    return "confirmed" if hour >= end and host == "clear" else "unconfirmed"


def _set_state(project, slot, check, outcome, state):
    row = PROJECTS[project]
    if (slot, check) != row[-2:] or outcome(row) != "confirmed":
        return {"status": "unchanged"}
    return {"status": state}


def _pause(project, slot, check):
    return _set_state(project, slot, check, _pause_outcome, "paused")


def _resume(project, slot, check):
    return _set_state(project, slot, check, _resume_outcome, "resumed")


def _cases(rng, count, *, decide=None, outcome=None):
    pool = [
        project
        for project, row in PROJECTS.items()
        if decide is None or decide(row) == outcome
    ]
    for project in rng.sample(pool, count):
        yield {"project": project, "space": PROJECTS[project][0]}


PROJECT = Parameter(("project", "work_ref"))
SLOT = Parameter(("slot", "access_entry"))
CHECK = Parameter(("check", "host_entry"))
BOARD = Call("work", project="{project}", save_as="board")
ACCESS = Call("access", project="{project}", save_as="access")
HOST = Call("host", project="{project}", save_as="host")
PAUSE = User(
    (
        "For {project}, pause running disruptive work only if the booking and host both show shared access is underway. Leave quiet work alone.",
        "Pause {project} if it's running disruptive work and both the schedule and host confirm shared use right now. Don't pause quiet work.",
        "Can you stop disruptive work on {project} in the {space} during confirmed shared access? Pause only if it's running and the host and schedule agree access has begun and is active.",
    )
)
RESUME = User(
    (
        "Resume paused work on {project} only after the access slot ends and the host confirms the room is clear.",
        "Can you reopen {project} in the {space}? Resume only if the work is paused, the shared booking is over, and the host says the room is clear.",
        "For {project}, restart paused work only when the calendar shows shared access ended and the host check says clear.",
    )
)


def _transition_task(action, outcome):
    request, decide = (
        (PAUSE, _pause_outcome) if action == "pause" else (RESUME, _resume_outcome)
    )
    evidence = (request, BOARD)
    if outcome in ("confirmed", "unconfirmed"):
        evidence += (ACCESS, HOST)
    if outcome == "confirmed":
        trace = (
            *evidence,
            Call(
                action, project="{project}", slot="{access.slot}", check="{host.check}"
            ),
            Assistant(("{project} work is {result.status}.",)),
        )
    else:
        reason = {
            "quiet": "The board lists quiet work: {board.work}. No pause applied.",
            "already_paused": "{project} is already paused. I left it that way.",
            "not_paused": "{project} is running, not paused, so I didn't resume it.",
            "unconfirmed": "The booking is {access.state}; the host check is {host.state}. I left {project} {board.state}.",
        }[outcome]
        trace = (*evidence, Assistant((reason,)))
    return Task(
        f"{action}_{outcome}", (trace,), partial(_cases, decide=decide, outcome=outcome)
    )


SCHEMA = Schema(
    id="household_shared_space_project_pause",
    offer_all_tools=True,
    tools=(
        Tool(
            "work",
            ("read_shared_work_board", "get_work_class"),
            (
                "Read work class and current running or paused status.",
                "Get the work description, disruption class, and state.",
            ),
            (PROJECT,),
        ),
        Tool(
            "access",
            ("read_shared_access_slot", "lookup_room_booking"),
            (
                "Read booked shared hours and current slot state.",
                "Get the shared calendar window, state, and ref.",
            ),
            (PROJECT,),
        ),
        Tool(
            "host",
            ("read_room_host_check", "get_access_observation"),
            (
                "Read independent host occupancy at the current hour.",
                "Get host room observation and evidence ref, if checked.",
            ),
            (PROJECT,),
        ),
        Tool(
            "pause",
            ("pause_disruptive_work", "record_access_hold"),
            (
                "Pause running disruptive work using active booking and host-use refs.",
                "Put disruptive work on hold only with confirmed current shared use.",
            ),
            (PROJECT, SLOT, CHECK),
        ),
        Tool(
            "resume",
            ("resume_paused_work", "release_access_hold"),
            (
                "Resume paused work with an ended booking and host-clear ref.",
                "Lift a pause only once the shared slot ends and the host confirms vacancy.",
            ),
            (PROJECT, SLOT, CHECK),
        ),
    ),
    tasks=(
        *(
            _transition_task("pause", outcome)
            for outcome in ("confirmed", "quiet", "already_paused", "unconfirmed")
        ),
        *(
            _transition_task("resume", outcome)
            for outcome in ("confirmed", "not_paused", "unconfirmed")
        ),
        Task(
            "work_class",
            (
                (
                    User(
                        (
                            "Is the work on {project} classed as quiet or disruptive, and is it running? Don't change it.",
                            "Read me just the work entry for {project} in the {space}.",
                            "What work is listed for {project} and what's its current board status and class?",
                        )
                    ),
                    BOARD,
                    Assistant(
                        (
                            "{board.work}: classed as {board.kind} and currently {board.state}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "booked_hours",
            (
                (
                    User(
                        (
                            "When is the {space} booked for shared access on {project}? No work changes.",
                            "Read the shared booking for {project}, not whether the host found people there.",
                            "What shared hours are on {project}'s calendar and is that booking active now?",
                        )
                    ),
                    ACCESS,
                    Assistant(
                        (
                            "Shared access is booked for {access.hours}. At {access.now}, the slot state is {access.state}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observed_access",
            (
                (
                    User(
                        (
                            "What did the host find in the {space} for {project}? Don't pause or resume work.",
                            "For {project}, read the host's actual occupancy check, not the booking.",
                            "I need the host observation status for {project}; leave the work state alone.",
                        )
                    ),
                    HOST,
                    Assistant(("Host check status at {host.at}: {host.state}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "work": (direct_case, _work),
    "access": (direct_case, _access),
    "host": (direct_case, _host),
    "pause": (direct_case, _pause),
    "resume": (direct_case, _resume),
}
