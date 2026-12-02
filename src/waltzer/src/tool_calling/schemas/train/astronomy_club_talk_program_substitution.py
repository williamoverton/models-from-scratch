"""Fit a substitute talk around protected items in a practice club program."""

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


def _programs():
    rng = Random(32581)
    ids = rng.sample(range(0x100000, 0x1000000), 1200 * 7)
    for i in range(1200):
        event, speaker, agenda, offer, stage, preview, receipt = (
            f"{n:06x}" for n in ids[i * 7 : (i + 1) * 7]
        )
        start = rng.randrange(10, 100, 5)
        prior_end = start + rng.randint(-4, 4)
        intro, reset = rng.randint(1, 5), rng.randint(2, 7)
        length = rng.randint(12, 31)
        finish = max(start, prior_end) + intro + length + reset
        fixed_start = finish + rng.randint(0, 7)
        close = finish + rng.randint(0, 7)
        if i % 3 == 1:
            if rng.choice((True, False)):
                fixed_start = finish - rng.randint(1, 8)
            else:
                close = finish - rng.randint(1, 8)
        stage_close = (
            finish - rng.randint(1, 8)
            if i % 3 == 2
            else fixed_start + rng.randint(0, 4)
        )
        yield (
            event,
            (
                {
                    "ref": agenda,
                    "open": start,
                    "close": close,
                    "prior_fixed_end": prior_end,
                    "fixed": rng.choice(
                        ("club votes", "sky quiz", "observing briefing")
                    ),
                    "fixed_at": fixed_start,
                    "intro": intro,
                    "reset": reset,
                },
                {
                    "ref": offer,
                    "candidate": speaker,
                    "topic": rng.choice(
                        (
                            "Lunar domes",
                            "Binary stars",
                            "Open clusters",
                            "Solar sundials",
                        )
                    ),
                    "talk_min": length,
                },
                {"ref": stage, "open": start - rng.randint(0, 4), "close": stage_close},
                preview,
                receipt,
            ),
        )


PROGRAMS = dict(_programs())


def _agenda(event):
    return PROGRAMS[event][0]


def _candidate(event):
    return PROGRAMS[event][1]


def _stage(event):
    return PROGRAMS[event][2]


def _preview(event, agenda, offer):
    program, candidate, _, preview, _ = PROGRAMS[event]
    if (agenda, offer) != (program["ref"], candidate["ref"]):
        return {"status": "stale inputs"}
    start = max(program["open"], program["prior_fixed_end"])
    end = start + program["intro"] + candidate["talk_min"] + program["reset"]
    limit = min(program["close"], program["fixed_at"])
    return {
        "ref": preview,
        "start": start,
        "end": end,
        "limit": limit,
        "fits": end <= limit,
    }


def _outcome(event):
    plan = _preview(event, _agenda(event)["ref"], _candidate(event)["ref"])
    if not plan["fits"]:
        return "agenda_block"
    desk = _stage(event)
    return (
        "record"
        if desk["open"] <= plan["start"] and plan["end"] <= desk["close"]
        else "stage_block"
    )


def _record(event, preview, stage):
    if (preview, stage) != (PROGRAMS[event][3], _stage(event)["ref"]) or _outcome(
        event
    ) != "record":
        return {"status": "not recorded"}
    return {"status": "draft substitution recorded", "receipt": PROGRAMS[event][4]}


def _cases(rng, count, *, outcome=None):
    pool = [
        event for event in PROGRAMS if outcome is None or _outcome(event) == outcome
    ]
    for event in rng.sample(pool, count):
        yield {"event": event}


EVENT = Parameter(("event", "program_id"))
AGENDA = Call("agenda", event="{event}", save_as="agenda")
CANDIDATE = Call("candidate", event="{event}", save_as="offer")
STAGE = Call("stage", event="{event}", save_as="stage")
PREVIEW = Call(
    "preview",
    event="{event}",
    agenda="{agenda.ref}",
    offer="{offer.ref}",
    save_as="plan",
)
SUBSTITUTE = User(
    (
        "For {event}, record the proposed substitute in the draft only if their talk and transitions fit the agenda and stage hours. Keep fixed items in place.",
        "Can we put the backup talk into draft {event}? Do it only if the whole block clears both program and stage limits without moving fixed items.",
        "Try the filed substitute on {event}. Include intro and reset; record only if the preview fits, fixed slots stay put, and the stage log agrees.",
    )
)


def _conditional(outcome):
    trace = (SUBSTITUTE, AGENDA, CANDIDATE, PREVIEW)
    if outcome == "agenda_block":
        trace += (
            Assistant(
                (
                    "The full block ends at +{plan.end}, past the +{plan.limit} program limit. {agenda.fixed} stays in place; nothing recorded.",
                )
            ),
        )
    else:
        trace += (STAGE,)
        if outcome == "stage_block":
            trace += (
                Assistant(
                    (
                        "The program fits, but the block ends at +{plan.end} and stage access ends at +{stage.close}. Nothing recorded.",
                    )
                ),
            )
        else:
            trace += (
                Call(
                    "record", event="{event}", preview="{plan.ref}", stage="{stage.ref}"
                ),
                Assistant(
                    (
                        "Draft {result.receipt}: {offer.topic}, +{plan.start} to +{plan.end}. {agenda.fixed} stays at +{agenda.fixed_at}.",
                    )
                ),
            )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="astronomy_club_talk_program_substitution",
    offer_all_tools=True,
    tools=(
        Tool(
            "agenda",
            ("read_talk_agenda", "get_program_window"),
            (
                "Read substitution hours, transitions and protected boundaries in event minutes.",
                "Get program timing, prior fixed end and next protected start.",
            ),
            (EVENT,),
        ),
        Tool(
            "candidate",
            ("read_backup_offer", "get_substitute_talk"),
            (
                "Read the filed speaker and talk length.",
                "Get the candidate topic and runtime before transitions.",
            ),
            (EVENT,),
        ),
        Tool(
            "stage",
            ("read_stage_access_log", "get_room_clock"),
            (
                "Read independently logged stage access in event minutes.",
                "Get the stage desk's access limits.",
            ),
            (EVENT,),
        ),
        Tool(
            "preview",
            ("preview_agenda_fit", "model_talk_block"),
            (
                "Preview fit using agenda and offer refs; reserve intro and reset.",
                "Use program and candidate refs to model the full block without edits.",
            ),
            (
                EVENT,
                Parameter(("agenda", "program_ref")),
                Parameter(("offer", "candidate_ref")),
            ),
        ),
        Tool(
            "record",
            ("record_draft_substitution", "save_backup_in_draft"),
            (
                "Record draft substitution using a fitting preview and supporting stage ref.",
                "Apply to the practice program only with preview and stage log refs.",
            ),
            (
                EVENT,
                Parameter(("preview", "fit_ref")),
                Parameter(("stage", "desk_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            _conditional(outcome)
            for outcome in ("record", "agenda_block", "stage_block")
        ),
        Task(
            "protected_time",
            (
                (
                    User(
                        (
                            "On {event}, when does the fixed item after the replacement slot start? No substitute decision yet.",
                            "Which protected item follows the talk slot on {event}, and when does it start?",
                            "Read {event}'s agenda for the fixed item at the far end of the replacement slot.",
                        )
                    ),
                    AGENDA,
                    Assistant(
                        ("{agenda.fixed} is fixed at event minute {agenda.fixed_at}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "runtime_only",
            (
                (
                    User(
                        (
                            "How long is the backup talk for {event}, not counting transitions?",
                            "Read the proposed topic and speaker runtime on {event}, without checking fit.",
                            "What did the backup offer for {event} list as the talk itself?",
                        )
                    ),
                    CANDIDATE,
                    Assistant(
                        ("{offer.topic}: {offer.talk_min} minutes before transitions.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "desk_hours",
            (
                (
                    User(
                        (
                            "What access hours did the stage desk log for {event}? Use that log, not the agenda.",
                            "For {event}, give me stage access in event minutes. Leave the program unchanged.",
                            "Look up the room clock limits reported for {event}, without reserving anything.",
                        )
                    ),
                    STAGE,
                    Assistant(
                        ("The stage desk logged +{stage.open} to +{stage.close}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("agenda", _agenda),
        ("candidate", _candidate),
        ("stage", _stage),
        ("preview", _preview),
        ("record", _record),
    )
}
