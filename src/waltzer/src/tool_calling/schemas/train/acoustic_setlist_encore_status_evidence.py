"""Distinguish written encore placement from scoped eyewitness reports."""

import random
from functools import partial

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

_TITLES = (
    "Low Lantern",
    "Flat Water",
    "Paper Moon",
    "Old Jetty",
    "Milk Glass",
    "North Road",
)
_ROOMS = ("Cedar Room", "Quay Loft", "Birch Hall", "The Fold")
_SESSIONS = ("matinee", "evening", "late show")
_PLAY = ("encore", "main set", "not played")


def _records():
    rng = random.Random(81860)
    refs = iter(rng.sample(range(10000, 99000), 4800))
    for index in range(1200):
        sheet, cue, event, other = (f"{prefix}{next(refs)}" for prefix in "SCEE")
        title, room = rng.choice(_TITLES), rng.choice(_ROOMS)
        session, other_session = rng.sample(_SESSIONS, 2)
        position = rng.choice(("main set", "encore"))
        crew = rng.choice(_PLAY)
        branch = index % 4
        if branch == 0:
            crew = "encore"
        if branch == 1:
            crew = rng.choice(_PLAY[1:])
        audience = (
            rng.choice([state for state in _PLAY if state != crew])
            if branch == 2
            else crew
        )
        yield {
            "sheet": sheet,
            "cue": cue,
            "event": event,
            "other": other,
            "title": title,
            "room": room,
            "session": session,
            "other_session": other_session,
            "position": position,
            "crew": crew,
            "audience": audience,
            "audience_event": other if branch == 3 else event,
        }


_SHEETS = {row["sheet"]: row for row in _records()}
_CUES = {row["cue"]: row for row in _SHEETS.values()}
_EVENTS = {
    row[key]: (row["room"], row[session])
    for row in _SHEETS.values()
    for key, session in (("event", "session"), ("other", "other_session"))
}


def _sheet(sheet):
    row = _SHEETS[sheet]
    return {key: row[key] for key in ("event", "cue", "title", "position")}


def _crew(cue):
    row = _CUES[cue]
    return {"event": row["event"], "heard": row["crew"]}


def _audience(cue):
    row = _CUES[cue]
    return {"event": row["audience_event"], "heard": row["audience"]}


def _scope(event):
    room, session = _EVENTS[event]
    return {"room": room, "session": session}


def _bill(sheet):
    row = _SHEETS[sheet]
    return {
        "first": f"{row['session']} ({row['event']})",
        "second": f"{row['other_session']} ({row['other']})",
    }


def _verdict(row):
    if row["audience_event"] != row["event"]:
        return "scope"
    if row["crew"] != row["audience"]:
        return "conflict"
    return "encore" if row["crew"] == "encore" else "not_encore"


def _cases(rng, count, *, verdict=None):
    return rng.sample(
        [
            row
            for row in _SHEETS.values()
            if verdict is None or _verdict(row) == verdict
        ],
        count,
    )


SHEET = Parameter(("sheet", "set_list"))
CUE = Parameter(("cue", "song_cue"))
EVENT = Parameter(("event", "show_id"))
WRITTEN = Call("sheet", sheet="{sheet}", save_as="written")
REVIEW = User(
    (
        "For sheet {sheet}, was the listed song actually played as an encore? Check both witness logs for that show.",
        "Can I describe the song on {sheet} as a performed encore? Compare the crew and audience accounts for its event.",
        "Check actual encore status for {sheet}. Use the crew and audience records, not just the written slot.",
    )
)
_SUMMARIES = {
    "encore": "Both witnesses for {written.event} heard {written.title} in the encore.",
    "not_encore": "Both witnesses for {written.event} report '{stage.heard}', not an encore.",
    "conflict": "The accounts for {written.event} disagree: crew says '{stage.heard}', audience says '{listener.heard}'. Encore status is unverified.",
    "scope": "The audience account is for {listener.event}, not {written.event}. The crew report is not independently corroborated for this show.",
}


def _review(verdict):
    return Task(
        verdict,
        (
            (
                REVIEW,
                WRITTEN,
                Call("crew", cue="{written.cue}", save_as="stage"),
                Call("audience", cue="{written.cue}", save_as="listener"),
                Assistant(
                    ("Written slot: {written.position}. " + _SUMMARIES[verdict],)
                ),
            ),
        ),
        partial(_cases, verdict=verdict),
    )


SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "crew": (direct_case, _crew),
    "audience": (direct_case, _audience),
    "scope": (direct_case, _scope),
    "bill": (direct_case, _bill),
}
SCHEMA = Schema(
    id="acoustic_setlist_encore_status_evidence",
    tools=(
        Tool(
            "sheet",
            ("read_set_sheet", "written_slot"),
            ("Read planned song placement.", "Look up a written set entry."),
            (SHEET,),
        ),
        Tool(
            "crew",
            ("crew_log", "stage_observation"),
            ("Read the stage crew's play report.", "Look up what the crew heard."),
            (CUE,),
        ),
        Tool(
            "audience",
            ("audience_log", "listener_observation"),
            ("Read the independent audience report.", "Look up what a listener heard."),
            (CUE,),
        ),
        Tool(
            "scope",
            ("show_details", "event_scope"),
            (
                "Get room and session for one event.",
                "Identify the event's room and showing.",
            ),
            (EVENT,),
        ),
        Tool(
            "bill",
            ("bill_sessions", "related_shows"),
            (
                "List show choices on a sheet's bill.",
                "Find event IDs for this bill's sessions.",
            ),
            (SHEET,),
        ),
    ),
    tasks=(
        *(_review(verdict) for verdict in _SUMMARIES),
        Task(
            "planned_slot",
            (
                (
                    User(
                        (
                            "What section is {sheet} written in? Ignore what happened live.",
                            "Read the planned slot for {sheet}, not the performance log.",
                            "On paper, where does the song on {sheet} sit?",
                        )
                    ),
                    WRITTEN,
                    Assistant(("{written.title} is listed under {written.position}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "crew_only",
            (
                (
                    User(
                        (
                            "What did the stage crew hear at cue {cue}?",
                            "Get the crew's play report for {cue}; don't try to verify it yet.",
                            "Read just the stage log for cue {cue}.",
                        )
                    ),
                    Call("crew", cue="{cue}"),
                    Assistant(("Crew report for {result.event}: {result.heard}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "listener_only",
            (
                (
                    User(
                        (
                            "Read the audience account for cue {cue}.",
                            "What did the listener record for {cue}?",
                            "Just the audience-side play observation for {cue}, please.",
                        )
                    ),
                    Call("audience", cue="{cue}"),
                    Assistant(("Audience report for {result.event}: {result.heard}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "event_scope",
            (
                (
                    User(
                        (
                            "Which room and session are event {event}?",
                            "Identify the venue room and showing for {event}.",
                            "Where on the bill was event {event}? I need its room and session.",
                        )
                    ),
                    Call("scope", event="{event}"),
                    Assistant(("{event} is the {result.session} in {result.room}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "missing_show",
            (
                (
                    User(
                        (
                            "I want to confirm the encore from the bill with {sheet}, but don't know which showing. List the choices before assuming one.",
                            "Which events can I choose from on the bill for {sheet}? Don't verify the encore until I pick.",
                            "Before checking a played encore, help me disambiguate the show on {sheet}'s bill.",
                        )
                    ),
                    Call("bill", sheet="{sheet}"),
                    Assistant(
                        (
                            "{sheet} is for the {result.first}; the other showing is the {result.second}. Which did you mean? For the other showing, I’ll need its exact sheet.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
