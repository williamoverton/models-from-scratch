"""Distinguish an observed radio rundown rejoin from the planned continuation."""

from functools import cache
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


_ITEMS = (
    "station-id",
    "news-bed",
    "harbor-intro",
    "weather",
    "piano-link",
    "community-diary",
    "arts-read",
)
_OUTCOMES = (
    "next",
    "resume",
    "other_session",
    "no_cursor",
    "wrong_offset",
    "wrong_item",
    "next_midway",
)
_SESSIONS = tuple(
    f"{desk}{number}"
    for desk in ("east", "west", "studio", "relay")
    for number in range(1, 25)
)


@cache
def _catalog():
    rng = Random(372027)
    events, cursors, windows = {}, {}, {}
    cohorts = {kind: [] for kind in _OUTCOMES}
    event_keys = iter(rng.sample(range(10000, 99999), 280 * len(cohorts)))
    cursor_keys = iter(rng.sample(range(10000, 99999), 280 * len(cohorts)))
    offsets = rng.sample(range(1000, 32800), 280)
    horizons = iter(rng.sample(range(15000, 95000), 280 * len(cohorts)))
    for offset in offsets:
        session, unrelated = rng.sample(_SESSIONS, 2)
        item, following, other = rng.sample(_ITEMS, 3)
        for kind in _OUTCOMES:
            event, mark = f"L{next(event_keys)}", f"M{next(cursor_keys)}"
            window_ms = next(horizons)
            events[event] = {
                "session": session,
                "item": item,
                "ms": offset,
                "next": following,
                "mark": mark,
            }
            windows[mark] = {
                "window_ms": window_ms,
                "source": rng.choice(("desk", "relay", "logger", "mirror")),
            }
            post_session, post_item, post_offset = session, item, offset
            if kind in ("next", "next_midway"):
                post_item, post_offset = following, 0 if kind == "next" else offset
            elif kind == "other_session":
                post_session = unrelated
            elif kind == "wrong_offset":
                post_offset += rng.randint(1, 50) * 20
            elif kind == "wrong_item":
                post_item = other
            cursors[mark] = {
                "session": post_session,
                "item": post_item,
                "ms": post_offset,
            }
            if kind == "no_cursor":
                cursors[mark] = {
                    "session": None,
                    "item": None,
                    "ms": None,
                    "window_ms": window_ms,
                }
            cohorts[kind].append(event)
    return events, cursors, windows, cohorts


def override_event(event):
    return _catalog()[0][event]


def subsequent_cursor(mark):
    return _catalog()[1][mark]


def capture_window(mark):
    return _catalog()[2][mark]


def _cases(rng, count, kind="resume", alternate=None):
    events, _, _, cohorts = _catalog()
    pool = (
        cohorts[kind]
        if alternate is None
        else cohorts[kind][::2] + cohorts[alternate][1::2]
    )
    for event in rng.sample(pool, count):
        yield {"event": event, "mark": events[event]["mark"]}


_AUDIT = User(
    (
        "Where did we actually rejoin after override {event}? Check the post-override cursor, not just the rundown.",
        "Trace the return from {event}. Did the original session restart at the next item, resume, or do something else?",
        "For override {event}, tell me how the rundown came back, if the logs show it.",
    )
)
_EVENT = Call("event", save_as="interruption", event="{event}")
_CURSOR = Call("cursor", save_as="after", mark="{interruption.mark}")
_POSITION = "The subsequent cursor was {after.session}, {after.item} at {after.ms} ms."
_FINDING = {
    "next": "The original session started the next planned item at its head: {after.item}, 0 ms.",
    "resume": "It resumed {after.item} in {after.session} at the interrupted offset of {after.ms} ms.",
    "other_session": "That cursor belongs to {after.session}, not {interruption.session}. The same item and offset don't confirm a rejoin.",
    "no_cursor": "No subsequent cursor was captured in {after.window_ms} ms. The rejoin is unknown.",
    "wrong_offset": f"{_POSITION} That's the interrupted item, but not its prior offset of {{interruption.ms}} ms.",
    "wrong_item": f"{_POSITION} The offset matches, but the item is neither the interrupted nor the planned next item.",
    "next_midway": f"{_POSITION} It landed partway into the next item, not at its head or the interrupted item.",
}


def _audit(kind):
    return Task(
        kind,
        ((_AUDIT, _EVENT, _CURSOR, Assistant((_FINDING[kind],))),),
        lambda rng, count: _cases(rng, count, kind),
    )


SCHEMA = Schema(
    id="radio_live_override_rejoin_point",
    tools=(
        Tool(
            "event",
            ("override_event", "read_override"),
            (
                "Read the interrupted item, position, next item and end marker.",
                "Look up the rundown snapshot at override start.",
            ),
            (Parameter(("event", "override_id")),),
        ),
        Tool(
            "cursor",
            ("post_override_cursor", "first_cursor_after"),
            (
                "Read the first recorded cursor after an end marker.",
                "Find the observed session, item and offset after override end.",
            ),
            (Parameter(("mark", "end_marker")),),
        ),
        Tool(
            "window",
            ("capture_window", "cursor_capture_stats"),
            (
                "Read the capture source and window size after an end marker.",
                "Look up logging coverage, not the cursor itself.",
            ),
            (Parameter(("mark", "end_marker")),),
        ),
        Tool(
            "operator",
            ("override_operator", "desk_handoff"),
            (
                "Read the operator handoff note for an override.",
                "Look up who staffed the override desk.",
            ),
            (Parameter(("event", "override_id")),),
        ),
        Tool(
            "audio",
            ("override_audio", "live_input_record"),
            (
                "Read the source metadata for the live override audio.",
                "Look up the input feed used for a live break.",
            ),
            (Parameter(("event", "override_id")),),
        ),
    ),
    tasks=(
        *(_audit(kind) for kind in _OUTCOMES),
        Task(
            "interrupted_position",
            (
                (
                    User(
                        (
                            "Where was the original rundown when override {event} cut in?",
                            "Read the opening position of {event}, not where we came back.",
                            "Which item and offset did {event} interrupt? Leave playback alone.",
                        )
                    ),
                    _EVENT,
                    Assistant(
                        (
                            "{interruption.session} was on {interruption.item} at {interruption.ms} ms.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observed_position",
            (
                (
                    User(
                        (
                            "Give me just the first cursor after override end marker {mark}.",
                            "Read the first observed session, item and offset after {mark}. No playback changes.",
                            "I only need the post-break cursor at end marker {mark}.",
                        )
                    ),
                    Call("cursor", save_as="after", mark="{mark}"),
                    Assistant((_POSITION,)),
                ),
            ),
            lambda rng, count: _cases(rng, count, alternate="other_session"),
        ),
        Task(
            "capture_only",
            (
                (
                    User(
                        (
                            "Before I decide on a replay, how long was cursor logging active after {mark}? Don't replay it.",
                            "Check logging coverage at end marker {mark}; leave the rundown untouched.",
                            "For end marker {mark}, report the capture window and source only.",
                        )
                    ),
                    Call("window", save_as="coverage", mark="{mark}"),
                    Assistant(
                        ("{coverage.source} logged a {coverage.window_ms} ms window.",)
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, alternate="no_cursor"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "event": (direct_case, override_event),
    "cursor": (direct_case, subsequent_cursor),
    "window": (direct_case, capture_window),
}
