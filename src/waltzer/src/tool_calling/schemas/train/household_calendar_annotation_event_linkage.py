"""Reconcile a calendar arrow with dated entries without turning inference into source text."""

from datetime import date, timedelta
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


def _fixtures():
    rng = Random(19267)
    labels = (
        "boiler service",
        "choir practice",
        "library pickup",
        "bike tune-up",
        "piano lesson",
        "seed swap",
        "window cleaning",
        "dog trim",
        "reading club",
        "pool lesson",
    )
    marks, copies = {}, {}
    n = 2400
    mark_refs, reader_refs = (rng.sample(range(10000, 99999), n) for _ in range(2))
    events = iter(rng.sample(range(10000, 99999), n * 2))
    for serial, reader_id in zip(mark_refs, reader_refs, strict=True):
        mark, copy = f"M{serial}", f"R{reader_id}"
        source = date(2022, 1, 1) + timedelta(days=rng.randrange(1800))
        left, right = sorted(rng.sample((*range(-10, 0), *range(1, 16)), 2))
        dates = {
            "B": (source + timedelta(days=left)).isoformat(),
            "C": (source + timedelta(days=right)).isoformat(),
        }
        endpoints = rng.choice((("B",), ("C",), ("B", "C"), ()))
        label, other = rng.sample(labels, 2)
        titles = {cell: rng.choice((label, label, other)) for cell in dates}
        ids = {"B": f"E{next(events)}", "C": f"E{next(events)}"}
        witness = rng.choice(("B", "C", "unreadable"))
        observed_date = dates.get(witness, "unreadable")
        if witness in dates and rng.randrange(8) == 0:
            observed_date = (
                date.fromisoformat(observed_date) + timedelta(days=rng.choice((-1, 1)))
            ).isoformat()
        copies[copy] = {"event": ids.get(witness, "none"), "date": observed_date}
        endpoint_text = " or ".join(endpoints) if endpoints else "off edge"
        ink = {
            "source": source.isoformat(),
            "ink": f"{label}; arrow to {endpoint_text}",
        }
        block = "; ".join(
            f"{cell}: {ids[cell]} {dates[cell]} {titles[cell]}" for cell in dates
        )
        usable = [cell for cell in endpoints if titles[cell] == label]
        if not endpoints:
            conclusion = "No destination can be assigned: the arrow runs off the page."
        elif not usable:
            conclusion = "No dated entry fits both the endpoint and the wording."
        elif len(usable) > 1:
            conclusion = (
                "Possible destinations: "
                + " or ".join(f"{dates[cell]} ({ids[cell]})" for cell in usable)
                + "."
            )
        else:
            cell = usable[0]
            conclusion = f"Inferred destination: {dates[cell]} ({ids[cell]})."
        cell = usable[0] if len(usable) == 1 else None
        event = ids[cell] if cell else "none"
        inferred = dates[cell] if cell else "none"
        match = cell is not None and copies[copy] == {"event": event, "date": inferred}
        finding = {
            "source": ink["source"],
            "destination": conclusion,
            "event": event,
            "date": inferred,
            "reader": copy,
        }
        marks[mark] = (ink, block, finding, match)
    return marks, copies


_MARKS, _COPIES = _fixtures()


def _read_ink(mark):
    return _MARKS[mark][0]


def _read_entries(mark):
    return {"entries": _MARKS[mark][1]}


def _match_arrow(mark):
    return _MARKS[mark][2]


def _second_reader(reader):
    return _COPIES[reader]


def _record_link(mark, event):
    _, _, finding, agrees = _MARKS[mark]
    if not agrees or finding["event"] != event:
        return {"status": "not recorded"}
    return {"status": "recorded", "date": finding["date"]}


def _cases(rng, count, agreement=None):
    pool = [
        mark
        for mark, (_, _, _, agrees) in _MARKS.items()
        if agreement is None or agrees == agreement
    ]
    for mark in rng.sample(pool, count):
        yield {"mark": mark, "reader": _MARKS[mark][2]["reader"]}


_LINK = User(
    (
        "For mark {mark}, check the arrow against the dated entries and the second reader. Save a link only if one inferred entry and the independent reading agree on event and date.",
        "I'd like a link for {mark} only if the arrow yields one entry and the other reader has that same event and date. Check both first.",
        "Compare the dated destination of {mark} with the second reading. Record the link only if there's one candidate and both sources agree on which event and date.",
    )
)
_MATCH = Call("match", mark="{mark}", save_as="match")
_READER = Call("reader", reader="{match.reader}", save_as="reader_copy")
_MARK = Parameter(("mark", "annotation_ref"))
_READER_PARAM = Parameter(("reader", "reading_ref"))

SCHEMA = Schema(
    "household_calendar_annotation_event_linkage",
    (
        Tool(
            "ink",
            ("read_arrow_transcription", "inspect_calendar_ink"),
            (
                "Read the source cell date and literal arrow transcription.",
                "Show what was copied from the mark, not inferred.",
            ),
            (_MARK,),
        ),
        Tool(
            "entries",
            ("list_dated_entries", "read_nearby_calendar_cells"),
            (
                "List nearby dated entries and their cell labels.",
                "Read event IDs, dates and titles around an arrow.",
            ),
            (_MARK,),
        ),
        Tool(
            "match",
            ("match_arrow_to_entry", "infer_annotated_destination"),
            (
                "Match endpoint and ink to dated events; return the second-reading ref.",
                "Find candidate destinations without recording a link; include the reader ref.",
            ),
            (_MARK,),
        ),
        Tool(
            "reader",
            ("read_second_transcription", "get_independent_arrow_reading"),
            (
                "Read the independently transcribed endpoint event and date.",
                "Fetch the second reader's endpoint observation by reference.",
            ),
            (_READER_PARAM,),
        ),
        Tool(
            "write",
            ("record_annotation_link", "attach_arrow_to_event"),
            (
                "Save a verified arrow-to-event association, not a calendar change.",
                "Link an annotation to its independently verified event.",
            ),
            (_MARK, Parameter(("event", "entry_id"))),
        ),
    ),
    (
        Task(
            "literal_ink",
            (
                (
                    User(
                        (
                            "What does mark {mark} actually say, and where is it written?",
                            "Copy the ink and the source date for {mark}; don't interpret it.",
                            "For {mark}, give me the arrow as transcribed and its original cell date.",
                        )
                    ),
                    Call("ink", mark="{mark}"),
                    Assistant(
                        ("Source cell {result.source}; transcription: {result.ink}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "nearby_entries",
            (
                (
                    User(
                        (
                            "List the dated entries around {mark}, not which one the arrow means.",
                            "Which dated calendar entries are near mark {mark}?",
                            "I only want the event list near {mark}, with the cell labels.",
                        )
                    ),
                    Call("entries", mark="{mark}"),
                    Assistant(("{result.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "infer_only",
            (
                (
                    User(
                        (
                            "Where could {mark} point? Keep its source cell separate, and don't link anything.",
                            "Can you match {mark} to a dated event? I just want your read of the arrow.",
                            "Tell me the source date and possible destination dates for {mark}; no record changes.",
                        )
                    ),
                    _MATCH,
                    Assistant(
                        (
                            "The source cell is {match.source}. {match.destination} No link recorded.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "independent_reading",
            (
                (
                    User(
                        (
                            "Read the second transcription {reader} for {mark}, without reconciling it.",
                            "What event and date did the other reader see in {reader}?",
                            "For mark {mark}, pull up what reader slip {reader} actually says.",
                        )
                    ),
                    Call("reader", reader="{reader}"),
                    Assistant(
                        ("Second reading: event {result.event}, date {result.date}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_and_link",
            (
                (
                    _LINK,
                    _MATCH,
                    _READER,
                    Call("write", mark="{mark}", event="{match.event}"),
                    Assistant(
                        (
                            "Source cell: {match.source}. Both readings support {match.event} on {result.date}; the link is {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, agreement=True),
        ),
        Task(
            "verify_and_hold",
            (
                (
                    _LINK,
                    _MATCH,
                    _READER,
                    Assistant(
                        (
                            "No link saved. Source cell: {match.source}. {match.destination} The second reading gives event {reader_copy.event}, date {reader_copy.date}; the required unique agreement is missing.",
                        )
                    ),
                ),
            ),
            partial(_cases, agreement=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "ink": (direct_case, _read_ink),
    "entries": (direct_case, _read_entries),
    "match": (direct_case, _match_arrow),
    "reader": (direct_case, _second_reader),
    "write": (direct_case, _record_link),
}
