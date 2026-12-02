"""Reconcile calendar fields independently; a date confirmation is not time evidence."""

from datetime import date, timedelta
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
    rng = Random(51782)
    titles = (
        "piano lesson",
        "bike pickup",
        "choir practice",
        "window wash",
        "screen repair",
        "dentist visit",
        "sewing lesson",
        "garden club",
        "reading group",
        "swim lesson",
    )
    times = (
        "08:30",
        "09:00",
        "10:15",
        "12:45",
        "14:00",
        "15:30",
        "16:15",
        "18:00",
        "19:30",
    )
    pages, messages, slips, packets, indices = {}, {}, {}, {}, {}
    refs = [rng.sample(range(10000, 99999), 800) for _ in range(4)]
    for serials in zip(*refs, strict=True):
        page, message, slip, packet = (
            f"{prefix}{serial}" for prefix, serial in zip("PMSK", serials, strict=True)
        )
        title = rng.choice(titles)
        base = date(2022, 1, 1) + timedelta(days=rng.randrange(2400))
        other = base + timedelta(days=rng.choice((-3, -1, 1, 2, 7)))
        message_date = rng.choice((base, base, base, other))
        slip_date = rng.choice((base, base, message_date, other))
        first, second = rng.sample(times, 2)
        paper_time = rng.choice((first, first, "not written"))
        message_time = rng.choice((first, first, second, "not written"))
        pages[page] = {"event": title, "date": base.isoformat(), "time": paper_time}
        messages[message] = {
            "event": title,
            "date": message_date.isoformat(),
            "time": message_time,
        }
        slips[slip] = {"event": title, "date": slip_date.isoformat()}
        indices[page] = {"packet": packet, "message": message, "slip": slip}
        packets[packet] = (page, message, slip)
    return pages, messages, slips, packets, indices


_PAGES, _MESSAGES, _SLIPS, _PACKETS, _INDICES = _fixtures()


def _paper(page):
    return _PAGES[page]


def _message(message):
    return _MESSAGES[message]


def _slip(slip):
    return _SLIPS[slip]


def _index(page):
    return _INDICES[page]


def _compare(packet):
    page, message, slip = _PACKETS[packet]
    paper, text, receipt = _paper(page), _message(message), _slip(slip)
    days = (paper["date"], text["date"], receipt["date"])
    if len(set(days)) == 1:
        dates = f"all three agree on {days[0]}"
    else:
        dates = f"conflict: page {days[0]}, message {days[1]}, later slip {days[2]}"
    present = [
        (source, row["time"])
        for source, row in (("page", paper), ("message", text))
        if row["time"] != "not written"
    ]
    if not present:
        times = "no source states a time"
    elif len(present) == 1:
        source, time = present[0]
        times = f"only the {source} gives {time}; not independently confirmed"
    elif present[0][1] == present[1][1]:
        times = f"page and message both give {present[0][1]}"
        if days[0] != days[1]:
            times += ", but for different dates"
    else:
        times = f"conflict: page {present[0][1]}, message {present[1][1]}"
    return {"event": paper["event"], "date": dates, "time": times}


def _cases(rng, count):
    for packet in rng.sample(tuple(_PACKETS), count):
        page, message, slip = _PACKETS[packet]
        yield {"page": page, "message": message, "slip": slip, "packet": packet}


_PAGE = Parameter(("page", "paper_entry"))
_REPORT = Assistant(
    (
        "For {result.event}: dates — {result.date}. Times — {result.time}. The later slip is date-only.",
    )
)

SCHEMA = Schema(
    "household_calendar_multisource_time_conflict",
    (
        Tool(
            "paper",
            ("read_paper_calendar_entry", "inspect_calendar_page"),
            (
                "Read the calendar page's literal date and time, if written.",
                "Fetch the paper observation without reconciling it.",
            ),
            (_PAGE,),
        ),
        Tool(
            "message",
            ("read_household_message", "inspect_event_message"),
            (
                "Read the independently sent message's date and time.",
                "Fetch what the message says about the event.",
            ),
            (Parameter(("message", "message_ref")),),
        ),
        Tool(
            "slip",
            ("read_later_date_slip", "get_date_confirmation"),
            (
                "Read the later date-only slip; it carries no time.",
                "Fetch the independent date confirmation, not a time.",
            ),
            (Parameter(("slip", "receipt_ref")),),
        ),
        Tool(
            "index",
            ("find_event_evidence_packet", "lookup_page_source_refs"),
            (
                "Find the evidence packet and source references indexed to a page.",
                "Resolve a paper entry to its related message, slip and packet IDs.",
            ),
            (_PAGE,),
        ),
        Tool(
            "compare",
            ("compare_calendar_evidence", "reconcile_event_fields"),
            (
                "Compare date and time separately across the sources in a packet.",
                "Report agreement, missing values and conflicts by field for a packet.",
            ),
            (Parameter(("packet", "evidence_bundle")),),
        ),
    ),
    (
        Task(
            "literal_page",
            (
                (
                    User(
                        (
                            "Read page {page} as written; don't check the message.",
                            "What date and time are actually on calendar entry {page}?",
                            "Copy the scheduling details from paper entry {page} only.",
                        )
                    ),
                    Call("paper", page="{page}"),
                    Assistant(
                        ("Paper: {result.event}, {result.date}; time: {result.time}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "literal_message",
            (
                (
                    User(
                        (
                            "What did message {message} actually say about the date and time?",
                            "Read the event details in {message} without reconciling them.",
                            "Pull the date and any time from message {message} only.",
                        )
                    ),
                    Call("message", message="{message}"),
                    Assistant(
                        (
                            "Message: {result.event}, {result.date}; time: {result.time}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "later_confirmation",
            (
                (
                    User(
                        (
                            "Open later slip {slip}. Tell me what it confirms, not what we previously assumed.",
                            "Read the date confirmation {slip}. Does this slip itself state a time?",
                            "For {slip}, give me the date on the later slip and say whether it includes a time.",
                        )
                    ),
                    Call("slip", slip="{slip}"),
                    Assistant(
                        (
                            "The slip records {result.event} on {result.date}. It gives no time.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_packet",
            (
                (
                    User(
                        (
                            "Use packet {packet} to tell me what agrees or conflicts, separately for date and time.",
                            "Compare the page, message and later slip in {packet}. Don't treat a confirmed date as a confirmed time.",
                            "For packet {packet}, which fields are corroborated, disputed or missing? Report only; no edits.",
                        )
                    ),
                    Call("compare", packet="{packet}"),
                    _REPORT,
                ),
            ),
            _cases,
        ),
        Task(
            "compare_from_page",
            (
                (
                    User(
                        (
                            "Find the evidence packet linked to {page} and compare its dates and times, including the later slip.",
                            "Starting with paper entry {page}, locate its packet and report agreement or conflict by field. Don't pick a meeting time.",
                            "Pull up the sources filed under {page} and reconcile date separately from time. Leave the calendar alone.",
                        )
                    ),
                    Call("index", page="{page}", save_as="index"),
                    Call("compare", packet="{index.packet}"),
                    _REPORT,
                ),
            ),
            _cases,
        ),
        Task(
            "source_inventory",
            (
                (
                    User(
                        (
                            "Which packet, message and slip are filed under {page}? IDs only.",
                            "Get me the source references indexed to calendar page {page}; no comparison yet.",
                            "Just locate the evidence associated with paper entry {page}.",
                        )
                    ),
                    Call("index", page="{page}"),
                    Assistant(
                        (
                            "Packet {result.packet}; message {result.message}; slip {result.slip}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "paper": (direct_case, _paper),
    "message": (direct_case, _message),
    "slip": (direct_case, _slip),
    "index": (direct_case, _index),
    "compare": (direct_case, _compare),
}
