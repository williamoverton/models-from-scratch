"""Draft fictional closure notices without treating partial scope as routing guidance."""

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


ROOMS = ("Studio", "Workshop")
LINKS = ("Arcade", "Concourse")


def _files():
    """Place independently recorded room and connector marks in opaque files."""
    rng = Random(87061)
    for number in rng.sample(range(1000, 10000), 800):
        closed = rng.choice(ROOMS)
        room_scope = {
            room: "closed" if room == closed else "unlisted" for room in ROOMS
        }
        link_scope = {
            link: rng.choice(("unaffected", "unaffected", "restricted", "unlisted"))
            for link in LINKS
        }
        room_desk = {
            room: rng.choice((mark, mark, mark, "closed", "unlisted", "unknown"))
            for room, mark in room_scope.items()
        }
        link_desk = {
            link: rng.choice((mark, mark, "unaffected", "restricted", "unknown"))
            for link, mark in link_scope.items()
        }
        start = rng.randrange(8, 15)
        interval = {
            "day": f"July {rng.randrange(2, 29)}",
            "hours": f"{start:02}:00–{start + rng.randrange(1, 4):02}:00",
        }
        display = rng.choice(
            (
                "scope under review",
                "earlier notice archived",
                "room notice awaiting update",
            )
        )
        yield (
            f"P{number}",
            (
                (room_scope, link_scope, f"N{rng.randrange(100, 1000)}"),
                (room_desk, link_desk, f"V{rng.randrange(100, 1000)}"),
                interval,
                display,
            ),
        )


FILES = dict(_files())
FILES_IDS = tuple(FILES)


def _marks(record, room, connector):
    """Read just the requested entries from one source."""
    rooms, links, reference = record
    return {"room": rooms[room], "link": links[connector], "ref": reference}


def _notice(file, room, connector):
    """Read the issued notice's scope for the exact room and connector."""
    return _marks(FILES[file][0], room, connector)


def _survey(file, room, connector):
    """Read independently recorded scope marks for those entries."""
    return _marks(FILES[file][1], room, connector)


def _period(file):
    """Read the notice's effective period, not its scope."""
    return FILES[file][2]


def _display(file):
    """Read the current draft display wording, not source evidence."""
    return {"wording": FILES[file][3]}


def _outcome(notice, survey):
    """Classify closure evidence separately from connector evidence."""
    if survey["room"] == "unknown":
        return "missing"
    if notice["room"] != survey["room"]:
        return "conflict"
    if notice["room"] != "closed":
        return "unlisted"
    return (
        "partial" if notice["link"] == survey["link"] == "unaffected" else "room_only"
    )


def _draft(file, room, connector, notice, survey, scope):
    """Simulate a draft with no connector claim unless both records support it."""
    issued = _notice(file, room, connector)
    observed = _survey(file, room, connector)
    if (notice, survey) != (issued["ref"], observed["ref"]) or scope not in (
        "partial",
        "room_only",
    ):
        return {"status": "not drafted"}
    if scope != _outcome(issued, observed):
        return {"status": "not drafted"}
    return {
        "status": "drafted",
        "room": room,
        "connector": connector if scope == "partial" else "omitted",
    }


def _cases(rng, count, *, outcome=None):
    """Vary the question within the same source file, independent of its ID."""
    n = 0
    while n < count:
        file, room, connector = (
            rng.choice(FILES_IDS),
            rng.choice(ROOMS),
            rng.choice(LINKS),
        )
        if (
            outcome is None
            or _outcome(_notice(file, room, connector), _survey(file, room, connector))
            == outcome
        ):
            yield {"file": file, "room": room, "connector": connector}
            n += 1


FILE = Parameter(("file", "closure_ref"))
ROOM = Parameter(("room", "space"))
LINK = Parameter(("connector", "link"))
NOTICE = Call(
    "notice", file="{file}", room="{room}", connector="{connector}", save_as="notice"
)
SURVEY = Call(
    "survey", file="{file}", room="{room}", connector="{connector}", save_as="survey"
)
DRAFT = User(
    (
        "For {file}, draft a closure note for {room} only if the notice and independent survey agree it's closed. Mention {connector} only if both mark it unaffected. No routing advice.",
        "Use the notice and survey on {file} to draft a mock {room} closure, but only if both confirm it. If they also list {connector} as unaffected, say so separately; otherwise omit it.",
        "Please draft a board note on {file} if the notice and independent survey confirm {room} is closed. Include {connector} only as documented unaffected in both. Don't tell people where to go.",
    )
)


def _draft_task(outcome):
    """Draft exactly the corroborated scope or explain why no draft was made."""
    trace = (DRAFT, NOTICE, SURVEY)
    if outcome in ("partial", "room_only"):
        reply = (
            "{result.status}: {result.room} closed; {result.connector} documented unaffected. Not routing guidance."
            if outcome == "partial"
            else "{result.status}: {result.room} closed. Omitted {connector}: notice {notice.link}, survey {survey.link}."
        )
        trace += (
            Call(
                "draft",
                file="{file}",
                room="{room}",
                connector="{connector}",
                notice="{notice.ref}",
                survey="{survey.ref}",
                scope=outcome,
            ),
            Assistant((reply,)),
        )
    else:
        reply = {
            "missing": "The survey lacks a {room} mark; the notice alone ({notice.room}) doesn't confirm the scope. No draft.",
            "conflict": "{room}: the notice says {notice.room}; the survey says {survey.room}. No draft.",
            "unlisted": "Neither source lists {room} as closed. That isn't a claim that it's open. No draft.",
        }[outcome]
        trace += (Assistant((reply,)),)
    return Task(f"draft_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="civic_facility_closure_partial_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "notice",
            ("read_closure_scope", "get_issued_scope"),
            (
                "Read issued scope for one room and connector.",
                "Get notice labels for the room and link.",
            ),
            (FILE, ROOM, LINK),
        ),
        Tool(
            "survey",
            ("read_closure_survey", "get_independent_scope"),
            (
                "Read independent scope marks for a room and connector.",
                "Get survey observations, not the issued scope.",
            ),
            (FILE, ROOM, LINK),
        ),
        Tool(
            "period",
            ("read_closure_interval", "get_notice_hours"),
            ("Read effective dates and hours.", "Get the issued notice's time window."),
            (FILE,),
        ),
        Tool(
            "display",
            ("read_display_copy", "get_board_wording"),
            (
                "Read current draft board wording.",
                "Get what the draft board currently says.",
            ),
            (FILE,),
        ),
        Tool(
            "draft",
            ("draft_scope_notice", "file_practice_closure"),
            (
                "Draft with notice and survey refs: scope partial includes connector, room_only omits it.",
                "Record a mock draft from both refs; scope partial mentions the link, room_only leaves it out.",
            ),
            (
                FILE,
                ROOM,
                LINK,
                Parameter(("notice", "notice_ref")),
                Parameter(("survey", "survey_ref")),
                Parameter(("scope", "draft_scope")),
            ),
        ),
    ),
    tasks=(
        *(
            _draft_task(outcome)
            for outcome in ("partial", "room_only", "missing", "conflict", "unlisted")
        ),
        Task(
            "issued_scope",
            (
                (
                    User(
                        (
                            "On {file}, what does the issued notice itself say about {room} and {connector}?",
                            "Quote the issued scope labels for {room} and {connector} in {file}; no survey or update.",
                            "Check just the notice on {file} for {room} and {connector}, not the board copy.",
                        )
                    ),
                    NOTICE,
                    Assistant(
                        (
                            "Notice {notice.ref}: {room} {notice.room}; {connector} {notice.link}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "survey_scope",
            (
                (
                    User(
                        (
                            "For {file}, what did the independent survey record for {room} and {connector}?",
                            "Pull {room} and {connector}'s survey marks on {file}, without reading the notice.",
                            "Give me the survey's actual {room} and {connector} labels from {file}; don't draft anything.",
                        )
                    ),
                    SURVEY,
                    Assistant(
                        (
                            "Survey {survey.ref}: {room} {survey.room}; {connector} {survey.link}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "period_only",
            (
                (
                    User(
                        (
                            "What day and hours are listed on the notice for {file}?",
                            "Get {file}'s effective time window, not affected rooms.",
                            "When does the closure notice on {file} apply according to its schedule?",
                        )
                    ),
                    Call("period", file="{file}"),
                    Assistant(("The notice applies on {result.day}, {result.hours}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "display_only",
            (
                (
                    User(
                        (
                            "What wording is on the draft board for {file} now?",
                            "Read back the current display copy for {file} without changing it.",
                            "Can you quote the board draft for {file}, rather than the issued notice?",
                        )
                    ),
                    Call("display", file="{file}"),
                    Assistant(("The draft board says: '{result.wording}'.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "notice": (direct_case, _notice),
    "survey": (direct_case, _survey),
    "period": (direct_case, _period),
    "display": (direct_case, _display),
    "draft": (direct_case, _draft),
}
