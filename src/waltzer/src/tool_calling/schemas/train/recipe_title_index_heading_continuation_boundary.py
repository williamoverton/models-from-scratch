"""Determine manuscript heading scope at a turn using two bibliographic witnesses."""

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
    rng = Random(71351)
    openings, register = {}, {}
    for opening, line_key, receipt in zip(
        *(rng.sample(range(0x100000), 4800) for _ in range(3))
    ):
        opening, line_key, receipt = (
            f"{value:05x}" for value in (opening, line_key, receipt)
        )
        heading, new_heading = rng.sample(
            ("Pies", "Puddings", "Tarts", "Custards", "Wafers", "Biscuits"), 2
        )
        item = rng.randint(8, 97)
        mark, index = rng.choices(("carry", "break", "unclear"), (4, 4, 2), k=2)
        page = rng.randint(12, 289)
        marks = {
            "carry": f"p. {page}: {heading}; p. {page + 1}, no. {item}: ‘continued’ in the heading position",
            "break": f"p. {page}: {heading}; p. {page + 1}, no. {item}: new rubric ‘{new_heading}’",
            "unclear": f"p. {page}: {heading}; heading position over no. {item} on the next page is torn",
        }
        entries = {
            "carry": f"no. {item} filed under {heading}",
            "break": f"no. {item} filed separately under {new_heading}",
            "unclear": f"no independent index line for no. {item}",
        }
        openings[opening] = {
            "line": line_key,
            "mark": mark,
            "scan": marks[mark],
            "index": index,
            "entry": entries[index],
            "ticket": receipt,
            "pages": f"{page}–{page + 1}",
        }
        if mark == index != "unclear":
            other_scope = "break" if mark == "carry" else "carry"
            register[receipt] = {"scope": mark if rng.random() < 0.78 else other_scope}
    return openings, {row["line"]: row for row in openings.values()}, register


_OPENINGS, _LINES, _REGISTER = _fixtures()


def _scan(opening):
    row = _OPENINGS[opening]
    return {"mark": row["scan"], "scope": row["mark"], "line": row["line"]}


def _index(line):
    row = _LINES[line]
    return {"entry": row["entry"], "scope": row["index"]}


def _record(opening, scope):
    row = _OPENINGS[opening]
    if scope == "unclear" or row["mark"] != scope or row["index"] != scope:
        raise ValueError("Both witnesses must support the scope")
    return {"ticket": row["ticket"]}


def _readback(ticket):
    return _REGISTER[ticket]


def _folio(opening):
    return {"pages": _OPENINGS[opening]["pages"]}


def _cases(rng, count, intent):
    candidates = []
    for opening, row in _OPENINGS.items():
        receipt = row["ticket"]
        stored = _REGISTER.get(receipt)
        outcome = (
            "hold"
            if stored is None
            else ("verified" if stored["scope"] == row["mark"] else "mismatch")
        )
        if (
            intent in ("scan", "index", "folio")
            or intent == outcome
            or (intent == "receipt" and stored)
        ):
            candidates.append(
                {"opening": opening, "line": row["line"], "ticket": receipt}
            )
    yield from rng.sample(candidates, count)


_REQUEST = User(
    (
        "At opening {opening}, file carry or break only if the page mark and independent index agree. Check the filed scope afterward.",
        "Check both witnesses at {opening}. Record the heading boundary only on agreement, then verify the stored scope.",
        "For {opening}, does the heading span the turn? File the scope only if both sources support it and read it back.",
    )
)
_SCAN = Call("scan", opening="{opening}", save_as="page")
_INDEX = Call("index", line="{page.line}", save_as="entry")
_RECORD = Call("record", opening="{opening}", scope="{page.scope}", save_as="filing")
_VERIFY = Call("register", ticket="{filing.ticket}", save_as="stored")
_OPENING = Parameter(("opening", "page_turn"))
_LINE = Parameter(("line", "index_key"))
_TICKET = Parameter(("ticket", "filing_receipt"))

SCHEMA = Schema(
    "recipe_title_index_heading_continuation_boundary",
    (
        Tool(
            "scan",
            ("read_turn_marks", "inspect_heading_rubrics"),
            (
                "Read marks spanning a page turn and the linked index key.",
                "Find heading-position evidence across an opening.",
            ),
            (_OPENING,),
        ),
        Tool(
            "index",
            ("read_index_line", "lookup_independent_entry"),
            (
                "Read the independent index filing for a numbered entry.",
                "Look up how a separate index scopes the item.",
            ),
            (_LINE,),
        ),
        Tool(
            "record",
            ("file_heading_scope", "save_turn_boundary"),
            (
                "File supported carry or break scope for an opening.",
                "Record the agreed heading boundary and return its receipt.",
            ),
            (_OPENING, Parameter(("scope", "boundary"))),
        ),
        Tool(
            "register",
            ("read_scope_register", "inspect_filed_boundary"),
            (
                "Read actual filed scope by receipt.",
                "Retrieve the observed heading boundary from the register.",
            ),
            (_TICKET,),
        ),
        Tool(
            "folio",
            ("locate_opening_pages", "get_opening_span"),
            (
                "Locate the folio span of an opening without interpreting marks.",
                "Return just the paired page numbers.",
            ),
            (_OPENING,),
        ),
    ),
    (
        Task(
            "read-mark",
            (
                (
                    User(
                        (
                            "At {opening}, what is visible in the heading position across the turn? Transcription only.",
                            "Read the page marks for {opening}. Don't use the index yet.",
                            "What do the facing manuscript pages at {opening} actually show? No filing.",
                        )
                    ),
                    _SCAN,
                    Assistant(("{page.mark}.",)),
                ),
            ),
            partial(_cases, intent="scan"),
        ),
        Task(
            "read-index",
            (
                (
                    User(
                        (
                            "Read independent index line {line}; no manuscript inference.",
                            "Where does the separate index file the item on line {line}?",
                            "Quote the filing in index line {line}, not the page marks.",
                        )
                    ),
                    Call("index", line="{line}"),
                    Assistant(("{result.entry}.",)),
                ),
            ),
            partial(_cases, intent="index"),
        ),
        Task(
            "read-register",
            (
                (
                    User(
                        (
                            "What scope is actually filed under {ticket}?",
                            "Read receipt {ticket} from the heading register, without editing it.",
                            "Which boundary did the registry store for filing {ticket}?",
                        )
                    ),
                    Call("register", ticket="{ticket}"),
                    Assistant(("Filed scope: {result.scope}.",)),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "locate-pages",
            (
                (
                    User(
                        (
                            "Which two pages make up opening {opening}? I only need the page numbers.",
                            "Give me the folio span for {opening}, not an interpretation of the marks.",
                            "Locate the facing pages at {opening}; don't read or file heading scope.",
                        )
                    ),
                    Call("folio", opening="{opening}"),
                    Assistant(("Pages {result.pages}.",)),
                ),
            ),
            partial(_cases, intent="folio"),
        ),
        Task(
            "witnesses-insufficient",
            (
                (
                    _REQUEST,
                    _SCAN,
                    _INDEX,
                    Assistant(
                        (
                            "Page: {page.mark}. Index: {entry.entry}. They don't establish an agreed boundary; nothing was filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="hold"),
        ),
        Task(
            "filing-verified",
            (
                (
                    _REQUEST,
                    _SCAN,
                    _INDEX,
                    _RECORD,
                    _VERIFY,
                    Assistant(
                        (
                            "Both witnesses support {page.scope}; the register confirms that scope.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "filing-disagrees",
            (
                (
                    _REQUEST,
                    _SCAN,
                    _INDEX,
                    _RECORD,
                    _VERIFY,
                    Assistant(
                        (
                            "The witnesses support {page.scope}, but the register shows {stored.scope}. The filing failed verification.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "scan": (direct_case, _scan),
    "index": (direct_case, _index),
    "record": (direct_case, _record),
    "register": (direct_case, _readback),
    "folio": (direct_case, _folio),
}
