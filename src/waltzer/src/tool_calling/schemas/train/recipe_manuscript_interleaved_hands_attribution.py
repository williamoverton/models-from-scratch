"""Attribute a transcription span to a writing hand, not to an author."""

from functools import partial
from itertools import product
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
    rng = Random(67135)
    leaves, register = {}, {}
    phrases = product(
        ("slice", "rinse", "weigh", "peel", "chop", "soak", "crush", "trim"),
        (
            "apples",
            "quinces",
            "pears",
            "almonds",
            "turnips",
            "shallots",
            "carrots",
            "chestnuts",
        ),
        (
            "before dawn",
            "for the filling",
            "over a bowl",
            "after resting",
            "in batches",
        ),
    )
    for verb, ingredient, qualifier in phrases:
        quote = f"{verb} the {ingredient} {qualifier}"
        for state in ("verified", "mismatch", "blocked"):
            leaf, receipt = (f"{rng.getrandbits(44):011x}" for _ in range(2))
            span, nearby = rng.sample(range(3, 22), 2)
            hand, other = rng.sample(("H1", "H2", "H3", "H4", "H5"), 2)
            first = (span, hand)
            second = first
            if state == "blocked":
                second = rng.choice(((span, other), (nearby, other), None))
            leaves[leaf] = (quote, span, first, second, (nearby, other), receipt)
            if second == first:
                observed_span, observed_hand = (
                    (span, hand)
                    if state == "verified"
                    else rng.choice(((nearby, hand), (span, other)))
                )
                register[receipt] = {
                    "leaf": leaf,
                    "span": _span(observed_span),
                    "hand": observed_hand,
                    "request_quote": quote,
                }
    return leaves, register


def _span(line):
    return f"L{line}a"


_LEAVES, _REGISTER = _fixtures()


def _note(entry):
    return f"{_span(entry[0])}={entry[1]}" if entry else "not recorded"


def _read_text(leaf):
    quote, span, *_ = _LEAVES[leaf]
    return {"span": _span(span), "quote": quote}


def _read_notes(leaf):
    quote, span, first, second, nearby, _ = _LEAVES[leaf]
    return {
        "quote": quote,
        "span": _span(span),
        "letterforms": _note(first),
        "penwork": _note(second),
        "adjacent_run": _note(nearby),
    }


def _assess(leaf, span):
    quote, line, first, second, nearby, _ = _LEAVES[leaf]
    result = {
        "quote": quote,
        "span": span,
        "readings": f"{_note(first)}; {_note(second)}",
        "adjacent_run": _note(nearby),
    }
    if span != _span(line) or first != second:
        if second is None:
            reason = "No independent penwork reading is recorded."
        elif span != _span(line) or second[0] != line:
            reason = "The two readings do not both cover the requested span."
        else:
            reason = "Letterform and penwork readings disagree on the hand."
        return result | {"finding": reason}
    hand = first[1]
    return result | {
        "hand": hand,
        "finding": f"Letterforms and penwork independently assign {span} to {hand}.",
    }


def _record(leaf, span, hand):
    if _assess(leaf, span).get("hand") != hand:
        raise ValueError("No matching span evidence")
    return {"receipt": _LEAVES[leaf][-1]}


def _read_receipt(receipt):
    return _REGISTER[receipt]


def _cases(rng, count, intent):
    pool = {}
    entries = list(_LEAVES.items())
    rng.shuffle(entries)
    for leaf, (quote, line, _, _, _, receipt) in entries:
        span = _span(line)
        evidence = _assess(leaf, span)
        observed = _REGISTER.get(receipt)
        if intent in ("notes", "assess", "text"):
            case = {"leaf": leaf, "span": span}
        elif intent == "receipt" and observed:
            case = {"receipt": receipt}
        elif intent == "blocked" and "hand" not in evidence:
            case = {"leaf": leaf, "span": span}
        elif observed and intent == (
            "verified"
            if (observed["leaf"], observed["span"], observed["hand"])
            == (leaf, span, evidence["hand"])
            else "mismatch"
        ):
            case = {"leaf": leaf, "span": span}
        else:
            continue
        pool.setdefault(quote, case)
    yield from rng.sample(tuple(pool.values()), count)


_REQUEST = User(
    (
        "On leaf {leaf}, record a writing hand for {span} only if the independent notes agree on that exact span. Read the entry back; don't assign authorship.",
        "If both handwriting readings support the same hand for {span} on {leaf}, save that span attribution and verify it. No recipe credit.",
        "Attribute {span} of {leaf} in the hand index if the notes agree for that stretch, then check what the index shows. Leave authorship alone.",
    )
)
_ASSESS = Call("assess", leaf="{leaf}", span="{span}", save_as="evidence")
_RECORD = Call(
    "record",
    leaf="{leaf}",
    span="{evidence.span}",
    hand="{evidence.hand}",
    save_as="write",
)
_VERIFY = Call("receipt", receipt="{write.receipt}", save_as="index")
_LEAF = Parameter(("leaf", "folio"))
_SPAN = Parameter(("span", "text_run"))

SCHEMA = Schema(
    "recipe_manuscript_interleaved_hands_attribution",
    (
        Tool(
            "text",
            ("read_manuscript_span", "get_leaf_transcription"),
            (
                "Read the exact indexed text run on a leaf.",
                "Return the source quotation and its span label.",
            ),
            (_LEAF,),
        ),
        Tool(
            "notes",
            ("read_hand_notes", "get_palaeography_notes"),
            (
                "Read exact coverage of letterform and penwork notes.",
                "List the span and hand in each handwriting observation.",
            ),
            (_LEAF,),
        ),
        Tool(
            "assess",
            ("assess_span_hand", "compare_hand_readings"),
            (
                "Require agreeing independent notes for the exact span.",
                "Test whether both handwriting observations support one hand for this run.",
            ),
            (_LEAF, _SPAN),
        ),
        Tool(
            "record",
            ("record_span_hand", "file_hand_index_entry"),
            (
                "Store a supported span-to-hand attribution, not authorship.",
                "Write an evidenced hand index entry and return its receipt.",
            ),
            (_LEAF, _SPAN, Parameter(("hand", "scribe_label"))),
        ),
        Tool(
            "receipt",
            ("read_hand_index", "inspect_attribution_receipt"),
            (
                "Read the independently observed index entry by receipt.",
                "Return the stored leaf, span and hand from the hand register.",
            ),
            (Parameter(("receipt", "entry_ticket")),),
        ),
    ),
    (
        Task(
            "read-text",
            (
                (
                    User(
                        (
                            "Quote the indexed run on {leaf} and give its span label.",
                            "Which exact words are transcribed in the indexed run on {leaf}?",
                            "Show the transcription and locator for the cataloged run on {leaf}.",
                        )
                    ),
                    Call("text", leaf="{leaf}"),
                    Assistant(("{result.span}: “{result.quote}”",)),
                ),
            ),
            partial(_cases, intent="text"),
        ),
        Task(
            "read-notes",
            (
                (
                    User(
                        (
                            "Read the separate letterform and penwork notes for {leaf}, including their coverage.",
                            "What does each handwriting note actually cover on {leaf}?",
                            "Show the two observations and their span labels on {leaf}; don't reconcile them.",
                        )
                    ),
                    Call("notes", leaf="{leaf}"),
                    Assistant(
                        (
                            "For “{result.quote}” ({result.span}): letterforms {result.letterforms}; penwork {result.penwork}. Adjacent run: {result.adjacent_run}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="notes"),
        ),
        Task(
            "assess-span",
            (
                (
                    User(
                        (
                            "Do the notes support a hand for {span} on {leaf}? Don't update the index.",
                            "Assess the handwriting evidence for {leaf}, span {span}, read only.",
                            "Can {span} on {leaf} be assigned to one writing hand? Just report the evidence.",
                        )
                    ),
                    _ASSESS,
                    Assistant(("For “{evidence.quote}”: {evidence.finding}",)),
                ),
            ),
            partial(_cases, intent="assess"),
        ),
        Task(
            "read-entry",
            (
                (
                    User(
                        (
                            "Which leaf, span and hand are stored under {receipt}?",
                            "Look up index receipt {receipt}; report its exact recorded attribution.",
                            "Read the hand register entry for receipt {receipt}.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "For the request on “{result.request_quote}”, the index shows {result.leaf}, {result.span}: {result.hand}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "insufficient-evidence",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    Assistant(
                        (
                            "For “{evidence.quote}”: {evidence.finding} I left the index unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "record-confirmed",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _RECORD,
                    _VERIFY,
                    Assistant(
                        (
                            "The index confirms {index.hand} for {index.span} (“{evidence.quote}”). This is handwriting attribution only.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "record-disagreement",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _RECORD,
                    _VERIFY,
                    Assistant(
                        (
                            "I couldn't verify “{evidence.quote}”: expected {evidence.span} → {evidence.hand}; the index shows {index.span} → {index.hand}. No authorship was assigned.",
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
    "text": (direct_case, _read_text),
    "notes": (direct_case, _read_notes),
    "assess": (direct_case, _assess),
    "record": (direct_case, _record),
    "receipt": (direct_case, _read_receipt),
}
