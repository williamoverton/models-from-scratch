"""Bind a margin alternative only to a uniquely anchored source occurrence."""

from dataclasses import dataclass
from functools import partial
from itertools import combinations, product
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


@dataclass(frozen=True)
class _Note:
    text: str
    spans: tuple[tuple[str, str], ...]
    anchors: tuple[str, ...]
    receipt: str

    @property
    def context(self):
        return "; ".join(f"{span} {text}" for span, text in self.spans)


def _fixtures():
    rng = Random(26859)
    notes, links = {}, {}
    swaps = (
        ("butter", "dripping"),
        ("honey", "treacle"),
        ("cream", "milk"),
        ("mace", "nutmeg"),
        ("lemon", "orange"),
        ("raisins", "currants"),
        ("almonds", "walnuts"),
        ("sherry", "cider"),
    )
    uses = (
        "the dough",
        "the glaze",
        "the filling",
        "the paste",
        "the sauce",
        "the topping",
        "the batter",
        "the custard",
    )
    for (original, alternate), pair in product(swaps, combinations(uses, 2)):
        for state in ("verified", "mismatch", "blocked"):
            note, receipt = (f"{rng.getrandbits(48):012x}" for _ in range(2))
            locations = sorted(rng.sample(range(4, 23), 2))
            ordered_uses = rng.sample(pair, 2)
            spans = tuple(
                (f"L{line}b", f"{original} for {use}")
                for line, use in zip(locations, ordered_uses)
            )
            first, second = rng.sample([span for span, _ in spans], 2)
            anchors = (first,)
            if state == "blocked":
                anchors = rng.choice(((), (first, second), (f"L{locations[0]}a",)))
            row = _Note(f"or {alternate}", spans, anchors, receipt)
            notes[note] = row
            if state != "blocked":
                links[receipt] = {
                    "note": note,
                    "text": row.text,
                    "context": row.context,
                    "span": first
                    if state == "verified"
                    else rng.choice((second, "page only")),
                }
    return notes, links


_NOTES, _LINKS = _fixtures()


def _read_margin(note):
    row = _NOTES[note]
    return {"text": row.text, "context": row.context, "level": "page"}


def _read_anchors(note):
    row = _NOTES[note]
    return {
        "text": row.text,
        "context": row.context,
        "ends": ", ".join(row.anchors) or "none recorded",
    }


def _assess(note):
    row = _NOTES[note]
    result = {"text": row.text, "context": row.context}
    if not row.anchors:
        return result | {"finding": "No anchor is recorded."}
    if len(row.anchors) != 1:
        return result | {
            "finding": f"The mark has two recorded endpoints: {', '.join(row.anchors)}."
        }
    span = row.anchors[0]
    if span not in dict(row.spans):
        return result | {
            "finding": f"The mark ends at {span}, outside either ingredient occurrence."
        }
    return result | {
        "span": span,
        "finding": f"The only documented endpoint is {span}.",
    }


def _bind(note, span):
    if _assess(note).get("span") != span:
        raise ValueError("No exact anchor for that occurrence")
    return {"receipt": _NOTES[note].receipt}


def _read_binding(receipt):
    return _LINKS[receipt]


def _cases(rng, count, intent):
    pool = {}
    entries = list(_NOTES.items())
    rng.shuffle(entries)
    for note, row in entries:
        evidence = _assess(note)
        observed = _LINKS.get(row.receipt)
        if intent in ("margin", "anchors", "assess"):
            case = {"note": note}
        elif intent == "receipt" and observed is not None:
            case = {"receipt": row.receipt}
        elif intent == "blocked" and "span" not in evidence:
            case = {"note": note}
        elif observed is not None and intent == (
            "verified" if evidence["span"] == observed["span"] else "mismatch"
        ):
            case = {"note": note}
        else:
            continue
        pool.setdefault((row.text, frozenset(text for _, text in row.spans)), case)
    yield from rng.sample(tuple(pool.values()), count)


_REQUEST = User(
    (
        "Bind margin alternative {note} if its mark singles out an exact ingredient occurrence. Verify the link; otherwise leave it page-level.",
        "For {note}, move the alternative from page scope only if one exact anchor is documented, and read back any binding.",
        "Check the scope of {note}. Link it only to a uniquely anchored occurrence and verify that link. If unresolved, keep the page annotation.",
    )
)
_ASSESS = Call("assess", note="{note}", save_as="evidence")
_BIND = Call("bind", note="{note}", span="{evidence.span}", save_as="write")
_VERIFY = Call("receipt", receipt="{write.receipt}", save_as="binding")
_NOTE = Parameter(("note", "marginal_entry"))

SCHEMA = Schema(
    "recipe_manuscript_marginal_alternative_scope",
    (
        Tool(
            "margin",
            ("read_margin_alternative", "transcribe_marginal_note"),
            (
                "Read the literal margin text, page scope and nearby occurrences.",
                "Return the page annotation and nearby ingredient wording.",
            ),
            (_NOTE,),
        ),
        Tool(
            "anchors",
            ("read_margin_anchor_marks", "get_pointer_endpoints"),
            (
                "Read documented endpoints without interpreting scope.",
                "List recorded endpoints of the margin mark.",
            ),
            (_NOTE,),
        ),
        Tool(
            "assess",
            ("assess_alternative_scope", "resolve_margin_anchor"),
            (
                "Determine whether a documented mark identifies exactly one occurrence.",
                "Resolve the alternative from explicit endpoints, not similar wording.",
            ),
            (_NOTE,),
        ),
        Tool(
            "bind",
            ("bind_margin_alternative", "save_occurrence_alternative"),
            (
                "Bind the note to its uniquely supported occurrence and return a receipt.",
                "Save an exact scope link without rewriting the source.",
            ),
            (_NOTE, Parameter(("span", "ingredient_occurrence"))),
        ),
        Tool(
            "receipt",
            ("read_scope_receipt", "inspect_alternative_binding"),
            (
                "Read independently observed annotation scope by receipt.",
                "Get the actual note scope from the binding index.",
            ),
            (Parameter(("receipt", "scope_ticket")),),
        ),
    ),
    (
        Task(
            "margin-text",
            (
                (
                    User(
                        (
                            "Quote the page annotation {note} alongside its neighboring ingredient phrases. No scope decision.",
                            "What does {note} actually say in the margin, and what candidate wording is nearby?",
                            "Read {note} as transcribed at page level, including the lines next to it.",
                        )
                    ),
                    Call("margin", note="{note}"),
                    Assistant(
                        (
                            "{result.level} scope: “{result.text}”. Nearby: {result.context}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="margin"),
        ),
        Task(
            "anchor-observations",
            (
                (
                    User(
                        (
                            "Which endpoints are documented for the mark on {note}? Just read the record.",
                            "List the pointer endpoints for {note} without assigning a scope.",
                            "Show the marked endpoints and local wording around {note}; don't interpret them.",
                        )
                    ),
                    Call("anchors", note="{note}"),
                    Assistant(
                        (
                            "“{result.text}”; nearby: {result.context}. Endpoints: {result.ends}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="anchors"),
        ),
        Task(
            "assess-scope",
            (
                (
                    User(
                        (
                            "Does the mark on {note} support one exact occurrence? Don't change the annotation.",
                            "Decide whether {note} can be scoped more narrowly, read only.",
                            "Check scope evidence for {note} and explain any ambiguity, without binding it.",
                        )
                    ),
                    _ASSESS,
                    Assistant(
                        (
                            "“{evidence.text}”; nearby: {evidence.context}. {evidence.finding}",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="assess"),
        ),
        Task(
            "read-binding",
            (
                (
                    User(
                        (
                            "What scope does the binding register show for {receipt}?",
                            "Read {receipt} and report the observed scope and the margin text.",
                            "Look up scope receipt {receipt}; tell me what it actually points to.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(("“{result.text}” ({result.context}): {result.span}.",)),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "retain-page-note",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    Assistant(
                        (
                            "“{evidence.text}”; nearby: {evidence.context}. {evidence.finding} I left it page-level.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "binding-confirmed",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _BIND,
                    _VERIFY,
                    Assistant(
                        ("The register confirms “{evidence.text}” at {binding.span}.",)
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "binding-disagreement",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _BIND,
                    _VERIFY,
                    Assistant(
                        (
                            "I couldn't verify “{evidence.text}”: the mark supports {evidence.span}, but the register shows {binding.span}.",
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
    "margin": (direct_case, _read_margin),
    "anchors": (direct_case, _read_anchors),
    "assess": (direct_case, _assess),
    "bind": (direct_case, _bind),
    "receipt": (direct_case, _read_binding),
}
