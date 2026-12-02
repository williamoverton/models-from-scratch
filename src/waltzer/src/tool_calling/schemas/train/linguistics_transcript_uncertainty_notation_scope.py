"""Resolve editorial glyphs only under an explicit local convention."""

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

_LEAD = (
    "again",
    "apparently",
    "before",
    "clearly",
    "finally",
    "first",
    "here",
    "instead",
    "later",
    "maybe",
    "nearby",
    "now",
    "once",
    "quietly",
    "there",
    "today",
)
_WORD = (
    "lantern",
    "handle",
    "ladder",
    "shelter",
    "window",
    "garden",
    "awning",
    "parcel",
    "basket",
    "button",
    "ribbon",
    "valley",
    "circle",
    "rattle",
    "chorus",
    "bridge",
)
_DELIMITERS = {
    "[ ]": ("[", "]"),
    "( )": ("(", ")"),
    "< >": ("<", ">"),
    "‹ ›": ("‹", "›"),
}
_MEANINGS = (
    "unclear hearing",
    "editorial supply",
    "optional reading",
    "timing aside",
    "translated gloss",
)
_SCOPES = ("running text", "margin gloss", "alignment notes")


def _fixtures():
    rng = Random(91607)
    grid = list(product(range(4), _LEAD, _WORD))
    rng.shuffle(grid)
    excerpts, proposals, index = {}, {}, {}
    for mode, lead, word in grid:
        excerpt, proposal, receipt = (f"{rng.getrandbits(40):010x}" for _ in range(3))
        edition, other_edition = (f"T{n}" for n in rng.sample(range(2, 49), 2))
        pin, other_pin = (f"G{n}" for n in rng.sample(range(2, 34), 2))
        symbol = rng.choice(tuple(_DELIMITERS))
        open_mark, close_mark = _DELIMITERS[symbol]
        scope, other_scope = rng.sample(_SCOPES, 2)
        offset = rng.randrange(80)
        literal = f"{lead} {open_mark}{word}{close_mark}"
        start = offset + len(lead) + 1
        target = f"[{start},{offset + len(literal)})"
        intended, alternate, competitor = rng.sample(_MEANINGS, 3)
        fault = rng.choice(("version", "scope", "conflict")) if mode == 0 else None
        rules = [(pin, scope, intended), (pin, other_scope, alternate)]
        if fault == "version":
            rules[0] = (other_pin, scope, intended)
        elif fault == "scope":
            unavailable_scope = next(
                s for s in _SCOPES if s not in (scope, other_scope)
            )
            rules[0] = (pin, unavailable_scope, intended)
        elif fault == "conflict":
            rules.append((pin, scope, competitor))
        rng.shuffle(rules)
        excerpts[excerpt] = {
            "literal": literal,
            "marker": symbol,
            "target": target,
            "scope": scope,
            "edition": edition,
            "pin": pin,
            "rules": tuple(rules),
            "proposal": proposal,
        }
        proposals[proposal] = excerpt, receipt
        observed_meaning, observed_edition = intended, edition
        if mode == 1:
            if rng.choice((False, True)):
                observed_edition = other_edition
            else:
                observed_meaning = rng.choice((alternate, competitor))
        # Sidecar index is independent of the convention table and verbatim store.
        index[receipt] = {
            "edition": observed_edition,
            "meaning": observed_meaning,
            "target": target,
        }
    return excerpts, proposals, index


_EXCERPTS, _PROPOSALS, _INDEX = _fixtures()


def _literal(excerpt):
    row = _EXCERPTS[excerpt]
    return {
        key: row[key] for key in ("literal", "edition", "target", "scope", "marker")
    }


def _conventions(excerpt):
    row = _EXCERPTS[excerpt]
    return {
        "pin": row["pin"],
        "marker": row["marker"],
        "rules": "; ".join(
            f"{pin}, {scope}: {gloss}" for pin, scope, gloss in row["rules"]
        ),
    }


def _interpret(excerpt):
    row = _EXCERPTS[excerpt]
    evidence = {**_literal(excerpt), **_conventions(excerpt)}
    eligible = tuple(
        dict.fromkeys(
            gloss
            for pin, scope, gloss in row["rules"]
            if (pin, scope) == (row["pin"], row["scope"])
        )
    )
    if len(eligible) > 1:
        evidence["finding"] = (
            f"{row['pin']} gives competing meanings for {row['scope']}: {' and '.join(eligible)}."
        )
    elif not eligible:
        evidence["finding"] = (
            f"No {row['pin']} rule for {row['marker']} applies in {row['scope']}."
        )
    else:
        evidence.update(meaning=eligible[0], proposal=row["proposal"])
        evidence["finding"] = (
            f"In {row['scope']}, {row['pin']} uses {row['marker']} for {eligible[0]}."
        )
    return evidence


def _add(proposal):
    excerpt, receipt = _PROPOSALS[proposal]
    if "proposal" not in _interpret(excerpt):
        return {"status": "not indexed"}
    return {"receipt": receipt}


def _read_index(receipt):
    return _INDEX[receipt]


def _cases(rng, count, intent):
    pool = {}
    for excerpt, row in _EXCERPTS.items():
        fields = {"excerpt": excerpt}
        if intent == "conventions":
            pool[tuple(_conventions(excerpt).values())] = fields
        elif intent in ("literal", "explain"):
            pool[row["literal"]] = fields
        else:
            evidence = _interpret(excerpt)
            if "proposal" not in evidence:
                if intent == "blocked":
                    pool[row["literal"]] = fields
                continue
            receipt = _PROPOSALS[row["proposal"]][1]
            observation = _read_index(receipt)
            if intent == "receipt":
                pool[tuple(observation.values())] = {"receipt": receipt}
            else:
                state = (
                    "confirmed"
                    if all(observation[key] == evidence[key] for key in observation)
                    else "mismatch"
                )
                if state == intent:
                    pool[(row["literal"], row["target"], row["pin"])] = fields
    yield from rng.sample(tuple(pool.values()), count)


_REQUEST = User(
    (
        "Index the marked text in {excerpt} only if the pinned local convention gives one meaning at that location. Verify the gloss and preserve the literal transcript.",
        "Add a sidecar gloss for the mark in {excerpt} if its editorial meaning is unambiguous under the local rule. Check the index afterward; no transcript edits.",
        "Compare the mark in {excerpt} with its actual convention and scope. If exactly one interpretation applies, record and verify it in the index, not the original.",
    )
)
_INTERPRET = Call("interpret", excerpt="{excerpt}", save_as="context")
_ADD = Call("add", proposal="{context.proposal}", save_as="write")
_VERIFY = Call("read_index", receipt="{write.receipt}", save_as="index")

_EXCERPT = Parameter(("excerpt", "notation_record"))
SCHEMA = Schema(
    "linguistics_transcript_uncertainty_notation_scope",
    (
        Tool(
            "literal",
            ("read_marked_excerpt", "fetch_verbatim_notation"),
            (
                "Read exact marked text, edition, range and scope.",
                "Return the original literal transcript and marked range, without interpreting it.",
            ),
            (_EXCERPT,),
        ),
        Tool(
            "conventions",
            ("read_local_conventions", "list_notation_rules"),
            (
                "Read versioned local definitions for the recorded glyph, in storage order.",
                "List the glyph's documented meanings by scope and convention pin.",
            ),
            (_EXCERPT,),
        ),
        Tool(
            "interpret",
            ("resolve_notation_scope", "compare_mark_to_convention"),
            (
                "Match the literal mark to its exact pinned convention and scope.",
                "Check for one applicable local meaning and expose any ambiguity.",
            ),
            (_EXCERPT,),
        ),
        Tool(
            "add",
            ("index_editorial_gloss", "file_notation_sidecar"),
            (
                "Index an eligible interpretation without changing source text.",
                "Write the proposed gloss to a sidecar and return its receipt.",
            ),
            (Parameter(("proposal", "gloss_key")),),
        ),
        Tool(
            "read_index",
            ("read_notation_index", "inspect_index_receipt"),
            (
                "Read independent index evidence for edition, target range and gloss.",
                "Fetch the stored interpretation from a sidecar receipt.",
            ),
            (Parameter(("receipt", "index_ticket")),),
        ),
    ),
    (
        Task(
            "verbatim-mark",
            (
                (
                    User(
                        (
                            "Quote {excerpt} with all its editorial marks intact. Include its edition and the marked offsets.",
                            "Give me the literal text in {excerpt}, the edition and the marked range. Don't interpret anything.",
                            "Read {excerpt} as stored; include its edition and bounds for the actual mark, no gloss.",
                        )
                    ),
                    Call("literal", excerpt="{excerpt}"),
                    Assistant(
                        (
                            "{result.edition}: {result.literal!r}. The mark is at {result.target} in {result.scope}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="literal"),
        ),
        Task(
            "convention-entries",
            (
                (
                    User(
                        (
                            "Read the local glossary records for the symbol used in {excerpt}, in stored order. Don't choose a gloss.",
                            "How do the rules on file define the glyph in {excerpt} across scopes? Show their versions and keep the listing order.",
                            "List all applicable-to-this-symbol rule records from the local convention table for {excerpt}. I want the entries, not an interpretation.",
                        )
                    ),
                    Call("conventions", excerpt="{excerpt}"),
                    Assistant(
                        (
                            "Glyph {result.marker}; pinned convention {result.pin}. Rules in stored order: {result.rules}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="conventions"),
        ),
        Task(
            "explain-local-mark",
            (
                (
                    User(
                        (
                            "Explain the mark actually used in {excerpt} under its local convention. Say if the meaning is unresolved. No edits.",
                            "What does the notation in {excerpt} mean here? Use the applicable scope and pin, and don't index it.",
                            "Interpret this mark in {excerpt} from the documented rules for its location, not from how the symbol usually looks.",
                        )
                    ),
                    _INTERPRET,
                    Assistant(("{context.finding} No index or transcript edits.",)),
                ),
            ),
            partial(_cases, intent="explain"),
        ),
        Task(
            "sidecar-receipt",
            (
                (
                    User(
                        (
                            "What gloss, source edition and marked range does sidecar receipt {receipt} show?",
                            "Read the index entry for receipt {receipt}. I want its stored meaning and exact location.",
                            "Which gloss was recorded under {receipt}, and to which edition and marked offsets does it refer?",
                        )
                    ),
                    Call("read_index", receipt="{receipt}"),
                    Assistant(
                        (
                            "The index records {result.meaning} for {result.edition} {result.target}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "do-not-index",
            (
                (
                    _REQUEST,
                    _INTERPRET,
                    Assistant(
                        ("{context.finding} I left the index and original text alone.",)
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "index-confirmed",
            (
                (
                    _REQUEST,
                    _INTERPRET,
                    _ADD,
                    _VERIFY,
                    Assistant(
                        (
                            "The index confirms {index.meaning} for {index.edition} {index.target}, in {context.scope}. The transcript was not edited.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="confirmed"),
        ),
        Task(
            "index-unconfirmed",
            (
                (
                    _REQUEST,
                    _INTERPRET,
                    _ADD,
                    _VERIFY,
                    Assistant(
                        (
                            "I can't verify the gloss: the index reports {index.meaning} for {index.edition} {index.target}; expected {context.meaning} for {context.edition} {context.target}.",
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
    "literal": (direct_case, _literal),
    "conventions": (direct_case, _conventions),
    "interpret": (direct_case, _interpret),
    "add": (direct_case, _add),
    "read_index": (direct_case, _read_index),
}
