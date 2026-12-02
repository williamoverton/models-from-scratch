"""Audit proposed normalization against an immutable anonymous source span."""

from functools import partial
from itertools import product
from random import Random
from unicodedata import normalize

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

_HEADS = (
    "amber",
    "birch",
    "cairn",
    "drift",
    "elm",
    "flint",
    "grove",
    "harbor",
    "iris",
    "jet",
    "kelp",
    "linen",
    "moss",
    "nettle",
    "opal",
    "pebble",
)
_TAILS = (
    "arch",
    "bank",
    "bend",
    "cave",
    "crest",
    "dock",
    "dune",
    "edge",
    "fen",
    "gate",
    "hill",
    "lane",
    "path",
    "ridge",
    "shore",
    "vale",
)
_RULES = {
    "N2": "compose canonically equivalent Unicode characters (NFC), preserve spacing, case and punctuation",
    "N5": "collapse ASCII spaces and lowercase, preserve punctuation",
    "N8": "collapse ASCII spaces and remove terminal punctuation, preserve case",
}


def _project(source, pin):
    if pin == "N2":
        return normalize("NFC", source)
    spaced = " ".join(piece for piece in source.split(" ") if piece)
    if pin == "N5":
        return spaced.lower()
    return spaced.rstrip(".,?!") if pin == "N8" else spaced


def _fixtures():
    rng = Random(50875)
    versions = tuple(_RULES)
    rows = list(product(range(4), _HEADS, _TAILS))
    rng.shuffle(rows)
    entries, candidates, observations = {}, {}, {}
    for outcome, head, tail in rows:
        clip, candidate, ticket, edition, generation = (
            f"{rng.getrandbits(40):010x}" for _ in range(5)
        )
        lead = rng.randint(0, 180)
        source = f"{head.title()}{' ' * rng.randint(2, 4)}{tail}{rng.choice('.,?!')}"
        pin = rng.choice(versions)
        if pin == "N2":
            speaker = rng.choice(
                ("Jose\u0301", "Noe\u0308l", "Franc\u0327ois", "A\u030asa")
            )
            source = f"{speaker}: {source}"
        scope = f"{lead}:{lead + len(source)}"
        expected = _project(source, pin)
        logged_pin, logged_scope, derived = pin, scope, expected
        if outcome == 0:
            issue = rng.choice(("pin", "span", "edit"))
            if issue == "pin":
                logged_pin = rng.choice((None, *[v for v in versions if v != pin]))
            elif issue == "span":
                logged_scope = f"{lead + 1}:{lead + len(source)}"
            else:
                derived = rng.choice((expected + " now", expected.split(" ")[0]))
        # The note register is a separate observation from the lineage ledger.
        observed_source = edition
        observed_generation = generation
        if outcome == 1:
            if rng.choice((False, True)):
                observed_source = f"{rng.getrandbits(40):010x}"
            else:
                observed_generation = f"{rng.getrandbits(40):010x}"
        entries[clip] = (
            scope,
            source,
            edition,
            pin,
            logged_pin,
            logged_scope,
            derived,
            generation,
            candidate,
        )
        candidates[candidate] = clip, ticket
        observations[ticket] = {
            "source_revision": observed_source,
            "run": observed_generation,
        }
    return entries, candidates, observations


_ENTRIES, _CANDIDATES, _OBSERVATIONS = _fixtures()


def _source(clip):
    scope, source, edition, *_ = _ENTRIES[clip]
    return {"range": scope, "text": source, "revision": edition}


def _preview(text, pin):
    return {"rule": _RULES[pin], "projection": _project(text, pin)}


def _lineage(clip):
    (
        scope,
        source,
        edition,
        pin,
        logged_pin,
        logged_scope,
        derived,
        generation,
        candidate,
    ) = _ENTRIES[clip]
    projected = _project(source, pin)
    if logged_pin != pin:
        recorded = logged_pin if logged_pin is not None else "missing"
        finding = f"The run's rule pin is {recorded}; this excerpt requires {pin}."
    elif logged_scope != scope:
        finding = f"The run cites {logged_scope}, not the exact source range {scope}."
    elif derived != projected:
        finding = f"The rule yields {projected!r}, not {derived!r}; the extra change is untracked."
    else:
        finding = f"The exact span and {pin} reproduce {derived!r}."
    result = {
        "source": f"[{scope}) {source!r}",
        "source_revision": edition,
        "pin": pin,
        "rule": _RULES[pin],
        "logged_pin": logged_pin,
        "logged_range": logged_scope,
        "derived": derived,
        "run": generation,
        "finding": finding,
    }
    if (logged_scope, logged_pin, derived) == (scope, pin, projected):
        result["candidate"] = candidate
    return result


def _record(candidate):
    clip, ticket = _CANDIDATES[candidate]
    if "candidate" not in _lineage(clip):
        return {"status": "not recorded"}
    return {"receipt": ticket}


def _readback(receipt):
    return _OBSERVATIONS[receipt]


def _cases(rng, count, intent):
    pool = {}
    for clip, (span, text, edition, pin, _, _, _, run, candidate) in _ENTRIES.items():
        if intent == "preview":
            pool[(text, pin)] = {"text": text, "pin": pin}
        elif intent in ("source", "reproduce"):
            pool[(text, span, pin)] = {"clip": clip}
        else:
            lineage = _lineage(clip)
            if "candidate" not in lineage:
                if intent == "blocked":
                    pool[text] = {"clip": clip}
                continue
            receipt = _CANDIDATES[candidate][1]
            observed = _readback(receipt)
            if intent == "receipt":
                pool[tuple(observed.values())] = {"receipt": receipt}
                continue
            state = (
                "verified"
                if (observed["source_revision"], observed["run"]) == (edition, run)
                else "disputed"
            )
            if intent == state:
                pool[(text, span, pin)] = {"clip": clip}
    yield from rng.sample(tuple(pool.values()), count)


_AUTHORIZE = User(
    (
        "For {clip}, record a lineage sign-off only if the exact source span and pinned rule account for the derived text. Verify it; never replace the source.",
        "Can you sign off the normalization for {clip} if it is fully reproducible from the pinned source and rule? Check the note register and preserve the original.",
        "Review {clip}'s normalization. Add a sign-off only when the recorded span, rule and output agree, then verify it. No source edits.",
    )
)
_LINEAGE = Call("lineage", clip="{clip}", save_as="trail")
_SIGN = Call("record", candidate="{trail.candidate}", save_as="write")
_PROOF = Call("readback", receipt="{write.receipt}", save_as="proof")

_CLIP = Parameter(("clip", "excerpt_id"))
SCHEMA = Schema(
    "linguistics_transcript_normalization_lineage",
    (
        Tool(
            "lineage",
            ("inspect_normalization_lineage", "read_derivation_trail"),
            (
                "Compare exact source, pinned rule and derived text in the lineage ledger.",
                "Read span provenance and reproduce the recorded normalization.",
            ),
            (_CLIP,),
        ),
        Tool(
            "source",
            ("read_verbatim_source", "fetch_source_excerpt"),
            (
                "Read exact anonymous source text, revision and codepoint offsets.",
                "Return the unnormalized source literal and its half-open range.",
            ),
            (_CLIP,),
        ),
        Tool(
            "preview",
            ("preview_pinned_normalization", "simulate_text_rule"),
            (
                "Apply the named immutable rule pin to literal text without saving.",
                "Get a hypothetical normalization of the supplied text under one rule version.",
            ),
            (Parameter(("text", "source_literal")), Parameter(("pin", "rule_version"))),
        ),
        Tool(
            "record",
            ("file_lineage_signoff", "sign_verified_derivation"),
            (
                "Record a sign-off using a reproducible lineage candidate. Never edits source.",
                "Insert a QA note for an eligible lineage candidate; return an audit receipt.",
            ),
            (Parameter(("candidate", "lineage_key")),),
        ),
        Tool(
            "readback",
            ("read_lineage_note", "verify_signoff_register"),
            (
                "Read the observed source revision and derivation run from a note receipt.",
                "Look up independent sign-off register evidence by receipt.",
            ),
            (Parameter(("receipt", "note_token")),),
        ),
    ),
    (
        Task(
            "exact-source",
            (
                (
                    User(
                        (
                            "What is the verbatim anonymous excerpt for {clip}? Include revision and character bounds.",
                            "Give me the original text of {clip} with its exact stored range and source revision.",
                            "Read {clip} before any normalization. I need the literal text, location, and revision.",
                        )
                    ),
                    Call("source", clip="{clip}"),
                    Assistant(
                        (
                            "Revision {result.revision}, range {result.range} (end exclusive): {result.text!r}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="source"),
        ),
        Task(
            "hypothetical-rule",
            (
                (
                    User(
                        (
                            "What would rule {pin} do to {text!r}? This is just a dry run.",
                            "Apply pinned rule {pin} hypothetically to {text!r}; show the result without saving.",
                            "Preview {text!r} under version {pin}. Leave all source files and notes alone.",
                        )
                    ),
                    Call("preview", text="{text}", pin="{pin}"),
                    Assistant(
                        ("{pin}: {result.rule}. The preview is {result.projection!r}.",)
                    ),
                ),
            ),
            partial(_cases, intent="preview"),
        ),
        Task(
            "reproduce-lineage",
            (
                (
                    User(
                        (
                            "Try to reproduce the derived text for {clip} from its pinned source and rule. Report any discrepancy, but don't sign off.",
                            "Does the transformation in {clip} follow from the recorded rule and exact source? I only need a provenance diagnosis.",
                            "Check the record for {clip} and tell me what's accounted for by the normalization rule. Don't write anything.",
                        )
                    ),
                    _LINEAGE,
                    Assistant(("{trail.finding} No source or register edits.",)),
                ),
            ),
            partial(_cases, intent="reproduce"),
        ),
        Task(
            "read-note-receipt",
            (
                (
                    User(
                        (
                            "What source revision and derivation run are stored under note receipt {receipt}?",
                            "Read the sign-off register entry for {receipt}; report the stored source revision and run only.",
                            "Look up note receipt {receipt} and give me the two recorded references, without signing off again.",
                        )
                    ),
                    Call("readback", receipt="{receipt}"),
                    Assistant(
                        (
                            "The register records source revision {result.source_revision} and run {result.run}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "lineage-blocked",
            (
                (
                    _AUTHORIZE,
                    _LINEAGE,
                    Assistant(
                        ("{trail.finding} I didn't add a sign-off or edit the source.",)
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "lineage-verified",
            (
                (
                    _AUTHORIZE,
                    _LINEAGE,
                    _SIGN,
                    _PROOF,
                    Assistant(
                        (
                            "{trail.finding} The note register confirms run {proof.run} against the unchanged source revision {proof.source_revision}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "lineage-disputed",
            (
                (
                    _AUTHORIZE,
                    _LINEAGE,
                    _SIGN,
                    _PROOF,
                    Assistant(
                        (
                            "{trail.finding} I can't verify the sign-off: the register shows run {proof.run} at source revision {proof.source_revision}, expected {trail.run} at {trail.source_revision}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="disputed"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "lineage": (direct_case, _lineage),
    "source": (direct_case, _source),
    "preview": (direct_case, _preview),
    "record": (direct_case, _record),
    "readback": (direct_case, _readback),
}
