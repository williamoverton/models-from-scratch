"""Route a confirmed font-coverage gap without changing approved subtitle text."""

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

TEXTS = (
    ("Voyage à pied", "à"),
    ("Où est la lune ?", "ù"),
    ("Un cœur en papier", "œ"),
    ("El señor de cartón", "ñ"),
    ("Łódka i wiatr", "Ł"),
    ("På vej hjem", "å"),
    ("Mavi kuş burada", "ş"),
    ("Regresar a café", "é"),
)
FAMILIES = ("Alder", "Bunting", "Canopy", "Dovetail", "Elm")
OUTCOMES = ("gap", "covered", "unapproved", "clean", "wrong_position")


def _fixtures():
    rng = Random(74393)
    sources, captures, coverage, tickets = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for i in range(256 * len(OUTCOMES)):
        outcome = OUTCOMES[i % len(OUTCOMES)]
        proof = f"proof-{rng.getrandbits(44):011x}"
        font = f"{rng.choice(FAMILIES)}-{rng.getrandbits(44):011x}"
        ids = tuple(str(value) for value in rng.sample(range(10, 100), 2))
        source_rows, proof_rows = {}, {}
        manifest = {f"U+{ord(glyph):04X}" for _, glyph in TEXTS}
        for j, (cue, (text, glyph)) in enumerate(zip(ids, rng.sample(TEXTS, 2))):
            speaker = rng.choice(
                ("", "Ana", "Ivo", "Jonah", "Lina", "Mara", "Nico", "Rosa", "Tomas")
            )
            if speaker:
                text = f"{speaker}: {text}"
            position = text.index(glyph) + 1
            codepoint = f"U+{ord(glyph):04X}"
            status = "draft" if j == 0 and outcome == "unapproved" else "approved"
            source_rows[cue] = {
                "text": text,
                "pos": position,
                "cp": codepoint,
                "status": status,
            }
            observed = (
                glyph
                if j == 0 and outcome == "clean"
                else rng.choice(("tofu", "blank"))
            )
            observed_position = (
                position + 1 if j == 0 and outcome == "wrong_position" else position
            )
            proof_rows[cue] = {"pos": observed_position, "seen": observed, "font": font}
            if (j == 0 and outcome in ("gap", "unapproved", "wrong_position")) or (
                j == 1 and rng.randrange(2)
            ):
                manifest.remove(codepoint)
            tickets[proof, cue] = f"handoff-{rng.getrandbits(36):09x}"
        sources[proof], captures[proof], coverage[font] = (
            source_rows,
            proof_rows,
            frozenset(manifest),
        )
        pools[outcome].append((proof, ids[0], font, source_rows[ids[0]]["cp"]))
    return sources, captures, coverage, tickets, pools


SOURCES, CAPTURES, COVERAGE, TICKETS, POOLS = _fixtures()


def _source(proof, cue):
    return SOURCES[proof][cue]


def _capture(proof, cue):
    return CAPTURES[proof][cue]


def _coverage(font, codepoint):
    return {"coverage": "present" if codepoint in COVERAGE[font] else "absent"}


def _handoff(proof, cue, font, codepoint):
    source, capture = _source(proof, cue), _capture(proof, cue)
    if (
        source["status"] != "approved"
        or source["cp"] != codepoint
        or source["pos"] != capture["pos"]
        or capture["font"] != font
        or capture["seen"] not in ("tofu", "blank")
        or codepoint in COVERAGE[font]
    ):
        return {"status": "not filed"}
    return {"ticket": TICKETS[proof, cue]}


def _cues(proof):
    return {"cues": ", ".join(CAPTURES[proof])}


def _cases(rng, count, *, outcome=None):
    pool = (
        POOLS[outcome]
        if outcome
        else tuple(row for group in POOLS.values() for row in group)
    )
    for proof, cue, font, codepoint in rng.sample(pool, count):
        yield {"proof": proof, "cue": cue, "font": font, "cp": codepoint}


TRIAGE = User(
    (
        "Check {proof} cue {cue}. File a font handoff only if approved text shows a glyph missing from both the proof and its exact font build. Never edit source.",
        "For {proof} cue {cue}, triage the display glyph. File only a confirmed coverage gap against approved copy; leave the text alone.",
        "Send a font-coverage handoff for {proof} cue {cue} only if the approved source, capture, and font inventory confirm it. Keep the cue text as is.",
    )
)
FINDINGS = {
    "unapproved": "Cue {cue} is still a draft. I didn't file a font handoff or edit the text.",
    "clean": "The proof shows “{capture.seen}” at source position {source.pos}. No missing-glyph handoff or text edit.",
    "wrong_position": "The proof flags position {capture.pos}, not the source's checked position {source.pos}. I didn't file a handoff or edit text.",
    "covered": "Position {source.pos} displays as {capture.seen}, but {capture.font} covers {source.cp}. Investigate rendering; no coverage handoff or text edit.",
    "gap": "Filed {result.ticket}: {source.cp} is missing from {capture.font} and appears as {capture.seen} in the proof. Source text was not edited.",
}


def _triage(outcome):
    steps = (TRIAGE, Call("source", proof="{proof}", cue="{cue}", save_as="source"))
    if outcome != "unapproved":
        steps += (Call("capture", proof="{proof}", cue="{cue}", save_as="capture"),)
    if outcome in ("gap", "covered"):
        steps += (
            Call(
                "coverage",
                font="{capture.font}",
                codepoint="{source.cp}",
                save_as="coverage",
            ),
        )
    if outcome == "gap":
        steps += (
            Call(
                "handoff",
                proof="{proof}",
                cue="{cue}",
                font="{capture.font}",
                codepoint="{source.cp}",
            ),
        )
    return Task(
        outcome,
        ((*steps, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply, **args):
    return Task(
        tool, ((User(prompts), Call(tool, **args), Assistant((reply,))),), _cases
    )


PROOF = Parameter(("proof", "proof_ref"))
CUE = Parameter(("cue", "subtitle_id"))
FONT = Parameter(("font", "font_build"))
CODEPOINT = Parameter(("codepoint", "unicode_scalar"))

SCHEMA = Schema(
    id="puppet_subtitle_proof_missing_glyph_handoff",
    tools=(
        Tool(
            "source",
            ("read_subtitle_source", "cue_approval_text"),
            (
                "Read cue copy, approval, and checked character.",
                "Get source text and exact glyph position.",
            ),
            (PROOF, CUE),
        ),
        Tool(
            "capture",
            ("read_proof_glyph", "captured_character"),
            (
                "Read observed glyph, position, and actual font build.",
                "Inspect proof rendering, not source text.",
            ),
            (PROOF, CUE),
        ),
        Tool(
            "coverage",
            ("check_font_coverage", "font_build_cmap"),
            (
                "Check a code point in an exact font build.",
                "Read installed font glyph coverage by scalar.",
            ),
            (FONT, CODEPOINT),
        ),
        Tool(
            "handoff",
            ("file_font_gap", "record_glyph_handoff"),
            (
                "File a confirmed coverage issue, never edit subtitles.",
                "Record a proof-linked missing-font-glyph handoff.",
            ),
            (PROOF, CUE, FONT, CODEPOINT),
        ),
        Tool(
            "cues",
            ("list_proof_glyph_cues", "glyph_check_index"),
            (
                "List cues with glyph observations in a proof.",
                "Find captured cue IDs for glyph checks.",
            ),
            (PROOF,),
        ),
    ),
    tasks=(
        *(_triage(outcome) for outcome in OUTCOMES),
        _lookup(
            "source",
            (
                "Read the copy and approval state for {proof} cue {cue}; don't inspect the render.",
                "For {proof} / {cue}, give me the source string and its review status.",
                "What is the actual source wording for cue {cue} on {proof}, and has it been approved?",
            ),
            "Cue {cue}: “{result.text}” ({result.status}).",
            proof="{proof}",
            cue="{cue}",
        ),
        _lookup(
            "capture",
            (
                "In {proof}, what did cue {cue} actually show and which font build drew it?",
                "Read the captured glyph and actual face for {proof} / {cue}; no handoff.",
                "Show the glyph observation for cue {cue} in proof {proof}, not the approved wording.",
            ),
            "At position {result.pos}: {result.seen}, using {result.font}.",
            proof="{proof}",
            cue="{cue}",
        ),
        _lookup(
            "coverage",
            (
                "Does font build {font} cover {cp}? No proof or source edits.",
                "Look up just {cp} in the exact {font} glyph table.",
                "In the installed build {font}, is there a glyph for {cp}?",
            ),
            "{cp} is {result.coverage} in {font}.",
            font="{font}",
            codepoint="{cp}",
        ),
        _lookup(
            "cues",
            (
                "Please deal with the missing glyph in {proof}; I don't know which cue. What cues have observations?",
                "List the captured cue IDs in {proof} so I can specify where the glyph looked wrong.",
                "Before filing anything about {proof}, tell me which cue IDs have a glyph check.",
            ),
            "Observed cues: {result.cues}. Which cue should I investigate? Nothing was filed.",
            proof="{proof}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "source": (direct_case, _source),
    "capture": (direct_case, _capture),
    "coverage": (direct_case, _coverage),
    "handoff": (direct_case, _handoff),
    "cues": (direct_case, _cues),
}
