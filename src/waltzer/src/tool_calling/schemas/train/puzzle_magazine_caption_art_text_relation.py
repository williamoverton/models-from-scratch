"""Distinguish text drawn into a toy puzzle from copy set outside the art."""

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


def _archive():
    rng = Random(7619)
    layouts, artwork, captions, handoffs = {}, {}, {}, {}
    modifiers = (
        "Amber",
        "Blue",
        "Brass",
        "Copper",
        "Crimson",
        "Golden",
        "Green",
        "Ivory",
        "Painted",
        "Purple",
        "Silver",
        "Scarlet",
        "White",
        "Wooden",
    )
    objects = (
        "Anchor",
        "Arrow",
        "Bell",
        "Bridge",
        "Button",
        "Crown",
        "Flag",
        "Gate",
        "Key",
        "Kite",
        "Ladder",
        "Lantern",
        "Lock",
        "Ring",
        "Star",
        "Wheel",
    )
    phrases = [f"{modifier} {obj}" for modifier in modifiers for obj in objects]
    phrases.extend(
        (
            "Find the Loop",
            "Follow the Dots",
            "Around Again",
            "Take the Shortcut",
            "Which Way Home?",
            "Find the Twins",
            "Spot the Swap",
            "Count the Corners",
        )
    )
    count = 192
    wordings = rng.sample(phrases, count)
    ids = (rng.sample(range(100, 999), count) for _ in range(3))
    for index, (proof, art, strip, text) in enumerate(zip(*ids, wordings)):
        proof, art, strip = f"G{proof}", f"I{art}", f"C{strip}"
        state = ("same", "different", "art missing", "caption missing")[index % 4]
        if index == count - 1:
            state = "both missing"
        exterior = text
        if state == "different":
            while exterior == text:
                exterior = rng.choice(phrases)
        layouts[proof] = (art, strip)
        artwork[art] = None if state in ("art missing", "both missing") else text
        captions[strip] = (
            None if state in ("caption missing", "both missing") else exterior
        )
        handoffs[proof] = rng.choice(
            ("illustration desk", "page makeup", "production archive")
        )
    return layouts, artwork, captions, handoffs


LAYOUTS, ARTWORK, CAPTIONS, HANDOFFS = _archive()
COMPARISON_PROOFS = tuple(
    {
        (ARTWORK[art], CAPTIONS[strip]): proof
        for proof, (art, strip) in LAYOUTS.items()
    }.values()
)


def _layout(proof):
    art, strip = LAYOUTS[proof]
    return {"illustration": art, "caption_strip": strip}


def _reading(text):
    return "unavailable in source" if text is None else f"“{text}”"


def _art(art):
    return {"lettering": _reading(ARTWORK[art])}


def _caption(strip):
    return {"copy": _reading(CAPTIONS[strip])}


def _compare(art, strip):
    drawing, exterior = ARTWORK[art], CAPTIONS[strip]
    if drawing is None or exterior is None:
        relation = "Text equality is unknown."
    elif drawing == exterior:
        relation = "The words match, but the placements are separate."
    else:
        relation = "The words differ; keep the two roles separate."
    return {
        "inside": _reading(drawing),
        "outside": _reading(exterior),
        "relation": relation,
    }


def _handoff(proof):
    return {"owner": HANDOFFS[proof]}


def _cases(rng, count):
    for proof in rng.sample(COMPARISON_PROOFS, count):
        art, strip = LAYOUTS[proof]
        yield {"proof": proof, "art": art, "strip": strip}


PROOF = Parameter(("proof", "layout_proof"))
ART = Parameter(("art", "illustration_ref"))
STRIP = Parameter(("strip", "caption_strip"))
LAYOUT = Call("layout", proof="{proof}", save_as="page")

SCHEMA = Schema(
    id="puzzle_magazine_caption_art_text_relation",
    offer_all_tools=True,
    tools=(
        Tool(
            "layout",
            ("read_caption_placement", "lookup_puzzle_layout"),
            (
                "Find the marked illustration and exterior caption references on a proof.",
                "Read the layout map for art and below-art caption IDs.",
            ),
            (PROOF,),
        ),
        Tool(
            "art",
            ("read_inked_lettering", "inspect_art_words"),
            (
                "Transcribe lettering from the illustration source only.",
                "Read text embedded in the drawing, if retained.",
            ),
            (ART,),
        ),
        Tool(
            "caption",
            ("read_exterior_caption", "inspect_caption_strip"),
            (
                "Read copy set outside the artwork from the typesetter's strip.",
                "Retrieve exterior caption copy, not drawn labels.",
            ),
            (STRIP,),
        ),
        Tool(
            "compare",
            ("compare_art_and_caption", "audit_caption_roles"),
            (
                "Compare independent art lettering and caption strip readings; retain any available reading.",
                "Check if words in the art match the outer caption without merging their roles.",
            ),
            (ART, STRIP),
        ),
        Tool(
            "handoff",
            ("lookup_layout_owner", "find_proof_custodian"),
            (
                "Find the desk responsible for a layout proof, without changing it.",
                "Check the editorial handoff ledger for the proof owner.",
            ),
            (PROOF,),
        ),
    ),
    tasks=(
        Task(
            "compare-proof-roles",
            (
                (
                    User(
                        (
                            "On {proof}, compare the words drawn in the image with the caption outside it. Keep anything you can read if one source is missing.",
                            "Do the illustration lettering and the separate caption on {proof} say the same thing? Report both where available.",
                            "Check {proof} without treating the outside caption as part of the art. What does each source say, and do they match?",
                        )
                    ),
                    LAYOUT,
                    Call(
                        "compare",
                        art="{page.illustration}",
                        strip="{page.caption_strip}",
                    ),
                    Assistant(
                        (
                            "Inside the art: {result.inside}. Outside caption: {result.outside}. {result.relation}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "layout-references",
            (
                (
                    User(
                        (
                            "What source IDs does proof {proof} point to for the artwork and exterior caption? No transcription needed.",
                            "Give me the illustration and caption strip references on the {proof} layout map.",
                            "Which art file and caption strip are placed on proof {proof}? Just fetch their IDs.",
                        )
                    ),
                    LAYOUT,
                    Assistant(
                        (
                            "Illustration {page.illustration}; exterior caption strip {page.caption_strip}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "illustration-alone",
            (
                (
                    User(
                        (
                            "Read the words inked into illustration {art}, not the caption beside it.",
                            "What lettering, if any, can you recover from drawing {art} itself?",
                            "Transcribe the embedded text from art source {art} only.",
                        )
                    ),
                    Call("art", art="{art}"),
                    Assistant(("Inside the art: {result.lettering}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "caption-alone",
            (
                (
                    User(
                        (
                            "What is on exterior caption strip {strip}? Ignore any writing inside the drawing.",
                            "Read the typeset line outside the art from strip {strip} only.",
                            "Give me the copy on caption source {strip}, not the illustration's lettering.",
                        )
                    ),
                    Call("caption", strip="{strip}"),
                    Assistant(("Outside caption: {result.copy}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check-owner-before-edit",
            (
                (
                    User(
                        (
                            "The caption and art on {proof} might need separating. Who owns the proof? Don't edit or send anything.",
                            "Find the desk to ask about possible caption changes on {proof}. Stop before opening a correction.",
                            "Before deciding whether to move anything on {proof}, tell me which desk has the proof.",
                        )
                    ),
                    Call("handoff", proof="{proof}"),
                    Assistant(
                        (
                            "Contact the {result.owner} about this proof. No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "layout": (direct_case, _layout),
    "art": (direct_case, _art),
    "caption": (direct_case, _caption),
    "compare": (direct_case, _compare),
    "handoff": (direct_case, _handoff),
}
