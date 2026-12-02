"""Interpret exhibit terms in a qualified local glossary, never as object identities."""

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


GLOSSARIES = ("Alder", "Beech", "Cedar", "Elm", "Hazel", "Holly", "Larch", "Yew")
EDITIONS = ("1931", "1948", "1966", "1982", "1997")
SENSES = {
    "basket": ("two-by-two interlace", "handled motif", "loose test weave"),
    "diamond": ("closed lozenge", "four-point repeat", "diagonal join"),
    "ladder": ("paired horizontal bars", "stepped border", "open strip"),
    "pebble": ("raised dot", "short oval repeat", "small rounded motif"),
    "ribbon": ("narrow stripe", "folded motif", "paired band"),
    "ridge": ("raised rib", "corded edge", "alternating narrow stripe"),
    "shell": ("scalloped edge", "fan motif", "curving repeat"),
    "willow": ("drooping sprig", "paired leaves", "thin branch border"),
    "arrowhead": (
        "paired diagonals meeting at a point",
        "repeating chevron",
        "single directional motif",
    ),
    "braid": ("three-strand band", "plaited selvedge", "interlaced diagonal stripe"),
    "checker": ("alternating squares", "offset block repeat", "two-tone grid"),
    "comb": ("row of short teeth", "striped end border", "toothed lozenge"),
    "cross": ("four equal arms", "crossed diagonals", "intersecting bands"),
    "feather": (
        "slanted bars on a stem",
        "tapered leaf repeat",
        "alternating fine diagonals",
    ),
    "fern": ("opposed fronds", "staggered sprigs", "branching border"),
    "flame": ("tapered tongue", "stepped zigzag", "pointed oval"),
    "honeycomb": ("recessed cells", "hexagonal repeat", "raised cell borders"),
    "knot": ("looped crossing motif", "two interlocked rings", "small tie-off sample"),
    "lattice": ("crossed diagonals", "open square grid", "overlapping diamonds"),
    "pinwheel": ("four bent spokes", "rotating block repeat", "quartered square"),
    "rosette": ("six-petal motif", "ring of raised dots", "radial leaf cluster"),
    "seed": ("isolated raised fleck", "small pointed oval", "staggered dots"),
    "wave": ("curved stripe", "alternating stepped line", "repeating scallop"),
    "window": ("outlined square", "framed open mesh", "empty panel in a repeat"),
    "zigzag": ("joined diagonals", "stepped stripe", "alternating pointed teeth"),
}


def _fixtures():
    rng = Random(25731)
    ref_count = len(GLOSSARIES) * len(SENSES) * (2 * len(EDITIONS) + 2)
    refs = iter(rng.sample(range(1000, 9999), ref_count))
    entries, printings, labels, uses = {}, {}, {}, {}
    for glossary, term in product(GLOSSARIES, SENSES):
        senses = SENSES[term]
        for index, edition in enumerate(EDITIONS):
            if index == 0 or rng.randrange(3) == 0:
                sense = rng.choice((*senses, *senses, None))
            key = (glossary, edition, term)
            card = f"L{next(refs)}"
            proof = f"P{next(refs)}"
            entries[key] = (sense, proof)
            # The printed appendix was transcribed independently of the glossary.
            printed = sense if rng.randrange(3) else rng.choice((*senses, None))
            printings[proof] = (key, printed)
            labels[card] = key
        uses[glossary, term] = tuple(
            f"A{next(refs)}" for _ in range(rng.choice((0, 1, 2, 2)))
        )
    return entries, printings, labels, uses


ENTRIES, PRINTINGS, LABELS, USES = _fixtures()


def _meaning(sense):
    return sense or "no definition recorded"


def _definition(glossary, edition, term):
    sense, proof = ENTRIES[glossary, edition, term]
    return {"meaning": _meaning(sense), "proof": proof}


def _editions(glossary, term):
    versions = [
        edition
        for edition in EDITIONS
        if ENTRIES[glossary, edition, term][0] is not None
    ]
    return {"editions": ", ".join(versions) or "none"}


def _label(card):
    glossary, edition, term = LABELS[card]
    return {"glossary": glossary, "edition": edition, "term": term}


def _same_word(glossary, term):
    return {"accessions": ", ".join(sorted(USES[glossary, term])) or "none"}


def _printing(proof):
    key, printed = PRINTINGS[proof]
    listed, _ = ENTRIES[key]
    if printed is None:
        return {"check": "The printed appendix has no definition to corroborate this."}
    relation = "agrees with" if printed == listed else "differs from"
    return {
        "check": f"The printed appendix says {printed}; it {relation} the glossary."
    }


def _cases(rng, count):
    for card in rng.sample(tuple(LABELS), count):
        glossary, edition, term = LABELS[card]
        yield {"card": card, "glossary": glossary, "edition": edition, "term": term}


def _word_cases(rng, count):
    for glossary, term in rng.sample(tuple(USES), count):
        yield {"glossary": glossary, "term": term}


def _task(task_id, prompts, reply, *calls, cases=_cases):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), cases)


GLOSSARY = Parameter(("glossary", "local_lexicon"))
EDITION = Parameter(("edition", "glossary_version"))
TERM = Parameter(("term", "pattern_word"))
LOOKUP = Call("definition", glossary="{glossary}", edition="{edition}", term="{term}")
SCHEMA = Schema(
    id="loom_exhibit_sample_pattern_name_local_vocabulary",
    tools=(
        Tool(
            "definition",
            ("read_qualified_pattern_term", "lookup_glossary_sense"),
            (
                "Read a term's definition in the exact local glossary edition.",
                "Resolve one edition-specific sense and return its print reference.",
            ),
            (GLOSSARY, EDITION, TERM),
        ),
        Tool(
            "editions",
            ("list_term_editions", "find_glossary_versions"),
            (
                "List local editions that define the term without choosing one.",
                "Find candidate versions when a word is unqualified.",
            ),
            (GLOSSARY, TERM),
        ),
        Tool(
            "label",
            ("read_sample_term_label", "get_card_glossary_citation"),
            (
                "Read a card's recorded term and glossary citation.",
                "Find the edition and word actually cited by a label.",
            ),
            (Parameter(("card", "label_card")),),
        ),
        Tool(
            "uses",
            ("list_objects_labelled_with_term", "find_accessions_by_pattern_word"),
            (
                "List exhibit accessions indexed under the same label word, without merging them.",
                "Search the object-label index for this local spelling, not the glossary definition.",
            ),
            (GLOSSARY, TERM),
        ),
        Tool(
            "printing",
            ("compare_printed_glossary", "verify_appendix_wording"),
            (
                "Use the print reference to compare the glossary with the independent appendix.",
                "Check the cited definition against separately transcribed print.",
            ),
            (Parameter(("proof", "print_ref")),),
        ),
    ),
    tasks=(
        _task(
            "qualified",
            (
                "What does '{term}' mean in the {edition} edition of {glossary}?",
                "Use {glossary}, version {edition}, for '{term}'; no fallback to another edition.",
                "Look up '{term}' under {glossary} {edition}, not a general weaving definition.",
            ),
            "{glossary} {edition}, '{term}': {result.meaning}.",
            LOOKUP,
        ),
        _task(
            "verify",
            (
                "Read '{term}' in {glossary} {edition} and compare it with the printed appendix.",
                "Does the independent appendix back up the {edition} {glossary} definition of '{term}'?",
                "Resolve '{term}' in {glossary} edition {edition}, then check the linked print wording.",
            ),
            "Glossary: {result.meaning}. {check.check}",
            LOOKUP,
            Call("printing", save_as="check", proof="{result.proof}"),
        ),
        _task(
            "unqualified",
            (
                "I only have '{term}' and the {glossary} glossary name. Which editions could define it? Don't relabel.",
                "Before anyone edits a label for '{term}', list its {glossary} editions; I don't have a version.",
                "Find candidate {glossary} editions for '{term}'. Leave the exhibit label alone.",
            ),
            "Editions with a definition: {result.editions}. No definition selected or label changed.",
            Call("editions", glossary="{glossary}", term="{term}"),
            cases=_word_cases,
        ),
        _task(
            "cited_label",
            (
                "Read {card}'s label and interpret its word using the exact edition it cites.",
                "Follow the vocabulary citation on {card}; what does that edition say the word means?",
                "For card {card}, recover the term and then look it up in its cited glossary version.",
            ),
            "The label cites {label.glossary} {label.edition}. Entry for '{label.term}': {result.meaning}.",
            Call("label", save_as="label", card="{card}"),
            Call(
                "definition",
                glossary="{label.glossary}",
                edition="{label.edition}",
                term="{label.term}",
            ),
        ),
        _task(
            "same_word",
            (
                "List the distinct objects indexed as '{term}' under {glossary}. Don't merge them.",
                "Which {glossary} exhibit objects are labelled '{term}'? Shared spelling isn't shared identity.",
                "Find the exhibit labels using '{term}' under {glossary}; I want accession IDs, not a definition.",
            ),
            "Matching accessions: {result.accessions}. The shared term does not establish identity.",
            Call("uses", glossary="{glossary}", term="{term}"),
            cases=_word_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "definition": (direct_case, _definition),
    "editions": (direct_case, _editions),
    "label": (direct_case, _label),
    "uses": (direct_case, _same_word),
    "printing": (direct_case, _printing),
}
