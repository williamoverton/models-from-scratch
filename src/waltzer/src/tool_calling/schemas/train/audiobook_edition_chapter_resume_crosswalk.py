"""Locate an exact passage across audiobook editions without moving a bookmark."""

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

ANCHORS = (
    "The lantern stayed lit",
    "No bells rang at noon",
    "She folded the blue map",
    "The frost reached the gate",
    "His coat smelled of pine",
    "The ferry turned east",
    "Rain filled the basin",
    "They left the key inside",
)
NARRATORS = ("Nia Bell", "Sam Chen", "Jules King", "Ada Cruz", "Ivo Reed")


def _fixtures():
    rng = Random(17621)
    files = {}
    for i in range(720):
        ref = f"{rng.getrandbits(44):011x}"
        source, target = rng.sample(
            ("linen", "heather", "pine", "slate", "amber", "brook"), 2
        )
        chapter = rng.randrange(2, 9)
        part_a, part_b = rng.sample(range(1, 11), 2)
        anchor, adjacent = rng.sample(ANCHORS, 2)
        split = rng.choice((False, True))
        first = f"ch {part_a}B" if split else f"ch {part_a}"
        second = f"ch {part_a}A" if split else f"ch {part_b}"
        lo = rng.randrange(25, 250)
        hi = lo + rng.randrange(3, 36) if rng.choice((True, False)) else lo
        hits = [] if i % 4 == 0 else [(first, lo, hi)]
        if i % 4 == 1:
            p = rng.randrange(30, 200)
            hits.append((second, p, p + rng.choice((0, 12, 19))))
        index = {anchor: hits, adjacent: [(second, 4, 4)]}
        files[ref] = (
            source,
            target,
            chapter,
            rng.randrange(60, 620),
            anchor,
            adjacent,
            first,
            second,
            index,
            rng.choice(NARRATORS),
            rng.choice(NARRATORS),
        )
    return files


FILES = _fixtures()


def _bookmark(ref):
    source, _, chapter, sec, anchor, _, _, _, _, _, _ = FILES[ref]
    return {"source": f"{source}, ch {chapter} at {sec}s", "anchor": anchor}


def _locations(hits):
    return "; ".join(
        f"{ch} at {lo}s" if lo == hi else f"{ch} at {lo}–{hi}s" for ch, lo, hi in hits
    )


def _search(ref, edition, anchor):
    _, target, _, _, _, _, _, _, index, _, _ = FILES[ref]
    hits = index.get(anchor, ()) if edition == target else ()
    return {"exact hits": _locations(hits) or "none"}


def _order(ref, edition):
    source, target, chapter, _, _, _, first, second, _, _, _ = FILES[ref]
    if edition == source:
        order = f"ch {chapter}"
    elif edition == target:
        order = ", ".join(
            sorted((first, second), key=lambda name: (int(name[3:].rstrip("AB")), name))
        )
    else:
        order = "not indexed"
    return {"order": order}


def _voices(ref):
    source, target, _, _, _, _, _, _, _, original, new = FILES[ref]
    return {"credits": f"{source}: {original}; {target}: {new}"}


def _sample(ref, edition):
    _, target, _, _, _, adjacent, _, second, index, _, _ = FILES[ref]
    opening = (
        f"{second} at {index[adjacent][0][1]}s: {adjacent}"
        if edition == target
        else "not indexed"
    )
    return {"sample": opening}


def _cases(rng, count):
    for ref in rng.sample(tuple(FILES), count):
        _, edition, _, _, anchor, _, _, _, index, _, _ = FILES[ref]
        hits = index[anchor]
        if not hits:
            summary = (
                "No exact passage match; I can't place the bookmark in this edition."
            )
        elif len(hits) > 1:
            summary = (
                "Ambiguous: exact matches at "
                + _locations(hits)
                + "; neither is established as the resume point."
            )
        elif hits[0][1] != hits[0][2]:
            summary = (
                "The sole exact match is bounded to "
                + _locations(hits)
                + "; no precise second is supported."
            )
        else:
            summary = "The sole exact match is at " + _locations(hits) + "."
        yield {"ref": ref, "edition": edition, "anchor": anchor, "summary": summary}


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


REF = Parameter(("ref", "crosswalk_file"))
EDITION = Parameter(("edition", "audio_release"))
SCHEMA = Schema(
    id="audiobook_edition_chapter_resume_crosswalk",
    offer_all_tools=True,
    tools=(
        Tool(
            "bookmark",
            ("resume_anchor", "read_bookmark_passage"),
            (
                "Read the saved position and exact spoken anchor.",
                "Fetch the bookmark's source position and quote.",
            ),
            (REF,),
        ),
        Tool(
            "search",
            ("find_exact_spoken_anchor", "locate_edition_quote"),
            (
                "List every exact quote match with chapter and offset bounds.",
                "Search a release for exact anchor text and timing.",
            ),
            (REF, EDITION, Parameter(("anchor", "exact_quote"))),
        ),
        Tool(
            "order",
            ("edition_chapter_order", "read_playback_sequence"),
            (
                "Read chapter order for this passage's neighborhood.",
                "Fetch the local chapter sequence in one edition.",
            ),
            (REF, EDITION),
        ),
        Tool(
            "voices",
            ("edition_narrator_credits", "read_reader_cast"),
            (
                "Read narrator credits for both editions.",
                "List the credited voices, not chapter alignment.",
            ),
            (REF,),
        ),
        Tool(
            "sample",
            ("read_chapter_sample", "edition_opening_line"),
            (
                "Fetch the indexed opening sample in an edition.",
                "Read the sample opening quote and its location.",
            ),
            (REF, EDITION),
        ),
    ),
    tasks=(
        Task(
            "crosswalk",
            (
                (
                    User(
                        (
                            "Where can I resume {ref} in the {edition} edition? Match the saved wording and don't change my bookmark.",
                            "Find my place from {ref} in {edition}, even if chapter order changed. Exact passage only; no edits.",
                            "Translate the bookmark in {ref} to {edition} by spoken text. If the offset isn't exact, give what the index supports.",
                        )
                    ),
                    Call("bookmark", save_as="saved", ref="{ref}"),
                    Call(
                        "search",
                        ref="{ref}",
                        edition="{edition}",
                        anchor="{saved.anchor}",
                    ),
                    Assistant(("In {edition}: {summary} The bookmark is unchanged.",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "bookmark",
            (
                "What passage is saved in {ref}?",
                "Read {ref}'s current bookmark and quote only.",
                "Where is the existing bookmark in {ref}, and what's its spoken line?",
            ),
            "Source: {result.source}. Anchor: ‘{result.anchor}’.",
            ref="{ref}",
        ),
        _lookup(
            "search",
            (
                "Find every exact ‘{anchor}’ in {ref}, edition {edition}.",
                "Where does ‘{anchor}’ appear verbatim in {edition} under {ref}?",
                "Search {ref}'s {edition} transcript for the exact line ‘{anchor}’; list all hits.",
            ),
            "Exact hits: {result.exact hits}.",
            ref="{ref}",
            edition="{edition}",
            anchor="{anchor}",
        ),
        _lookup(
            "order",
            (
                "Read the chapter order near this passage in {ref}'s {edition} edition.",
                "Which chapters are in the local sequence for {ref}, release {edition}?",
                "Show {ref}'s {edition} chapter sequence around this excerpt, not a resume point.",
            ),
            "Local sequence: {result.order}.",
            ref="{ref}",
            edition="{edition}",
        ),
        _lookup(
            "voices",
            (
                "Who reads the two editions in {ref}?",
                "Show the narrator credits in {ref}.",
                "Look up the voices credited to the releases in {ref}; don't map positions.",
            ),
            "Narrator credits: {result.credits}.",
            ref="{ref}",
        ),
        _lookup(
            "sample",
            (
                "Show the opening sample indexed for {edition} in {ref}.",
                "Read just the sample opening line and location for {ref}, {edition}.",
                "What preview quote is stored in {ref}'s {edition} release?",
            ),
            "Indexed sample: {result.sample}.",
            ref="{ref}",
            edition="{edition}",
        ),
    ),
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("bookmark", _bookmark),
        ("search", _search),
        ("order", _order),
        ("voices", _voices),
        ("sample", _sample),
    )
}
