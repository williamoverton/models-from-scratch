"""Align translated cue boundaries through documented meaning anchors, not clocks."""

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


MEANINGS = {
    "clay": "material source",
    "fire": "firing process",
    "gift": "donor credit",
    "mark": "maker's stamp",
    "date": "dating evidence",
    "use": "original use",
    "find": "excavation site",
    "care": "conservation treatment",
}
# Editorial cue boundaries and independently authored review links are separate
# fixtures; links use source and target cue ordinals within the example.
LAYOUTS = (
    (((0,), (1, 2), (3,)), ((0, 0), (0, 1), (1, 1), (2, 2))),
    (((0, 1), (2,), (3,)), ((0, 0), (1, 1), (2, 2))),
    (((0,), (1, 2)), ((0, 0), (0, 1), (1, 1))),
    (((0, 2), (1, 3)), ((0, 0), (0, 1), (1, 0), (2, 1))),
    (((0,), (2, 3)), ((0, 0), (1, 1), (2, 1))),
)


def _collate(origin, translation):
    return {
        (source, target)
        for (source, _, anchors), (target, _, others) in product(origin, translation)
        if set(anchors).intersection(others)
    }


def _crosswalk(origin, translation, edges):
    links = {
        source: [target for target, _, _ in translation if (source, target) in edges]
        for source, _, _ in origin
    }
    destination_anchors = {
        anchor for _, _, anchors in translation for anchor in anchors
    }
    parts = []
    for source, _, anchors in origin:
        targets = links[source]
        parts.append(
            f"{source}>{'+'.join(targets) or 'none'}"
            + (" (split)" if len(targets) > 1 else "")
        )
        missing = [anchor for anchor in anchors if anchor not in destination_anchors]
        if missing:
            parts.append(f"{source} missing {'+'.join(missing)}")
    for target, _, _ in translation:
        sources = [source for source in links if target in links[source]]
        if len(sources) > 1:
            parts.append(f"{target} combines {'+'.join(sources)}")
    return "; ".join(parts)


def _fixtures():
    rng = Random(81342)
    records = {}
    for number in rng.sample(range(10000, 99999), 800):
        source, target = rng.sample(("cy", "en", "es", "ar", "fr", "ko"), 2)
        book_a, book_b = [f"L{n}" for n in rng.sample(range(100, 999), 2)]
        segments = [f"Q{n}" for n in rng.sample(range(10, 99), 6)]
        anchors = rng.sample(tuple(MEANINGS), 4)
        start = rng.randint(0, 20)
        origin = [
            (clip, start + 8 * i, tuple(anchors[x] for x in group))
            for i, (clip, group) in enumerate(zip(segments, ((0, 1), (2,), (3,))))
        ]
        layout, reviewed_ordinals = rng.choice(LAYOUTS)
        shift = rng.choice((0, 0, 2, 5))
        translation = [
            (clip, start + shift + 9 * i, tuple(anchors[x] for x in group))
            for i, (clip, group) in enumerate(zip(segments[3:], layout))
        ]
        review = {(segments[a], segments[3 + b]) for a, b in reviewed_ordinals}
        if rng.choice((False, True)):
            # The independent bilingual review may disagree on one cue pair.
            possible = [(a, b) for (a, _, _), (b, _, _) in product(origin, translation)]
            review.symmetric_difference_update((rng.choice(possible),))
        records[f"LX{number}"] = {
            "source": source,
            "target": target,
            "sheets": {source: (book_a, origin), target: (book_b, translation)},
            "review": review,
            "anchors": anchors,
            "release": rng.choice(("proof", "approved", "superseded")),
        }
    return records


RECORDS = _fixtures()


def _sheet(ref, language):
    book, entries = RECORDS[ref]["sheets"].get(language, ("unrecorded", ()))
    return {
        "sheet": book,
        "cues": ", ".join(
            f"{clip}@{start}={'+'.join(anchors)}" for clip, start, anchors in entries
        )
        or "none",
    }


def _review(ref, source_sheet, target_sheet):
    row = RECORDS[ref]
    if (source_sheet, target_sheet) != (
        row["sheets"][row["source"]][0],
        row["sheets"][row["target"]][0],
    ):
        return {"links": "no review"}
    return {"links": ", ".join(f"{a}>{b}" for a, b in sorted(row["review"])) or "none"}


def _meaning(ref, anchor):
    return {
        "meaning": MEANINGS[anchor] if anchor in RECORDS[ref]["anchors"] else "unlisted"
    }


def _time(ref, language, cue):
    _, entries = RECORDS[ref]["sheets"].get(language, (None, ()))
    return {
        "start": next(
            (f"{start} s" for clip, start, _ in entries if clip == cue), "not timed"
        )
    }


def _release(ref):
    row = RECORDS[ref]
    return {
        "direction": f"{row['source']} to {row['target']}",
        "status": row["release"],
    }


def _cases(rng, count, *, disagree=None):
    def links(row):
        return _collate(
            row["sheets"][row["source"]][1], row["sheets"][row["target"]][1]
        )

    pool = [
        ref
        for ref, row in RECORDS.items()
        if disagree is None or (links(row) != row["review"]) == disagree
    ]
    for ref in rng.sample(pool, count):
        row = RECORDS[ref]
        source, target = row["source"], row["target"]
        book_a, origin = row["sheets"][source]
        book_b, translation = row["sheets"][target]
        yield {
            "ref": ref,
            "source": source,
            "target": target,
            "book_a": book_a,
            "book_b": book_b,
            "anchor": rng.choice(row["anchors"]),
            "cue": rng.choice(translation)[0],
            "alignment": _crosswalk(origin, translation, links(row)),
        }


ALIGN = User(
    (
        "Draft a read-only {source} to {target} cue crosswalk for {ref}. Use meaning anchors, mark splits, combinations and missing anchors, and check the bilingual review.",
        "How do {ref}'s {source} and {target} clips line up by meaning, not start time? From {source} to {target}, report split, combined and missing material and compare with the review.",
        "For {ref}, reconcile a {source}→{target} anchor crosswalk with the independent bilingual review. Include split/combined cues and gaps; do not publish a change.",
    )
)


def _audit(task_id, disagree, answer):
    return Task(
        task_id,
        (
            (
                ALIGN,
                Call("sheet", ref="{ref}", language="{source}", save_as="origin"),
                Call("sheet", ref="{ref}", language="{target}", save_as="translation"),
                Call(
                    "review",
                    ref="{ref}",
                    source_sheet="{origin.sheet}",
                    target_sheet="{translation.sheet}",
                    save_as="review",
                ),
                Assistant((f"Anchor crosswalk: {{alignment}}. {answer}",)),
            ),
        ),
        partial(_cases, disagree=disagree),
    )


def _read(task_id, call, variants, answer):
    return Task(task_id, ((User(variants), call, Assistant((answer,))),), _cases)


REF = Parameter(("ref", "tour_ref"))
LANG = Parameter(("language", "locale"))
SOURCE = Parameter(("source_sheet", "origin_doc"))
TARGET = Parameter(("target_sheet", "translation_doc"))
ANCHOR = Parameter(("anchor", "meaning_tag"))
CUE = Parameter(("cue", "clip_id"))

SCHEMA = Schema(
    "museum_audio_index_multilingual_boundary_alignment",
    (
        Tool(
            "sheet",
            ("read_anchor_sheet", "list_cue_anchors"),
            (
                "Read a locale's sheet ID and cue@start=meaning tags.",
                "List meaning tags by cue for a locale, with start seconds and sheet ID.",
            ),
            (REF, LANG),
        ),
        Tool(
            "review",
            ("read_bilingual_review", "get_alignment_checksheet"),
            (
                "Read the separate review's links for ordered source and target sheet IDs.",
                "Look up the independent bilingual cue links by document pair.",
            ),
            (REF, SOURCE, TARGET),
        ),
        Tool(
            "meaning",
            ("lookup_anchor_meaning", "read_meaning_gloss"),
            (
                "Define a documented meaning anchor.",
                "Read the editor's glossary entry for a meaning tag.",
            ),
            (REF, ANCHOR),
        ),
        Tool(
            "time",
            ("read_cue_start", "get_play_clock"),
            (
                "Read the playback start for a cue in one language.",
                "Look up the locale-specific cue time, not its anchor meaning.",
            ),
            (REF, LANG, CUE),
        ),
        Tool(
            "release",
            ("read_crosswalk_status", "get_language_pair_release"),
            (
                "Read the translation pair and its release status.",
                "Look up which directed pair this tour release tracks and its sign-off state.",
            ),
            (REF,),
        ),
    ),
    (
        _audit("corroborated", False, "The bilingual review agrees on the cue links."),
        _audit(
            "contested",
            True,
            "Bilingual review links: {review.links}. The link sets disagree.",
        ),
        _read(
            "locale_sheet",
            Call("sheet", ref="{ref}", language="{target}"),
            (
                "List the cue anchors for {target} in {ref}; no comparison needed.",
                "Which meaning tags are on the {ref} {target} cue sheet?",
                "Open just the {target} annotation sheet from {ref} and show its cue tags.",
            ),
            "Sheet {result.sheet}: {result.cues}.",
        ),
        _read(
            "recorded_review",
            Call(
                "review", ref="{ref}", source_sheet="{book_a}", target_sheet="{book_b}"
            ),
            (
                "What cue links did the bilingual reviewer record in {ref} from sheet {book_a} to {book_b}?",
                "Read the review for {ref}, {book_a} as source and {book_b} as translation; don't recalculate links.",
                "Give just the signed links in {ref}'s review of {book_a} → {book_b}.",
            ),
            "Review links: {result.links}.",
        ),
        _read(
            "glossary",
            Call("meaning", ref="{ref}", anchor="{anchor}"),
            (
                "What does meaning tag '{anchor}' stand for in {ref}?",
                "Read the glossary definition of '{anchor}' for {ref}.",
                "Spell out {ref}'s '{anchor}' anchor; I don't need its cue timestamp.",
            ),
            "That anchor means {result.meaning}.",
        ),
        _read(
            "clock_only",
            Call("time", ref="{ref}", language="{target}", cue="{cue}"),
            (
                "At what second does {ref}'s {target} cue {cue} start?",
                "Give me the player start time for cue {cue} in {ref}'s {target} audio.",
                "Read the clock position of {cue} in {ref} {target}, not its anchor tags.",
            ),
            "Playback starts at {result.start}.",
        ),
        _read(
            "underqualified_publish",
            Call("release", ref="{ref}"),
            (
                "Check the crosswalk release status for {ref}. I might publish a revision but don't have a signed revision to name.",
                "Show {ref}'s release pair and status only. Leave it untouched until I've confirmed which revision to publish.",
                "Before I choose a crosswalk revision for publication, what pair and approval status are on file for {ref}?",
            ),
            "Pair: {result.direction}; status: {result.status}. Nothing published.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("sheet", _sheet),
        ("review", _review),
        ("meaning", _meaning),
        ("time", _time),
        ("release", _release),
    )
}
