"""Keep a damping mark's printed attachment separate from editorial meaning."""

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

_SCOPE = ("one note", "the chord", "the passage")
_EVIDENCE_PAIRS = tuple(product((*_SCOPE, "unknown"), repeat=2))
_GLYPHS = ("open diamond", "hollow triangle", "double dot", "small cross")


def _records():
    rng = Random(46101)
    refs = iter(rng.sample(range(10000, 99999), 1500))
    records = []
    for index in range(300):
        mark, entry, proof, span, edition = (str(next(refs)) for _ in range(5))
        bar = rng.randint(8, 95)
        beat = rng.randint(1, 4)
        pitch = f"{rng.choice(('C', 'D', 'F#', 'G', 'Bb'))}{rng.randint(3, 6)}"
        glyph = rng.choice(_GLYPHS)
        placed, meaning = _EVIDENCE_PAIRS[index % len(_EVIDENCE_PAIRS)]
        witnessed = rng.choice((*_SCOPE, "unknown"))
        targets = dict(
            zip(
                _SCOPE,
                (
                    f"{pitch}, bar {bar} beat {beat}",
                    f"all notes at bar {bar} beat {beat}",
                    f"bars {bar}–{bar + rng.randint(1, 4)}",
                ),
            )
        )
        visual = {
            "one note": "touches a single notehead",
            "the chord": "brackets the chord stack",
            "the passage": "caps a line spanning the bars",
            "unknown": "attachment cropped out",
        }[placed]
        target = targets.get(placed, "not visible")
        witnessed_target = targets.get(witnessed, "not visible")
        if witnessed != "unknown" and rng.random() < 0.2:
            witnessed_target = {
                "one note": f"{pitch}, bar {bar + 1} beat {beat}",
                "the chord": f"all notes at bar {bar + 1} beat {beat}",
                "the passage": f"bars {bar + 1}–{bar + 3}",
            }[witnessed]
        if placed == meaning == "unknown":
            reading = "neither the attachment nor the legend rule is available; do not mark parts"
        elif placed == "unknown":
            reading = f"the legend specifies {meaning}, but the attachment is cropped out; do not mark parts"
        elif meaning == "unknown":
            reading = f"the mark appears attached to {placed} ({target}), but the edition has no visible rule; do not mark parts"
        elif placed != meaning:
            reading = f"placement indicates {placed}, but the legend says {meaning}; do not mark parts"
        else:
            reading = f"damp {placed} ({target}); print and legend agree"
        if "unknown" in (placed, witnessed):
            check = "comparison is incomplete; keep the attachment unresolved"
        elif placed != witnessed or target != witnessed_target:
            check = f"copies disagree: working print {placed} ({target}); deposit copy {witnessed} ({witnessed_target})"
        else:
            check = f"both copies show attachment to {placed} ({target})"
        records.append(
            dict(
                mark=mark,
                entry=entry,
                proof=proof,
                span=span,
                edition=edition,
                glyph=glyph,
                placed=placed,
                visual=visual,
                target=target,
                meaning=meaning,
                witnessed=witnessed,
                witnessed_target=witnessed_target,
                passage=targets["the passage"],
                reading=reading,
                check=check,
            )
        )
    return records


_RECORDS = _records()
_MARKS, _ENTRIES, _PROOFS, _SPANS = (
    {row[key]: row for row in _RECORDS} for key in ("mark", "entry", "proof", "span")
)


def _cases(rng, count):
    # Seed one case per evidence pair before filling the remaining budget.
    sampled = rng.sample(_RECORDS, len(_RECORDS))
    representatives = {}
    for row in sampled:
        representatives.setdefault((row["placed"], row["meaning"]), row)
    selected = list(representatives.values())[:count]
    represented = {row["mark"] for row in selected}
    selected.extend(
        [row for row in sampled if row["mark"] not in represented][
            : count - len(selected)
        ]
    )
    rng.shuffle(selected)
    yield from selected


def _crop(mark):
    row = _MARKS[mark]
    return {
        key: row[key]
        for key in ("edition", "glyph", "visual", "target", "entry", "proof", "span")
    }


def _legend(entry):
    row = _ENTRIES[entry]
    meaning = row["meaning"]
    return {
        "edition": row["edition"],
        "glyph": row["glyph"],
        "rule": "entry not visible" if meaning == "unknown" else f"damp {meaning}",
    }


def _proof(proof):
    row = _PROOFS[proof]
    return {"attachment": row["witnessed"], "target": row["witnessed_target"]}


def _bars(span):
    return {"marked_region": _SPANS[span]["passage"]}


def _catalog(mark):
    row = _MARKS[mark]
    return {
        "edition": row["edition"],
        "legend_entry": row["entry"],
        "deposit_crop": row["proof"],
    }


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


_CROP = Call("crop", mark="{mark}", save_as="print_view")
_MARK = Parameter(("mark", "mark_ref"))
SCHEMA = Schema(
    "handbell_concert_notation_damping_scope",
    (
        Tool(
            "crop",
            ("read_mark_crop", "inspect_printed_mark"),
            (
                "Read a mark's visible attachment and source links.",
                "Inspect placement in the working score crop.",
            ),
            (_MARK,),
        ),
        Tool(
            "legend",
            ("read_damp_rule", "lookup_damping_key"),
            (
                "Read an edition's damping legend entry.",
                "Look up one printed glyph rule by legend reference.",
            ),
            (Parameter(("entry", "legend_ref")),),
        ),
        Tool(
            "proof",
            ("read_deposit_crop", "inspect_archive_print"),
            (
                "Read the same mark in the independent deposit print.",
                "Report attachment observed in the archived copy.",
            ),
            (Parameter(("proof", "deposit_crop")),),
        ),
        Tool(
            "bars",
            ("read_region_bars", "locate_passage_bounds"),
            (
                "Read bar bounds of a linked score region.",
                "Look up a marked region's inclusive bar range.",
            ),
            (Parameter(("span", "region_ref")),),
        ),
        Tool(
            "catalog",
            ("find_mark_sources", "read_mark_catalog"),
            (
                "Find a mark's edition and cross-copy references.",
                "Look up source citations without interpreting placement.",
            ),
            (_MARK,),
        ),
    ),
    (
        _task(
            "resolve_damping",
            (
                "For working mark {mark}, decide what to damp using both the print and its edition legend. Leave the parts alone.",
                "Read the placement and applicable key for mark {mark}. Is damping on a note, chord, or passage justified? No edits.",
                "How should we read damping at {mark}? Compare the visible attachment with its printed key; flag missing or contradictory evidence.",
            ),
            _CROP,
            Call("legend", entry="{print_view.entry}"),
            Assistant(("For {mark}: {reading}.",)),
        ),
        _task(
            "visible_placement",
            (
                "Where does the mark at {mark} actually sit? Describe the working print only.",
                "Inspect the working-score crop for mark {mark}; I need the visible attachment, not a rule.",
                "What does the engraving at {mark} touch? Don't interpret it yet.",
            ),
            _CROP,
            Assistant(
                (
                    "The {print_view.glyph} {print_view.visual}; target: {print_view.target}.",
                )
            ),
        ),
        _task(
            "legend_only",
            (
                "Read the damping rule in legend entry {entry}, without applying it to a crop.",
                "What is the printed definition at key reference {entry}? Just quote the rule.",
                "Pull the edition legend item {entry}; I don't need placement interpreted.",
            ),
            Call("legend", entry="{entry}"),
            Assistant(("Edition {result.edition}, {result.glyph}: {result.rule}.",)),
        ),
        _task(
            "compare_prints",
            (
                "Verify the working print's attachment at mark {mark} against the deposit copy, not the legend.",
                "Check whether both printings place mark {mark} on the same musical unit.",
                "For mark {mark}, compare what the working and deposited crops show. Flag unreadable copies as such.",
            ),
            _CROP,
            Call("proof", proof="{print_view.proof}"),
            Assistant(("For {mark}, {check}.",)),
        ),
        _task(
            "region_bounds",
            (
                "Find the inclusive bar range of region {span}; no damping call yet.",
                "Which measures are in score region {span}? I only need bounds.",
                "Give me the bar numbers for passage reference {span}, not the meaning of the mark.",
            ),
            Call("bars", span="{span}"),
            Assistant(("Region {span} covers {result.marked_region}.",)),
        ),
        _task(
            "source_citations",
            (
                "I haven't decided whether to pencil this in. Just give me the references for mark {mark}.",
                "Which edition, legend item, and deposit crop go with {mark}? Don't read the attachment.",
                "Find source citations for working mark {mark}; I don't have approval to change anything.",
            ),
            Call("catalog", mark="{mark}"),
            Assistant(
                (
                    "Edition {result.edition}; legend {result.legend_entry}; deposit crop {result.deposit_crop}. Nothing changed.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "crop": (direct_case, _crop),
    "legend": (direct_case, _legend),
    "proof": (direct_case, _proof),
    "bars": (direct_case, _bars),
    "catalog": (direct_case, _catalog),
}
