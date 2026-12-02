"""Align translated prompt segments without treating whole cards as equivalents."""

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


SEGMENTS = ("A1", "A2", "B1")
CLAUSES = {
    "market": ("Describe a market.", "Describe un mercado."),
    "season": ("Name your favorite season.", "Nombra tu estación favorita."),
    "meal": ("Describe a family meal.", "Describe una comida familiar."),
    "song": ("Recommend a song.", "Recomienda una canción."),
    "garden": ("Imagine a small garden.", "Imagina un jardín pequeño."),
    "trip": ("Recall a short trip.", "Recuerda un viaje corto."),
    "gift": ("Suggest a simple gift.", "Sugiere un regalo sencillo."),
    "route": ("Explain your route home.", "Explica tu ruta a casa."),
}


def _catalog():
    rng = Random(578463)
    packs, editions = {}, {}
    keys = rng.sample(range(1000, 9999), 1200)
    for number, note_number in zip(keys[::2], keys[1::2], strict=True):
        concepts = rng.sample(tuple(CLAUSES), 4)
        source = dict(zip(SEGMENTS, concepts[:3], strict=True))
        split, combined, extra = rng.sample(("D", "F", "H", "J", "K", "M", "N", "P"), 3)
        second, third = rng.sample((1, 2), 2)
        single_a, joined_a = rng.sample(SEGMENTS[:2], 2)
        primary = {
            single_a: f"{split}1",
            joined_a: f"{combined}{second}",
            "B1": f"{combined}{third}",
        }
        published = {primary[segment]: source[segment] for segment in SEGMENTS}
        notes = {segment: (primary[segment],) for segment in SEGMENTS}
        mode = rng.choice(
            (
                "plain",
                "plain",
                "duplicate_far",
                "duplicate_near",
                "unlinked",
                "stale",
                "cut",
            )
        )
        picked = rng.choice(SEGMENTS)
        extra_slot = f"{extra}1"
        published[extra_slot] = concepts[3]
        if mode == "duplicate_far":
            published[extra_slot] = source[picked]
            notes[picked] = tuple(sorted((primary[picked], extra_slot)))
        elif mode == "duplicate_near":
            picked, other_a = rng.sample(SEGMENTS[:2], 2)
            near_card = primary[other_a][0]
            near_slot = (
                f"{near_card}{1 + sum(slot[0] == near_card for slot in published)}"
            )
            published[near_slot] = source[picked]
            notes[picked] = tuple(sorted((primary[picked], near_slot)))
        elif mode == "unlinked":
            notes[picked] = ()
        elif mode == "stale":
            notes[picked] = (extra_slot,)
        elif mode == "cut":
            published[primary[picked]] = concepts[3]
        index = f"X{note_number}"
        packs[f"P{number}"] = (source, index, (split, combined, extra))
        editions[index] = (source, notes, published)
    return packs, editions


PACKS, EDITIONS = _catalog()


def _source(pack):
    source, index, _ = PACKS[pack]
    return {
        "edition": index,
        "source_segments": " ".join(
            f"{slot}: {CLAUSES[tag][0]}" for slot, tag in source.items()
        ),
    }


def _supported(edition):
    source, notes, published = EDITIONS[edition]
    return {
        segment: tuple(link for link in notes[segment] if published.get(link) == tag)
        for segment, tag in source.items()
    }


def _structures(supported):
    # Compare card-level layouts, not just individually unambiguous slot links.
    choices = [
        {slot[0] for slot in supported[segment]} or {None} for segment in SEGMENTS
    ]
    splits, combined = set(), set()
    for first, second, b in product(*choices):
        splits.add(
            tuple(sorted((first, second)))
            if first and second and first != second
            else None
        )
        combined.add(b if b and b in (first, second) else None)
    return splits, combined


def _alignment(edition):
    supported = _supported(edition)
    splits, combined = _structures(supported)
    facts = []
    if splits != {None}:
        if None in splits:
            pairs = " or ".join("/".join(pair) for pair in sorted(splits - {None}))
            facts.append(
                f"A splits only when its links go to {pairs}; other choices keep A on one card."
            )
        elif len(splits) == 1:
            first, second = next(iter(splits))
            facts.append(f"A splits across {first} and {second}.")
        else:
            facts.append(
                "A splits in every supported alignment, though the target cards vary."
            )
    if combined != {None}:
        cards = "/".join(sorted(combined - {None}))
        if None in combined:
            facts.append(f"Only some choices combine parts of A and B (on {cards}).")
        elif len(combined) == 1:
            facts.append(
                f"{cards} combines parts of A and B in every supported alignment."
            )
        else:
            facts.append(
                f"Every supported alignment combines parts of A and B, on {cards} depending on the choice."
            )
    return {
        "links": "; ".join(
            f"{slot} → {' or '.join(links) or 'unconfirmed'}"
            for slot, links in supported.items()
        ),
        "structure": " ".join(facts)
        or "No split or combination is established by the supported links.",
    }


def _target(pack, card):
    _, index, _ = PACKS[pack]
    published = EDITIONS[index][2]
    return {
        "segments": " ".join(
            f"{slot}: {CLAUSES[tag][1]}"
            for slot, tag in sorted(published.items())
            if slot[0] == card
        )
    }


def _notes(pack, segment):
    _, index, _ = PACKS[pack]
    return {"targets": "/".join(EDITIONS[index][1][segment]) or "none"}


def _seen(edition, segment):
    source, _, published = EDITIONS[edition]
    # Review reads the printed clauses by meaning, without consulting the editorial note links.
    return tuple(
        sorted(slot for slot, tag in published.items() if tag == source[segment])
    )


def _review(pack, segment):
    return {"targets": "/".join(_seen(PACKS[pack][1], segment)) or "none"}


def _cases(rng, count, *, outcome=None, agrees=None, linked=None):
    pool = []
    for pack, (_, edition, cards) in PACKS.items():
        if outcome is not None:
            supported = _supported(edition)
            if any(not links for links in supported.values()):
                status = "missing"
            elif any(len(links) > 1 for links in supported.values()):
                splits, _ = _structures(supported)
                status = "conditional_split" if None in splits else "guaranteed_split"
            else:
                status = "aligned"
            if status != outcome:
                continue
        notes = EDITIONS[edition][1]
        segments = tuple(
            slot
            for slot in SEGMENTS
            if (agrees is None or (_seen(edition, slot) == notes[slot]) == agrees)
            and (linked is None or bool(notes[slot]) == linked)
        )
        if segments:
            pool.append((pack, cards, segments))
    for _ in range(count):
        pack, cards, segments = rng.choice(pool)
        yield {"pack": pack, "card": rng.choice(cards), "segment": rng.choice(segments)}


PACK = Parameter(("pack", "prompt_pack"))
SEGMENT = Parameter(("segment", "source_slot"))
SOURCE = Call("source", pack="{pack}", save_as="original")
ALIGN = User(
    (
        "In {pack}, map source A and B to Spanish by segment using editorial links and matching meanings. Report splits, combined cards and any uncertainty; don't replace anything.",
        "How do the source prompts in {pack} line up with Spanish card segments? Only accept supported matches; show ties and gaps without choosing for me.",
        "Trace the translation of A and B in {pack} using notes plus corresponding segments. List the supported split or combined links; flag missing or non-unique evidence.",
    )
)
NOTES = User(
    (
        "Which target slots do the editorial notes actually cite for {segment} in {pack}? Don't decide whether they're equivalent.",
        "Read the link note for {pack} source segment {segment}, without checking it against the printed cards.",
        "Just show the target references recorded for {segment} in {pack}, not an alignment verdict.",
    )
)
VERIFY = User(
    (
        "Do the editorial links and the independent reading of printed Spanish agree on source segment {segment} in {pack}? Don't change the notes.",
        "Cross-check the note for {pack} segment {segment} with the printed-segment review. Report any conflict, no edits.",
        "Compare the independently reviewed targets and the editorial references for {segment} in {pack}, without resolving a mismatch by fiat.",
    )
)

SCHEMA = Schema(
    id="language_exchange_prompt_translation_alignment",
    tools=(
        Tool(
            "source",
            ("read_source_prompt_notes", "source_segments_and_edition"),
            (
                "Read source clauses and their translation edition ID.",
                "Fetch the original card segments and corresponding index key.",
            ),
            (PACK,),
        ),
        Tool(
            "alignment",
            ("align_prompt_segments", "match_translation_index"),
            (
                "Match each cited target's meaning and retain all supported links.",
                "Find segment counterparts from editorial notes and printed meanings.",
            ),
            (Parameter(("edition", "translation_index")),),
        ),
        Tool(
            "target",
            ("read_spanish_card", "target_printed_segments"),
            (
                "Read the printed Spanish clauses on one card.",
                "Show a target card's exact segment text.",
            ),
            (PACK, Parameter(("card", "target_card"))),
        ),
        Tool(
            "notes",
            ("editorial_segment_references", "read_translation_note"),
            (
                "Read editorial target references for one source segment.",
                "Look up notes only, not the printed-card review.",
            ),
            (PACK, SEGMENT),
        ),
        Tool(
            "review",
            ("independent_segment_review", "review_printed_meanings"),
            (
                "Find printed target matches independently of editorial notes.",
                "Read meaning matches from the independent card review.",
            ),
            (PACK, SEGMENT),
        ),
    ),
    tasks=(
        # Both ambiguity controls share the same request and answer wording.
        *(
            Task(
                outcome,
                (
                    (
                        ALIGN,
                        SOURCE,
                        Call("alignment", edition="{original.edition}"),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, outcome=outcome),
            )
            for outcomes, reply in (
                (
                    ("aligned",),
                    "{result.links}. {result.structure} No whole-card equivalence is implied.",
                ),
                (
                    ("guaranteed_split", "conditional_split"),
                    "{result.links}. {result.structure} All listed alternatives are supported; none was picked.",
                ),
                (
                    ("missing",),
                    "{result.links}. {result.structure} The unconfirmed segment has no matching editorial reference; that doesn't prove no translation exists.",
                ),
            )
            for outcome in outcomes
        ),
        Task(
            "read_target",
            (
                (
                    User(
                        (
                            "Show the actual Spanish wording of card {card} in {pack}; don't infer an equivalent source card.",
                            "I might replace a prompt later. First read card {card} as printed in {pack}; no replacements yet.",
                            "List the printed segments on Spanish card {card} from {pack}, not the editorial links.",
                        )
                    ),
                    Call("target", pack="{pack}", card="{card}"),
                    Assistant(("Printed on {card}: {result.segments}",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"note_{linked}",
                (
                    (
                        NOTES,
                        Call("notes", pack="{pack}", segment="{segment}"),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, linked=linked),
            )
            for linked, reply in (
                (
                    True,
                    "The note cites {result.targets}; I haven't checked their meanings.",
                ),
                (
                    False,
                    "No target slot is cited in the note. That doesn't establish that a translation is missing.",
                ),
            )
        ),
        *(
            Task(
                f"review_{agrees}",
                (
                    (
                        VERIFY,
                        Call(
                            "review",
                            pack="{pack}",
                            segment="{segment}",
                            save_as="printed",
                        ),
                        Call("notes", pack="{pack}", segment="{segment}"),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, agrees=agrees),
            )
            for agrees, reply in (
                (
                    True,
                    "They agree on the target slots for {segment}: {printed.targets}.",
                ),
                (
                    False,
                    "They disagree for {segment}: the note cites {result.targets}, but the independent review finds {printed.targets}. I haven't changed the alignment.",
                ),
            )
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "source": (direct_case, _source),
    "alignment": (direct_case, _alignment),
    "target": (direct_case, _target),
    "notes": (direct_case, _notes),
    "review": (direct_case, _review),
}
