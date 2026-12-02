"""Cross-reference edition-specific measure numbers by physical score position."""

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


CONVENTIONS = (("pickup", 1), ("0", 1), ("1", 2))


def _span(labels, start, end):
    return f"{labels[start]}–{labels[end]}"


def _catalog():
    rng = Random(84029)
    states = [state for state in ("match", "conflict", "missing") for _ in range(240)]
    rng.shuffle(states)
    names = (
        "opening phrase",
        "echo figure",
        "cadence",
        "solo entrance",
        "bridge theme",
    )
    cues = list(names) * (len(states) // len(names))
    rng.shuffle(cues)
    edition_ids = iter(rng.sample(range(1000, 10000), 2 * len(states)))
    for state, cue in zip(states, cues, strict=True):
        editions = tuple(f"E{next(edition_ids)}" for _ in range(2))
        start = 0 if cue == "opening phrase" else rng.randrange(1, 8)
        end = start + rng.randrange(1, 5)
        full_bars = rng.randrange(12, 17)
        for edition, (pickup, first) in zip(editions, rng.sample(CONVENTIONS, 2)):
            labels = (pickup, *map(str, range(first, first + full_bars)))
            # Publisher's proof log is a separate citation, not a rerun of the crosswalk.
            if state == "missing":
                proof_span = "not logged"
            else:
                shift = 0 if state == "match" else 1
                proof_span = _span(labels, start + shift, end + shift)
            yield edition, (editions, labels, cue, start, end, proof_span)


EDITIONS = dict(_catalog())


def _numbering(edition):
    _, labels, _, _, _, _ = EDITIONS[edition]
    return {
        "pickup": "unnumbered" if labels[0] == "pickup" else labels[0],
        "first_full": labels[1],
    }


def _align(source, target, span):
    editions, source_labels, cue, start, end, _ = EDITIONS[source]
    if target not in editions:
        return {"error": "editions do not share a bar index"}
    begin_label, end_label = span.split("–")
    begin, finish = source_labels.index(begin_label), source_labels.index(end_label)
    target_labels = EDITIONS[target][1]
    return {
        "span": _span(target_labels, begin, finish),
        "cue": cue if (begin, finish) == (start, end) else "not indexed",
    }


def _index(edition, cue):
    _, labels, listed, start, end, _ = EDITIONS[edition]
    if cue != listed:
        return {"span": "not indexed"}
    return {"span": _span(labels, start, end)}


def _proof(edition, cue):
    _, _, listed, _, _, proof_span = EDITIONS[edition]
    return {"span": proof_span if cue == listed else "not logged"}


def _save(source, target, source_span, target_span):
    if source == target:
        return {"status": "not saved"}
    aligned = _align(source, target, source_span)
    if (
        aligned.get("span") != target_span
        or _proof(target, aligned.get("cue"))["span"] != target_span
    ):
        return {"status": "not saved"}
    return {"status": "saved"}


def _cases(rng, count, *, outcome=None, opening=False):
    pool = []
    for source, (editions, labels, cue, start, end, _) in EDITIONS.items():
        if opening and start != 0:
            continue
        target = next(edition for edition in editions if edition != source)
        span = _span(labels, start, end)
        found = _proof(target, cue)["span"]
        branch = (
            "missing"
            if found == "not logged"
            else "match"
            if found == _align(source, target, span)["span"]
            else "conflict"
        )
        if outcome is None or branch == outcome:
            pool.append({"source": source, "target": target, "span": span, "cue": cue})
    yield from rng.sample(pool, count)


EDITION = Parameter(("edition", "edition_ref"))
SOURCE = Parameter(("source", "from_edition"))
TARGET = Parameter(("target", "to_edition"))
CUE = Parameter(("cue", "phrase"))
ALIGN = Call(
    "align", save_as="mapped", source="{source}", target="{target}", span="{span}"
)
PROOF = Call("proof", save_as="proof", edition="{target}", cue="{mapped.cue}")
CITATION = User(
    (
        "Save the cross-edition citation for {source} mm. {span} in {target} only if the target proof log confirms the mapped span.",
        "Find the equivalent of {source} mm. {span} in {target}. File the citation only if the independently logged proof has that same range.",
        "Map {source} mm. {span} to {target}; save the pair only if the published proof log for that cue agrees with the crosswalk.",
    )
)


SCHEMA = Schema(
    "music_measure_number_pickup_alignment",
    tools=(
        Tool(
            "numbering",
            ("edition_numbering", "read_pickup_legend"),
            (
                "Read how the edition labels the pickup and first full bar.",
                "Look up the edition's opening numbering convention.",
            ),
            (EDITION,),
        ),
        Tool(
            "align",
            ("map_measure_span", "crosswalk_edition_bars"),
            (
                "Map an inclusive printed span to the same bars in another edition.",
                "Translate edition labels by musical position, not printed numbers.",
            ),
            (SOURCE, TARGET, Parameter(("span", "source_range"))),
        ),
        Tool(
            "index",
            ("find_rehearsal_phrase", "cue_measure_index"),
            (
                "Look up a named cue in the working score index.",
                "Locate a rehearsal phrase by name in this edition's index.",
            ),
            (EDITION, CUE),
        ),
        Tool(
            "proof",
            ("read_publisher_proof", "proof_cue_range"),
            (
                "Read the independently logged publisher proof span for a cue.",
                "Look up the publisher's proof citation, not the working index.",
            ),
            (EDITION, CUE),
        ),
        Tool(
            "save",
            ("save_parallel_citation", "file_edition_reference"),
            (
                "Save a cross-edition citation corroborated by the proof.",
                "File confirmed source and target measure spans.",
            ),
            (
                SOURCE,
                TARGET,
                Parameter(("source_span", "from_range")),
                Parameter(("target_span", "to_range")),
            ),
        ),
    ),
    tasks=(
        Task(
            "opening_numbering",
            (
                (
                    User(
                        (
                            "How does {source} label its pickup, and what number does the first full measure get?",
                            "In {source}, is the opening pickup numbered? What number is printed on the first full bar?",
                            "Read the opening numbering convention of {source}: pickup label and first full bar, please.",
                        )
                    ),
                    Call("numbering", edition="{source}"),
                    Assistant(
                        (
                            "Pickup: {result.pickup}. First full bar: {result.first_full}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "equivalent_opening_span",
            (
                (
                    User(
                        (
                            "What is the equivalent range in {target} for {source} mm. {span}, including the pickup?",
                            "In {target}, how do I cite the same opening bars labeled {span} in {source}? Don't file anything.",
                            "Match the opening span {span} in {source} to the same music in {target}; give both edition references.",
                        )
                    ),
                    ALIGN,
                    Assistant(
                        (
                            "{source} mm. {span} corresponds to {target} mm. {mapped.span}.",
                        )
                    ),
                ),
            ),
            partial(_cases, opening=True),
        ),
        Task(
            "index_only",
            (
                (
                    User(
                        (
                            "Using the working score index, where is the {cue} in {target}?",
                            "Find the {cue} in {target}'s rehearsal index and give me the printed measure span.",
                            "Which measures does the working index list for {target}'s {cue}?",
                        )
                    ),
                    Call("index", edition="{target}", cue="{cue}"),
                    Assistant(("The working index lists {target} mm. {result.span}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "Check the publisher's proof for the {cue} in {target}. What does it list?",
                            "Forget the rehearsal index; which citation, if any, is in the {target} proof for the {cue}?",
                            "Give me the proof log's entry for the {cue} in {target}.",
                        )
                    ),
                    Call("proof", edition="{target}", cue="{cue}"),
                    Assistant(("The {target} proof log shows: {result.span}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "citation_matches",
            (
                (
                    CITATION,
                    ALIGN,
                    PROOF,
                    Call(
                        "save",
                        source="{source}",
                        target="{target}",
                        source_span="{span}",
                        target_span="{mapped.span}",
                    ),
                    Assistant(
                        (
                            "The citation was {result.status}: {source} mm. {span} = {target} mm. {mapped.span}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="match"),
        ),
        Task(
            "citation_conflicts",
            (
                (
                    CITATION,
                    ALIGN,
                    PROOF,
                    Assistant(
                        (
                            "I didn't save it. The crosswalk gives {target} mm. {mapped.span}, but the proof lists {proof.span}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflict"),
        ),
        Task(
            "citation_unchecked",
            (
                (
                    CITATION,
                    ALIGN,
                    PROOF,
                    Assistant(
                        (
                            "The crosswalk gives {target} mm. {mapped.span}, but the proof has no entry for the {mapped.cue}; I didn't save the citation.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="missing"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "numbering": (direct_case, _numbering),
    "align": (direct_case, _align),
    "index": (direct_case, _index),
    "proof": (direct_case, _proof),
    "save": (direct_case, _save),
}
