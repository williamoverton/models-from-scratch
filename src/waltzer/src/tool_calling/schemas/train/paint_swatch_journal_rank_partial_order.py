"""Keep swatch comparisons a partial order and log only cycle-free reviews."""

from collections import deque
from functools import partial
from itertools import combinations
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

LABELS = (
    "Chalk",
    "Flax",
    "Fern",
    "Moss",
    "Slate",
    "Clay",
    "Dune",
    "Pearl",
    "Linen",
    "Mist",
    "Ink",
)
GRAPHS = (
    ((0, 1), (1, 2)),
    ((0, 1), (0, 2), (1, 3), (2, 3)),
    ((0, 1), (1, 2), (2, 3)),
    ((0, 1), (1, 0), (1, 2)),
    ((0, 1), (1, 2), (2, 0), (3, 2)),
    ((0, 1), (2, 3)),
)
NOTE = "cycle-free review"


def _fixtures():
    rng = Random(3257)
    journals, cards = {}, {}
    for i, ticket in enumerate(rng.sample(range(10_000), 900)):
        labels = tuple(rng.sample(LABELS, 4))
        edges = tuple((labels[a], labels[b]) for a, b in GRAPHS[i % len(GRAPHS)])
        copied = list(edges)
        if rng.random() < 0.4:
            pair = rng.choice(tuple(combinations(sorted(labels), 2)))
            for edge in (pair, pair[::-1]):
                if edge in copied:
                    copied.remove(edge)
                    break
            else:
                copied.append(pair if rng.random() < 0.5 else pair[::-1])
        rng.shuffle(copied)
        journal, card = f"J{ticket:04}", f"C{rng.getrandbits(36):09x}"
        journals[journal] = labels, edges, card
        cards[card] = labels, tuple(copied)
    return journals, cards


JOURNALS, CARDS = _fixtures()


def _pairs(pairs, mark):
    return ", ".join(f"{a}{mark}{b}" for a, b in pairs) or "none"


def _relations(labels, edges):
    outgoing = {label: sorted(b for a, b in edges if a == label) for label in labels}
    routes = {}
    for start in sorted(labels):
        queue = deque((start, other) for other in outgoing[start])
        paths = {}
        while queue:
            path = queue.popleft()
            end = path[-1]
            if end in paths:
                continue
            paths[end] = path
            if end != start:
                queue.extend((*path, other) for other in outgoing[end])
        routes[start] = paths
    strict, incomparable, mutual = [], [], []
    for a, b in combinations(sorted(labels), 2):
        ab, ba = b in routes[a], a in routes[b]
        if ab and ba:
            mutual.append((a, b))
        elif ab or ba:
            strict.append((a, b) if ab else (b, a))
        else:
            incomparable.append((a, b))
    cycle = next((" > ".join(routes[a][a]) for a in routes if a in routes[a]), "none")
    return {
        "ahead": _pairs(strict, ">"),
        "incomparable": _pairs(incomparable, "/"),
        "cyclic_pairs": _pairs(mutual, "/"),
        "cycle": cycle,
    }


def _rank(journal):
    labels, edges, card = JOURNALS[journal]
    return {**_relations(labels, edges), "card": card}


def _card(card):
    return _relations(*CARDS[card])


def _edges(journal):
    return {"direct": _pairs(JOURNALS[journal][1], ">")}


def _roster(journal):
    return {"labels": ", ".join(sorted(JOURNALS[journal][0]))}


def _note(journal, note):
    saved = note == NOTE and _rank(journal)["cycle"] == "none"
    return {"status": "saved" if saved else "not saved", "text": note}


def _cases(rng, count, *, cyclic=None):
    pool = [
        j for j in JOURNALS if cyclic is None or (_rank(j)["cycle"] != "none") == cyclic
    ]
    for journal in rng.sample(pool, count):
        rank = _rank(journal)
        card = _card(rank.pop("card"))
        changes = [
            key
            for key in ("ahead", "incomparable", "cyclic_pairs")
            if rank[key] != card[key]
        ]
        audit = (
            "Card differs on " + ", ".join(changes) + "."
            if changes
            else "Card and journal agree on the relations."
        )
        yield {"journal": journal, "audit": audit, "note": NOTE}


RANK = Call("rank", journal="{journal}")
DECISION = User(
    (
        "Check {journal}. Save the label note '{note}' only if there is no comparison cycle.",
        "Add '{note}' to {journal} if and only if its comparison graph is acyclic.",
        "Check {journal}'s comparisons. If you find any cycle, don't write. Otherwise save '{note}' on the label file.",
    )
)
JOURNAL = Parameter(("journal", "swatch_file"))
SCHEMA = Schema(
    id="paint_swatch_journal_rank_partial_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "rank",
            ("swatch_partial_order", "compare_swatch_paths"),
            (
                "Find transitive, incomparable and cyclic pairs.",
                "Summarize one-way reachability and cycle evidence.",
            ),
            (JOURNAL,),
        ),
        Tool(
            "edges",
            ("swatch_comparison_entries", "direct_swatch_preferences"),
            (
                "Read directly logged comparisons only.",
                "Show raw preferences without inferring paths.",
            ),
            (JOURNAL,),
        ),
        Tool(
            "roster",
            ("swatch_label_roster", "list_ranked_labels"),
            (
                "List labels in a comparison journal, including isolated ones.",
                "Read the full comparison roster.",
            ),
            (JOURNAL,),
        ),
        Tool(
            "card",
            ("read_rank_card", "card_order_summary"),
            (
                "Summarize relations from an independently transcribed card.",
                "Read comparison relations from the separate card.",
            ),
            (Parameter(("card", "transcript_ref")),),
        ),
        Tool(
            "note",
            ("save_label_review_note", "record_rank_note"),
            (
                "Save a review note on the label journal.",
                "Write the authorized cycle-free review note.",
            ),
            (JOURNAL, Parameter(("note", "note_text"))),
        ),
    ),
    tasks=(
        Task(
            "partial_order",
            (
                (
                    User(
                        (
                            "For {journal}, give transitive comparisons, genuine incomparables and any cycle evidence.",
                            "Map {journal}'s partial order without forcing a single ranking. Include cycles and gaps.",
                            "Show one-way reachability, incomparable pairs and cycles for {journal}.",
                        )
                    ),
                    RANK,
                    Assistant(
                        (
                            "Ahead (including indirect): {result.ahead}. Incomparable: {result.incomparable}. "
                            "Mutually reachable: {result.cyclic_pairs}. Cycle evidence: {result.cycle}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "direct_entries",
            (
                (
                    User(
                        (
                            "What comparisons were entered directly in {journal}?",
                            "Read only the logged preferences in {journal}; no transitive pairs.",
                            "Show {journal}'s raw comparison edges, not inferred order.",
                        )
                    ),
                    Call("edges", journal="{journal}"),
                    Assistant(("Directly entered: {result.direct}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "label_roster",
            (
                (
                    User(
                        (
                            "Which swatch labels are in {journal}, even if unpaired?",
                            "List the whole label roster for {journal} without rankings.",
                            "Read the comparison participants in {journal}, including unused labels.",
                        )
                    ),
                    Call("roster", journal="{journal}"),
                    Assistant(("Labels: {result.labels}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "card_check",
            (
                (
                    User(
                        (
                            "Does {journal}'s partial order agree with its independently transcribed card?",
                            "Cross-check reachability in {journal} against the linked card.",
                            "Check the separate card for discrepancies in {journal}'s order or incomparable pairs.",
                        )
                    ),
                    RANK,
                    Call("card", card="{result.card}", save_as="copy"),
                    Assistant(("{audit}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "note_saved",
            (
                (
                    DECISION,
                    RANK,
                    Call("note", journal="{journal}", note="{note}", save_as="receipt"),
                    Assistant(
                        ("No cycle. Label note '{receipt.text}': {receipt.status}.",)
                    ),
                ),
            ),
            partial(_cases, cyclic=False),
        ),
        Task(
            "note_withheld",
            (
                (
                    DECISION,
                    RANK,
                    Assistant(("I didn't save a note: {result.cycle} forms a cycle.",)),
                ),
            ),
            partial(_cases, cyclic=True),
        ),
    ),
)
SIMULATIONS = {
    "rank": (direct_case, _rank),
    "card": (direct_case, _card),
    "edges": (direct_case, _edges),
    "roster": (direct_case, _roster),
    "note": (direct_case, _note),
}
