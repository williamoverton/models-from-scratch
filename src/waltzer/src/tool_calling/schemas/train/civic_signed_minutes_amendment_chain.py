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


DECISIONS = ("lighting", "benches")


def _fixtures():
    rng = Random(31984)
    modes = [
        "complete",
        "missing_first",
        "missing_second",
        "wrong_predecessor",
        "index_conflict",
        "unchanged",
    ] * 160
    packets = rng.sample(range(1000, 10000), len(modes))
    references = rng.sample(range(10000, 100000), 2 * len(modes))
    rng.shuffle(modes)
    originals, index, slips, leaves, focus = {}, {}, {}, {}, {}
    for i, (number, mode) in enumerate(zip(packets, modes, strict=True)):
        minutes = f"M-{number}"
        first, second = f"A-{references[2 * i]}", f"A-{references[2 * i + 1]}"
        page1, page2 = map(str, rng.sample(range(2, 25), 2))
        decision, other = rng.sample(DECISIONS, 2)
        site = rng.choice(
            (
                "east gate",
                "river walk",
                "market square",
                "south entrance",
                "playground",
                "pavilion",
            )
        )
        dim, off = sorted(rng.sample(range(8, 12), 2))
        seats, revised = rng.sample(("two", "three", "four", "five"), 2)
        originals[minutes] = (
            f"Keep lamps on at the {site} until midnight.",
            f"Retain the benches at the {site}.",
        )
        replacements = {
            "lighting": (
                f"Dim the lamps at the {site} after {dim} pm.",
                f"Switch off the lamps at the {site} at {off} pm.",
            ),
            "benches": (
                f"Install {seats} benches at the {site}.",
                f"Keep {revised} benches at the {site}.",
            ),
        }

        target1 = other if mode in ("index_conflict", "unchanged") else decision
        unrelated = mode in ("complete", "missing_first") and rng.choice((False, True))
        target2 = other if unrelated or mode == "unchanged" else decision
        predecessor = (
            minutes
            if unrelated or mode in ("wrong_predecessor", "index_conflict")
            else first
        )
        entries = [
            (first, decision if mode == "index_conflict" else target1),
            (second, target2),
        ]
        if unrelated:
            rng.shuffle(entries)
        index[minutes] = tuple(entries)
        slips[first] = (target1, minutes, page1, replacements[target1][0])
        slips[second] = (target2, predecessor, page2, replacements[target2][1])
        leaves[minutes] = {"1", page1, page2}
        if mode == "missing_first":
            leaves[minutes].remove(page1)
        elif mode == "missing_second":
            leaves[minutes].remove(page2)
        focus[minutes] = decision
    return originals, index, slips, leaves, focus


ORIGINALS, INDEX, SLIPS, LEAVES, _FOCUS = _fixtures()


def _index(minutes):
    return "; ".join(f"{slip}: {decision}" for slip, decision in INDEX[minutes])


def _slip(slip):
    decision, predecessor, page, clause = SLIPS[slip]
    return f"{decision}; amends {predecessor}; cites leaf {page}. {clause}"


def _leaf(minutes, page):
    status = (
        "listed in the scan inventory"
        if page in LEAVES[minutes]
        else "not listed in the scan inventory"
    )
    return f"Leaf {page} is {status}."


def _review(minutes, decision):
    current = minutes
    clause = ORIGINALS[minutes][DECISIONS.index(decision)]
    for slip, indexed in INDEX[minutes]:
        target, predecessor, page, replacement = SLIPS[slip]
        if decision not in (indexed, target):
            continue
        if indexed != target:
            return {
                "finding": f"Index and slip {slip} disagree on the decision; stop at {current}."
            }
        if predecessor != current:
            return {
                "finding": f"Slip {slip} names {predecessor}, not {current}, as predecessor; the chain is unresolved."
            }
        if page not in LEAVES[minutes]:
            return {
                "finding": f"Slip {slip} cites unlisted leaf {page}; stop at {current}.",
                "missing_leaf": page,
            }
        current, clause = slip, replacement
    if current == minutes:
        return {
            "finding": f"No indexed slip changes {decision}. The original packet says: {clause}"
        }
    return {"finding": f"The indexed chain ends at {current}: {clause}"}


def _queue(minutes, page):
    if page in LEAVES[minutes] or not any(
        SLIPS[slip][2] == page for slip, _ in INDEX[minutes]
    ):
        return "No retrieval request added: this is not an unlisted cited leaf."
    return f"Added a local retrieval request for {minutes}, leaf {page}. The minutes were not changed."


def _cases(rng, count, missing=None):
    options = [
        (minutes, decision)
        for minutes, decision in _FOCUS.items()
        if missing is None or ("missing_leaf" in _review(minutes, decision)) == missing
    ]
    for minutes, decision in rng.sample(options, count):
        slip, _ = rng.choice(INDEX[minutes])
        page = SLIPS[slip][2]
        yield {"minutes": minutes, "decision": decision, "slip": slip, "page": page}


MINUTES = Parameter(("minutes", "minute_packet"))
SLIP = Parameter(("slip", "amendment_ref"))
PAGE = Parameter(("page", "leaf_number"))
DECISION = Parameter(("decision", "agenda_item"))
REVIEW = Call("review", save_as="chain", minutes="{minutes}", decision="{decision}")
RETRIEVE_IF_MISSING = User(
    (
        "Trace the {decision} decision in {minutes}. Request retrieval only if the chain stops at an unlisted cited leaf.",
        "For {minutes} and {decision}, check which amendment applies. If a cited leaf blocks the chain because it isn't in the scan inventory, queue that leaf for retrieval.",
        "Can you follow {decision} through the amendments to {minutes}? Add a retrieval request for the blocking leaf only if it isn't listed.",
    )
)

SCHEMA = Schema(
    id="civic_signed_minutes_amendment_chain",
    tools=(
        Tool(
            "index",
            ("list_minute_amendments", "read_clerk_cross_index"),
            (
                "List indexed amendment slips in order for a minute packet.",
                "Read the clerk's targets and slip references.",
            ),
            (MINUTES,),
        ),
        Tool(
            "slip",
            ("read_amendment_slip", "open_slip_transcription"),
            (
                "Read the transcribed decision, predecessor, cited leaf and clause.",
                "Look up one amendment slip's wording and references.",
            ),
            (SLIP,),
        ),
        Tool(
            "leaf",
            ("lookup_minute_leaf", "check_scanned_leaf"),
            (
                "Check whether a leaf is listed in the digitization inventory.",
                "Read inventory presence for one numbered leaf.",
            ),
            (MINUTES, PAGE),
        ),
        Tool(
            "review",
            ("trace_decision_amendments", "compare_decision_chain"),
            (
                "Compare the clerk index and slips; stop on conflicts or unlisted cited leaves.",
                "Follow supersession for one decision using slip text and scan holdings.",
            ),
            (MINUTES, DECISION),
        ),
        Tool(
            "queue",
            ("request_minute_leaf", "queue_leaf_retrieval"),
            (
                "Add a local retrieval request for an unlisted leaf.",
                "Queue a cited leaf for retrieval without altering the minutes.",
            ),
            (MINUTES, PAGE),
        ),
    ),
    tasks=(
        Task(
            "amendment_index",
            (
                (
                    User(
                        (
                            "List the clerk's amendment entries for {minutes}.",
                            "Which slips are indexed against {minutes}, in order?",
                            "Pull the amendment cross-index for {minutes}.",
                        )
                    ),
                    Call("index", minutes="{minutes}"),
                    Assistant(("The clerk's index lists {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_slip",
            (
                (
                    User(
                        (
                            "What does slip {slip} say it changes?",
                            "Read me the clause and references on {slip}.",
                            "Open {slip} and tell me which earlier record it names and what it says.",
                        )
                    ),
                    Call("slip", slip="{slip}"),
                    Assistant(("The transcription reads: {result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scan_presence",
            (
                (
                    User(
                        (
                            "Is leaf {page} of {minutes} on the scan inventory?",
                            "Check the scan listing for {minutes}, leaf {page}.",
                            "Do the scanned holdings list page {page} under {minutes}?",
                        )
                    ),
                    Call("leaf", minutes="{minutes}", page="{page}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "decision_chain",
            (
                (
                    User(
                        (
                            "Which amendment applies to the {decision} decision in the local records for {minutes}?",
                            "Compare the index and slips for {minutes}, just the {decision} decision.",
                            "Read through the supersession chain for {decision} in {minutes}; stop at any unresolved reference.",
                        )
                    ),
                    REVIEW,
                    Assistant(("{chain.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "retrieve_blocking_leaf",
            (
                (
                    RETRIEVE_IF_MISSING,
                    REVIEW,
                    Call("queue", minutes="{minutes}", page="{chain.missing_leaf}"),
                    Assistant(("{chain.finding} {result}",)),
                ),
            ),
            partial(_cases, missing=True),
        ),
        Task(
            "no_retrieval_needed",
            (
                (
                    RETRIEVE_IF_MISSING,
                    REVIEW,
                    Assistant(("{chain.finding} No retrieval request was added.",)),
                ),
            ),
            partial(_cases, missing=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "slip": (direct_case, _slip),
    "leaf": (direct_case, _leaf),
    "review": (direct_case, _review),
    "queue": (direct_case, _queue),
}
