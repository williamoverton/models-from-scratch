"""Allocate fictional library coupon slots without crediting an activity twice."""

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


TAGS = ("reading", "audio", "visit", "workshop", "review")
SLOTS = "ABC"


def _assign(slots, entries, *, reverse=False):
    ordered = sorted(entries.items(), reverse=reverse)
    choices = [
        tuple(key for key, tag in ordered if tag in allowed) + ("-",)
        for allowed in slots
    ]
    best = ("-",) * len(slots)
    covered = full = 0
    for candidate in product(*choices):
        used = [key for key in candidate if key != "-"]
        if len(set(used)) != len(used):
            continue
        if len(used) > covered:
            best, covered = candidate, len(used)
        full += len(used) == len(slots)
    return "/".join(best), len(slots) - covered, full


def _records():
    rng = Random(60175)
    for ref in rng.sample(range(10000, 99000), 384):
        a, b, c, d, e = rng.sample(TAGS, len(TAGS))
        slots = ((a, b), (a, c), rng.choice(((b, d), (a, d), (c, d))))
        # Some ledgers cover each slot separately but have too few distinct witnesses.
        tags = rng.choice(
            (
                (a, b),
                (a, a, e),
                (a, b, c),
                (a, c, d),
                (a, a, b, d),
                (b, c, c, d, e),
                (a, b, d, e),
            )
        )
        entries = dict(zip(rng.sample("JKLMNPQRSTUV", len(tags)), tags))
        # Approval can choose a different valid witness from the solver's suggestion.
        approved, _, full = _assign(slots, entries, reverse=rng.choice((False, True)))
        if not full:
            yield str(ref), (slots, entries, "none", "none")
            continue
        # The export is a separate saved receipt, possibly reordered or truncated.
        delivered = approved.split("/")
        transfer = rng.choice(("exact", "exact", "different witness", "truncated"))
        if transfer == "different witness":
            delivered = _assign(slots, entries, reverse=rng.choice((False, True)))[
                0
            ].split("/")
        elif transfer == "truncated":
            delivered[rng.randrange(3)] = "-"
        yield f"{ref}", (slots, entries, approved, "/".join(delivered))


RECORDS = dict(_records())


def terms(record):
    slots, _, _, _ = RECORDS[record]
    return {slot: " or ".join(allowed) for slot, allowed in zip(SLOTS, slots)}


def activities(record):
    _, entries, _, _ = RECORDS[record]
    return entries


def match(record):
    slots, entries, _, _ = RECORDS[record]
    witness, missing, complete = _assign(slots, entries)
    return {"A/B/C": witness, "missing": missing, "complete": complete}


def stage(record, witness):
    slots, entries, _, _ = RECORDS[record]
    keys = witness.split("/")
    if (
        len(keys) != len(slots)
        or len(set(keys)) != len(slots)
        or not all(entries.get(key) in allowed for key, allowed in zip(keys, slots))
    ):
        return {"status": "refused: incomplete or reused evidence"}
    return {"status": "staged", "draft": f"W{record}"}


def verify(record):
    _, _, approved, delivered = RECORDS[record]
    return {
        "approved": approved,
        "exported": delivered,
        "finding": "match" if approved == delivered else "mismatch",
    }


def cases(rng, count, *, ready=None):
    refs = [
        ref for ref in RECORDS if ready is None or bool(match(ref)["complete"]) == ready
    ]
    for ref in rng.choices(refs, k=count):
        yield {"record": ref}


REF = Parameter(("record", "coupon_file"))
MATCH = Call("match", record="{record}")
STAGE = User(
    (
        "For {record}, stage the suggested coupon witness only if distinct activities fill all slots.",
        "Check {record} and put its best witness in a draft only if no slot is missing.",
        "Stage a witness for {record} if it covers the whole coupon without reusing an activity.",
    )
)

SCHEMA = Schema(
    id="library_coupon_evidence_nonreusable_witness",
    tools=(
        Tool(
            "terms",
            ("coupon_slots", "promotion_predicates"),
            (
                "Read the allowed activity types for each coupon slot.",
                "Look up the promotion's slot rules.",
            ),
            (REF,),
        ),
        Tool(
            "activities",
            ("list_coupon_events", "coupon_activity_ledger"),
            (
                "Read logged activity IDs and types.",
                "List evidence without allocating it to slots.",
            ),
            (REF,),
        ),
        Tool(
            "match",
            ("match_distinct_events", "solve_coupon_witness"),
            (
                "Find a best distinct assignment in A/B/C order; '-' means empty.",
                "Match activities without reuse; return one best A/B/C witness and the number of full assignments.",
            ),
            (REF,),
        ),
        Tool(
            "stage",
            ("stage_coupon_witness", "draft_coupon_claim"),
            (
                "Stage a complete witness in A/B/C order; issue nothing.",
                "Create a local draft from a full slash-delimited A/B/C assignment.",
            ),
            (REF, Parameter(("witness", "slot_assignment"))),
        ),
        Tool(
            "verify",
            ("verify_coupon_export", "audit_witness_delivery"),
            (
                "Compare the approved A/B/C list with the export receipt.",
                "Reconcile approval and delivered witness records.",
            ),
            (REF,),
        ),
    ),
    tasks=(
        Task(
            "rules",
            (
                (
                    User(
                        (
                            "What counts for each coupon slot on {record}?",
                            "Open the slot rules for {record}.",
                            "List the accepted activity types by slot for {record}. Don't check the ledger.",
                        )
                    ),
                    Call("terms", record="{record}"),
                    Assistant(("A: {result.A}. B: {result.B}. C: {result.C}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "ledger",
            (
                (
                    User(
                        (
                            "Show the activity IDs and types logged for {record}, without matching them.",
                            "Which events are on file for {record}? Just the evidence list.",
                            "Open the raw activity ledger on {record}; leave its slots alone.",
                        )
                    ),
                    Call("activities", record="{record}"),
                    Assistant(("Logged activities: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "feasibility",
            (
                (
                    User(
                        (
                            "Can {record} fill A/B/C with distinct activities? Show a best assignment and count the full options.",
                            "Find a no-reuse coupon match for {record}, and tell me how many full matches exist.",
                            "For {record}, show the best allocation and how many complete allocations are available. No draft.",
                        )
                    ),
                    MATCH,
                    Assistant(
                        (
                            "Best A/B/C: {result.A/B/C} (- is unfilled). Missing slots: {result.missing}; full assignments: {result.complete}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "stage_complete",
            (
                (
                    STAGE,
                    MATCH,
                    Call(
                        "stage",
                        record="{record}",
                        witness="{result.A/B/C}",
                        save_as="draft",
                    ),
                    Assistant(
                        (
                            "Staged {draft.draft} with A/B/C witness {result.A/B/C}; nothing issued.",
                        )
                    ),
                ),
            ),
            partial(cases, ready=True),
        ),
        Task(
            "stage_short",
            (
                (
                    STAGE,
                    MATCH,
                    Assistant(
                        (
                            "A/B/C best effort: {result.A/B/C}. {result.missing} slot(s) unfilled, so I didn't stage a draft.",
                        )
                    ),
                ),
            ),
            partial(cases, ready=False),
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Did the exported witness for {record} match the approval?",
                            "Audit approval against the export receipt for {record}.",
                            "Check {record} for changes between the approved slot assignment and the delivered one.",
                        )
                    ),
                    Call("verify", record="{record}"),
                    Assistant(
                        (
                            "{result.finding}: approved {result.approved}; exported {result.exported} (A/B/C).",
                        )
                    ),
                ),
            ),
            partial(cases, ready=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "terms": (direct_case, terms),
    "activities": (direct_case, activities),
    "match": (direct_case, match),
    "stage": (direct_case, stage),
    "verify": (direct_case, verify),
}
