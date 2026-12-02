"""Partition bookmark proofs without treating an old sign-off as current coverage."""

import random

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


def _records():
    rng = random.Random(82011)
    for batch_no, card_no in zip(
        rng.sample(range(10000, 99999), 640), rng.sample(range(10000, 99999), 640)
    ):
        batch, card = f"B{batch_no}", f"C{card_no}"
        sheets = [f"S{n}" for n in rng.sample(range(101, 999), rng.randint(3, 6))]
        checked = rng.sample(sheets, rng.randint(1, len(sheets)))
        observations = {
            sheet: rng.choice(("approved", "defective")) for sheet in checked
        }
        prior = rng.choice(("none", "superseded"))
        intake = len(sheets) + rng.choice((-1, 0, 0, 1))
        yield batch, (card, sheets, observations, prior, intake)


_BATCHES = dict(_records())
_CARDS = {record[0]: batch for batch, record in _BATCHES.items()}


def _list(values):
    return ", ".join(values) or "none"


def _manifest(batch):
    card, sheets, _, _, _ = _BATCHES[batch]
    return {"sheets": _list(sheets), "count": len(sheets), "card": card}


def _sample(card):
    observations = _BATCHES[_CARDS[card]][2]
    return {
        "seen": _list(f"{sheet} {verdict}" for sheet, verdict in observations.items())
    }


def _history(batch):
    return {"prior_signoff": _BATCHES[batch][3], "applies_to_current_batch": "no"}


def _partition(batch, card):
    active, sheets, _, prior, _ = _BATCHES[batch]
    if card != active:
        raise ValueError("Card is not the current sample for this batch")
    observations = _BATCHES[_CARDS[card]][2]
    return {
        "approved": _list(s for s in sheets if observations.get(s) == "approved"),
        "defective": _list(s for s in sheets if observations.get(s) == "defective"),
        "unobserved": _list(s for s in sheets if s not in observations),
        "prior_signoff": prior,
    }


def _intake(batch):
    _, sheets, _, _, intake = _BATCHES[batch]
    return {"count": intake, "check": "agree" if len(sheets) == intake else "disagree"}


def _cases(rng, count):
    for batch in rng.sample(tuple(_BATCHES), count):
        yield {"batch": batch, "card": _BATCHES[batch][0]}


BATCH = Parameter(("batch", "proof_lot"))
CARD = Parameter(("card", "sample_ticket"))
MANIFEST = Call("manifest", batch="{batch}", save_as="roster")

SIMULATIONS = {
    "manifest": (direct_case, _manifest),
    "sample": (direct_case, _sample),
    "history": (direct_case, _history),
    "partition": (direct_case, _partition),
    "intake": (direct_case, _intake),
}

SCHEMA = Schema(
    id="bookmark_print_proof_batch_exception_partition",
    offer_all_tools=True,
    tools=(
        Tool(
            "manifest",
            ("proof_manifest", "list_lot_sheets"),
            (
                "Read the lot's sheet roster and linked sample card.",
                "Find registered proof IDs and the active QA card.",
            ),
            (BATCH,),
        ),
        Tool(
            "sample",
            ("read_sample_card", "spot_check_rows"),
            (
                "Read verdicts actually entered on a sample card.",
                "List only observations on a named QA ticket.",
            ),
            (CARD,),
        ),
        Tool(
            "history",
            ("signoff_history", "archived_approval"),
            (
                "Look up the lot's previous sign-off status.",
                "Check whether an archived approval still applies.",
            ),
            (BATCH,),
        ),
        Tool(
            "partition",
            ("split_proof_exceptions", "join_roster_to_sample"),
            (
                "Use the batch and current card to split approved, defective, and unseen sheets.",
                "Reconcile roster IDs with the active spot-check card; exclude prior sign-off.",
            ),
            (BATCH, CARD),
        ),
        Tool(
            "intake",
            ("intake_tally", "compare_received_count"),
            (
                "Read the independent receiving count and compare it with the roster.",
                "Check the manifest total against the intake tally.",
            ),
            (BATCH,),
        ),
    ),
    tasks=(
        Task(
            "triage",
            (
                (
                    User(
                        (
                            "Split bookmark proof lot {batch} into approved, defective and unobserved IDs.",
                            "For {batch}, which sheets passed, failed or never got checked? Use current evidence only.",
                            "Give me the three-way QA breakdown for {batch}; don't carry forward old sign-off.",
                        )
                    ),
                    MANIFEST,
                    Call("partition", batch="{batch}", card="{roster.card}"),
                    Assistant(
                        (
                            "Approved: {result.approved}. Defective: {result.defective}. Unobserved: {result.unobserved}. Prior sign-off: {result.prior_signoff}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "sample_only",
            (
                (
                    User(
                        (
                            "Read the recorded sheet verdicts on card {card}, not the whole lot.",
                            "What did the spot checker actually write on {card}?",
                            "Show the sampled observations from ticket {card} without filling in missing sheets.",
                        )
                    ),
                    Call("sample", card="{card}"),
                    Assistant(("Observed: {result.seen}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "old_signoff",
            (
                (
                    User(
                        (
                            "Is there a previous sign-off for {batch}, and does it still apply?",
                            "Check the approval archive for proof lot {batch}.",
                            "Was {batch} signed off earlier? I need the archival status only.",
                        )
                    ),
                    Call("history", batch="{batch}"),
                    Assistant(
                        (
                            "Prior sign-off: {result.prior_signoff}. Applies to the current batch: {result.applies_to_current_batch}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_is_not_clearance",
            (
                (
                    User(
                        (
                            "Check the registered sheet count for {batch}. Can that count alone clear the lot?",
                            "How many sheets are listed for {batch}? Would that number alone justify signing it off?",
                            "Look up the roster total for {batch}; I only have that as evidence for approval.",
                        )
                    ),
                    MANIFEST,
                    Assistant(
                        (
                            "{roster.count} sheets are registered. A roster count alone cannot clear them.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_intake",
            (
                (
                    User(
                        (
                            "Does the receiving tally for {batch} agree with the registered count?",
                            "Cross-check intake and manifest totals for proof lot {batch}.",
                            "Was {batch} received in the same quantity as its roster shows? Give me the counts.",
                        )
                    ),
                    MANIFEST,
                    Call("intake", batch="{batch}"),
                    Assistant(
                        (
                            "Manifest: {roster.count}. Intake: {result.count}. The counts {result.check}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
