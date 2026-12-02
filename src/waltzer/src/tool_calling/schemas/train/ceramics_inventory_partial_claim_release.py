"""Release only evidenced quantities from one ceramics inventory claim."""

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


def _fixtures():
    rng = Random(112403)
    projects = (
        "Library mosaics",
        "Open studio",
        "Junior tiles",
        "Planter class",
        "Sample wall",
        "Market display",
    )
    items = (
        "test tiles",
        "tags",
        "bisque rings",
        "tray blanks",
        "pendants",
        "sample discs",
    )
    conditions = (
        list(
            product(
                (False, True),
                ("none", "some", "all"),
                (False, True),
                (False, True),
                (False, True),
            )
        )
        * 192
    )
    rng.shuffle(conditions)
    refs = iter(rng.sample(range(0x10000, 0x100000), len(conditions) * 5))
    claims, notes, journal, requests = {}, {}, {}, {}
    for owned, coverage, note_matches, leaves_balance, agrees in conditions:
        claim, note, foreign, partial_receipt, full_receipt = (
            f"{next(refs):05X}" for _ in range(5)
        )
        project, other_project = rng.sample(projects, 2)
        requested = rng.randint(3, 24)
        remaining = requested + (rng.randint(1, 18) if leaves_balance else 0)
        ceiling = {
            "none": rng.randint(1, requested - 1),
            "some": rng.randint(requested, max(requested, remaining - 1)),
            "all": remaining + rng.randint(0, 5),
        }[coverage]
        claims[claim] = {
            "project": project if owned else other_project,
            "held": remaining,
            "item": rng.choice(items),
        }
        notes[note] = {"claim": claim if note_matches else foreign, "cleared": ceiling}
        # The inventory projection is independent of the command's release receipt.
        journal[partial_receipt] = {
            "claim": claim,
            "held": remaining - requested + (0 if agrees else rng.randint(1, 3)),
        }
        journal[full_receipt] = {
            "claim": claim,
            "held": 0 if agrees else rng.randint(1, 4),
        }
        requests[claim] = (project, requested, note, partial_receipt, full_receipt)
    return claims, notes, journal, requests


_CLAIMS, _NOTES, _JOURNAL, _REQUESTS = _fixtures()


def _claim(claim):
    return _CLAIMS[claim]


def _note(note):
    return _NOTES[note]


def _journal(receipt):
    return _JOURNAL[receipt]


def _block_reason(claim, project, note, quantity, *, full):
    row, evidence = _CLAIMS[claim], _NOTES[note]
    held, target, ceiling = row["held"], evidence["claim"], evidence["cleared"]
    if row["project"] != project:
        return f"the claim belongs to {row['project']}, not {project}"
    if target != claim:
        return f"note {note} clears claim {target}, not {claim}"
    if full and quantity != held:
        return f"the current held balance is {held}, not {quantity}"
    if not full and not 0 < quantity < held:
        return f"{quantity} would not be a partial release from {held} held"
    if ceiling < quantity:
        return f"the note clears {ceiling}, below the {quantity} needed"
    return ""


def _release(claim, project, note, quantity, *, full):
    if isinstance(quantity, str):
        try:
            quantity = int(quantity)
        except ValueError:
            return {"status": "refused"}
    _, requested, expected_note, partial_receipt, full_receipt = _REQUESTS[claim]
    held = _CLAIMS[claim]["held"]
    expected_quantity = held if full else requested
    # Each fixture receipt has a journal entry for only its recorded release quantity.
    if (
        type(quantity) is not int
        or quantity != expected_quantity
        or note != expected_note
    ):
        return {"status": "refused"}
    if _block_reason(claim, project, note, quantity, full=full):
        return {"status": "refused"}
    return {
        "receipt": full_receipt if full else partial_receipt,
        "remaining": held - quantity,
    }


def _partial_release(claim, project, note, quantity):
    return _release(claim, project, note, quantity, full=False)


def _complete_release(claim, project, note, quantity):
    return _release(claim, project, note, quantity, full=True)


def _cases(rng, count, *, full=False, outcome=None, journal_only=False):
    population = []
    for claim, (
        project,
        quantity,
        note,
        partial_receipt,
        full_receipt,
    ) in _REQUESTS.items():
        held = _CLAIMS[claim]["held"]
        release_qty = held if full else quantity
        reason = _block_reason(claim, project, note, release_qty, full=full)
        receipt = full_receipt if full else partial_receipt
        if reason:
            route = "blocked"
        elif _JOURNAL[receipt]["held"] != held - release_qty:
            route = "unverified"
        else:
            route = "verified"
        if (outcome is None or route == outcome) and (not journal_only or not reason):
            population.append(
                {
                    "claim": claim,
                    "project": project,
                    "note": note,
                    "quantity": quantity,
                    "receipt": receipt,
                    "reason": reason,
                }
            )
    return rng.sample(population, count)


CLAIM = Parameter(("claim", "hold_ref"))
PROJECT = Parameter(("project", "owning_project"))
NOTE = Parameter(("note", "release_clearance"))
QTY = Parameter(("quantity", "pieces_to_release"))
RECEIPT = Parameter(("receipt", "release_event"))
READ_CLAIM = Call("claim", claim="{claim}", save_as="hold")
READ_NOTE = Call("note", note="{note}", save_as="clearance")
PARTIAL = User(
    (
        "For {project}, release exactly {quantity} pieces from claim {claim}, leaving the rest held, only if note {note} covers them and the claim is ours. Check the inventory afterward.",
        "If claim {claim} belongs to {project} and {note} authorizes enough, free {quantity} pieces without closing the claim. Verify the remaining hold.",
        "Part-release request for {project}: only {quantity} pieces from {claim}, with some left held, if clearance {note} applies and covers that amount. Read back the balance.",
    )
)
FULL = User(
    (
        "Close claim {claim} for {project} by freeing everything still held, only if the claim is ours and note {note} covers the entire remainder. Verify the balance.",
        "For {project}, release all remaining pieces on {claim} if confirmed for this project and fully authorized by {note}. No partial release. Check the inventory afterward.",
        "If {note} clears the whole balance of {claim} and {project} owns it, remove the hold entirely. Verify it afterward; don't release just part of it.",
    )
)


def _release_trace(full, outcome):
    start = (FULL if full else PARTIAL, READ_CLAIM, READ_NOTE)
    if outcome == "blocked":
        return (*start, Assistant(("Nothing released: {reason}.",)))
    quantity = "{hold.held}" if full else "{quantity}"
    end = (
        *start,
        Call(
            "complete" if full else "partial",
            claim="{claim}",
            project="{project}",
            note="{note}",
            quantity=quantity,
            save_as="release",
        ),
        Call("journal", receipt="{release.receipt}", save_as="entry"),
    )
    if outcome == "unverified":
        return (
            *end,
            Assistant(
                (
                    "The release receipt shows {release.remaining} still held, but inventory shows {entry.held} for {entry.claim}. I can't verify the new balance.",
                )
            ),
        )
    if full:
        return (
            *end,
            Assistant(
                (
                    "Released all {hold.held} pieces from {entry.claim}. Inventory confirms none remain held.",
                )
            ),
        )
    return (
        *end,
        Assistant(
            (
                "Released {quantity} pieces from {entry.claim}. Inventory confirms {entry.held} still held; the claim remains open.",
            )
        ),
    )


SIMULATIONS = {
    "claim": (direct_case, _claim),
    "note": (direct_case, _note),
    "partial": (direct_case, _partial_release),
    "complete": (direct_case, _complete_release),
    "journal": (direct_case, _journal),
}

SCHEMA = Schema(
    id="ceramics_inventory_partial_claim_release",
    offer_all_tools=True,
    tools=(
        Tool(
            "claim",
            ("read_inventory_claim", "get_project_hold"),
            (
                "Read a claim's owner, item, and held quantity.",
                "Look up a project reservation and its current balance.",
            ),
            (CLAIM,),
        ),
        Tool(
            "note",
            ("read_release_clearance", "get_claim_release_note"),
            (
                "Read the claim and piece limit covered by a release note.",
                "Find a note's scoped inventory authorization.",
            ),
            (NOTE,),
        ),
        Tool(
            "partial",
            ("release_some_held_pieces", "reduce_inventory_claim"),
            (
                "Free a specified quantity and leave a positive hold.",
                "Reduce an authorized claim without closing it.",
            ),
            (CLAIM, PROJECT, NOTE, QTY),
        ),
        Tool(
            "complete",
            ("release_entire_claim", "close_inventory_hold"),
            (
                "Free the claim's entire authorized remaining balance.",
                "Close one hold by releasing all remaining pieces.",
            ),
            (CLAIM, PROJECT, NOTE, QTY),
        ),
        Tool(
            "journal",
            ("read_release_inventory", "get_release_balance_entry"),
            (
                "Read the projected held balance by release receipt.",
                "Find what the inventory journal shows after a release.",
            ),
            (RECEIPT,),
        ),
    ),
    tasks=(
        *(
            Task(
                f"{'full' if full else 'partial'}_{outcome}",
                (_release_trace(full, outcome),),
                partial(_cases, full=full, outcome=outcome),
            )
            for full, outcome in product(
                (False, True), ("blocked", "unverified", "verified")
            )
        ),
        Task(
            "claim_balance",
            (
                (
                    User(
                        (
                            "Read the owner, item and amount still held on claim {claim}.",
                            "What stock does {claim} hold and for which project?",
                            "Show the current reservation {claim} without releasing any pieces.",
                        )
                    ),
                    READ_CLAIM,
                    Assistant(
                        ("{hold.project} holds {hold.held} {hold.item} on {claim}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "clearance_scope",
            (
                (
                    User(
                        (
                            "What claim and how many pieces does release note {note} cover?",
                            "Look up the limit on {note}; don't release anything.",
                            "Which inventory hold is named on clearance {note}, and what's the authorized quantity?",
                        )
                    ),
                    READ_NOTE,
                    Assistant(
                        (
                            "{note} clears up to {clearance.cleared} pieces from {clearance.claim}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt_balance",
            (
                (
                    User(
                        (
                            "For receipt {receipt}, what's the inventory journal's remaining hold?",
                            "Read back the claim and balance indexed by release receipt {receipt}.",
                            "Find the held quantity shown in the journal for release {receipt}, with no new release.",
                        )
                    ),
                    Call("journal", receipt="{receipt}", save_as="entry"),
                    Assistant(
                        (
                            "The journal for {receipt} shows {entry.held} held on {entry.claim}.",
                        )
                    ),
                ),
            ),
            partial(_cases, journal_only=True),
        ),
    ),
)
