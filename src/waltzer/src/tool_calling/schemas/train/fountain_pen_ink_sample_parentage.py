"""Reconcile a sample vial's physical label and dispensing journal before filing its parent."""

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


_OUTCOMES = ("ready", "held", "filed", "other_lot", "other_pour", "no_label")
_COLORS = (
    "Shale",
    "Fen Green",
    "Night Ferry",
    "Cinder Rose",
    "Copper Rain",
    "Blue Hour",
    "Tern Grey",
    "Mulberry",
)
_SOURCES = (
    "reserve cabinet",
    "front counter",
    "show stock",
    "back bench",
    "sampling cart",
    "returns quarantine",
)
_HOLDS = ("incident review", "stock count", "supervisor lock", "sealed evidence bag")


def _fixtures():
    rng = Random(424839)
    outcomes = list(_OUTCOMES) * 224
    rng.shuffle(outcomes)
    ids = iter(rng.sample(range(0x100000, 0x1000000), len(outcomes) * 8))
    for outcome in outcomes:
        vial, lot, other_lot, pour, other_pour, filed, permit, receipt = (
            f"{next(ids):06X}" for _ in range(8)
        )
        color = rng.choice(_COLORS)
        label = {
            "ink": color,
            "lot": lot,
            "ticket": pour,
            "ml": rng.choice((2, 3, 4, 5)),
        }
        if outcome == "other_lot":
            label["lot"] = other_lot
        elif outcome == "other_pour":
            label["ticket"] = other_pour
        elif outcome == "no_label":
            label[rng.choice(("lot", "ticket"))] = "unreadable"
        ledger = {
            "lot": lot,
            "ticket": pour,
            "station": rng.choice(("A", "B", "C", "D", "E")),
        }
        parent = (
            lot if outcome == "filed" else rng.choice((other_lot, filed, "unfiled"))
        )
        held = rng.choice(_HOLDS) if outcome == "held" else ""
        lots = {
            lot: {
                "ink": color,
                "source": rng.choice(_SOURCES),
                "received": str(rng.randint(3, 40)),
            },
            other_lot: {
                "ink": color,
                "source": rng.choice(_SOURCES),
                "received": str(rng.randint(3, 40)),
            },
        }
        yield vial, (label, ledger, parent, held, permit, receipt, lots, outcome)


_VIALS = dict(_fixtures())
_LOTS = {lot: row for *_, lots, outcome in _VIALS.values() for lot, row in lots.items()}
_PERMITS = {row[4]: vial for vial, row in _VIALS.items()}


def _label(vial):
    return _VIALS[vial][0]


def _ledger(vial):
    return _VIALS[vial][1]


def _lot(lot):
    return _LOTS[lot]


def _preview(vial, lot, ticket):
    label, ledger, parent, held, permit, *_ = _VIALS[vial]
    if any(
        label[key] != value or ledger[key] != value
        for key, value in (("lot", lot), ("ticket", ticket))
    ):
        return {"status": "label and journal do not corroborate this proposal"}
    if parent == lot:
        return {"status": "already filed", "parent": parent}
    if held:
        return {"status": "held", "reason": held}
    return {"status": "eligible", "permit": permit}


def _file(permit):
    vial = _PERMITS.get(permit)
    if vial is None:
        return {"status": "refused"}
    row = _VIALS[vial]
    ledger = row[1]
    if _preview(vial, ledger["lot"], ledger["ticket"]).get("permit") != permit:
        return {"status": "refused"}
    return {"parent": ledger["lot"], "receipt": row[5]}


def _cases(rng, count, *, outcome=None, read_lot=False):
    pool = [
        vial for vial, row in _VIALS.items() if outcome is None or row[-1] == outcome
    ]
    for vial in rng.sample(pool, count):
        _, ledger, _, _, _, _, lots, _ = _VIALS[vial]
        yield {
            "vial": vial,
            "lot": rng.choice(tuple(lots)) if read_lot else ledger["lot"],
            "ticket": ledger["ticket"],
        }


REVIEW = User(
    (
        "File the parent lot for vial {vial} only if its physical label and dispensing journal agree on both the lot and pour ticket, and filing is eligible.",
        "Can you update the parent of {vial}? Do it only when the vial label corroborates the journal's exact lot and ticket and the filing preview clears it.",
        "Reconcile {vial}: use lot and pour ticket, not ink color. File the parent only on label/journal agreement and an eligible preview.",
    )
)
LABEL = Call("label", vial="{vial}", save_as="label")
LEDGER = Call("ledger", vial="{vial}", save_as="journal")
PREVIEW = Call(
    "preview",
    vial="{vial}",
    lot="{journal.lot}",
    ticket="{journal.ticket}",
    save_as="gate",
)


def _review(outcome):
    steps = (REVIEW, LABEL, LEDGER)
    if outcome in ("other_lot", "other_pour", "no_label"):
        reply = (
            "No change. Label lot/ticket: {label.lot}/{label.ticket}; journal: {journal.lot}/{journal.ticket}. "
            "The label does not confirm both values."
        )
    else:
        steps += (PREVIEW,)
        if outcome == "ready":
            steps += (Call("file", permit="{gate.permit}"),)
            reply = "Filed parent {result.parent} for {vial}. Receipt {result.receipt}."
        elif outcome == "held":
            reply = "The label and journal agree on {journal.lot}, but filing is held for {gate.reason}. Nothing changed."
        else:
            reply = "The label and journal agree on {journal.lot}, already filed as the parent. Nothing changed."
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task_id, prompts, call, reply, cases=_cases):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), cases)


VIAL = Parameter(("vial", "sample_ref"))
LOT = Parameter(("lot", "bottle_batch"))
TICKET = Parameter(("ticket", "pour_ref"))
SCHEMA = Schema(
    id="fountain_pen_ink_sample_parentage",
    offer_all_tools=True,
    tools=(
        Tool(
            "label",
            ("read_vial_label", "sample_imprint"),
            (
                "Read the physical vial label.",
                "Transcribe the sample's label, not the journal.",
            ),
            (VIAL,),
        ),
        Tool(
            "ledger",
            ("read_dispense_journal", "find_pour_entry"),
            (
                "Read the dispensing entry for a vial.",
                "Look up the vial's recorded pour ticket and source lot.",
            ),
            (VIAL,),
        ),
        Tool(
            "lot",
            ("read_bottle_intake", "lookup_ink_lot"),
            (
                "Look up a lot's intake and source.",
                "Read stock intake by exact parent lot.",
            ),
            (LOT,),
        ),
        Tool(
            "preview",
            ("preview_parent_filing", "check_parent_update"),
            (
                "Dry-run filing a vial's lot and ticket.",
                "Check eligibility for the proposed parent without saving.",
            ),
            (VIAL, LOT, TICKET),
        ),
        Tool(
            "file",
            ("file_verified_parent", "save_vial_parent"),
            (
                "File the parent using an eligible preview permit.",
                "Apply only the vial parent filing bound to a permit.",
            ),
            (Parameter(("permit", "approval_ref")),),
        ),
    ),
    tasks=(
        *(_review(outcome) for outcome in _OUTCOMES),
        _read(
            "label_only",
            (
                "Transcribe the label on vial {vial}.",
                "What is physically printed on {vial}?",
                "Read {vial}'s label, not the journal.",
            ),
            LABEL,
            "{label.ink}, {label.ml} mL; lot {label.lot}, pour ticket {label.ticket}.",
        ),
        _read(
            "journal_only",
            (
                "Show the dispensing entry for {vial}.",
                "What pour did the bench log for {vial}?",
                "Pull the journal lot, ticket and station for vial {vial}.",
            ),
            LEDGER,
            "Journal: lot {journal.lot}, ticket {journal.ticket}, station {journal.station}.",
        ),
        _read(
            "intake_only",
            (
                "Where did ink lot {lot} enter stock?",
                "Read the stock intake for exact lot {lot}.",
                "Look up source and bottle count for lot {lot}.",
            ),
            Call("lot", lot="{lot}"),
            "{result.ink}: {result.received} bottles from {result.source}.",
            partial(_cases, read_lot=True),
        ),
        _read(
            "preview_only",
            (
                "Dry-run filing {lot} on {vial} with ticket {ticket}. Don't save.",
                "Would {vial} accept lot {lot} under pour {ticket}? Preview only.",
                "Check parent filing for vial {vial}, lot {lot}, ticket {ticket}; no update.",
            ),
            Call("preview", vial="{vial}", lot="{lot}", ticket="{ticket}"),
            "Preview: {result.status}. Nothing changed.",
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("label", _label),
        ("ledger", _ledger),
        ("lot", _lot),
        ("preview", _preview),
        ("file", _file),
    )
}
