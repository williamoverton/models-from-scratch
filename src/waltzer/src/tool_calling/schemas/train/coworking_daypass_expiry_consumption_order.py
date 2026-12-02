"""Allocate fictional pass debits by expiry and correct only the named posting."""

from collections import Counter
from datetime import date, timedelta
from functools import partial
from itertools import islice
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


RULE = "Spend through expiry day, earliest expiry first; ties by lot label."


def _allocation(day, units, lots):
    applied = []
    for label, expiry, balance in sorted(lots, key=lambda lot: (lot[1], lot[0])):
        if expiry >= day and units:
            take = min(balance, units)
            if take:
                applied.append((label, take))
                units -= take
    return tuple(applied), units


def _lines(applied):
    return ", ".join(f"{label}:{units}" for label, units in applied) or "none"


def _records():
    rng = Random(82430)
    alphabet = rng.sample(range(1000, 10000), 3 * 480)
    for i in range(0, len(alphabet), 3):
        event, basis, posting = (
            f"{kind}{n}" for kind, n in zip("EBP", alphabet[i : i + 3], strict=True)
        )
        day = date(2026, rng.randint(1, 12), rng.randint(8, 20))
        units = rng.randint(1, 7)
        offsets = (rng.choice((-2, 0, 1)), rng.randint(1, 3), rng.randint(1, 5))
        lots = tuple(
            (label, day + timedelta(days=offset), rng.randint(1, 4))
            for label, offset in zip(rng.sample("ABCDEFGH", 3), offsets, strict=True)
        )
        # The posting is a separately filed observation. Some clerks debited
        # the latest lot first, independently of the current allocation rule.
        reverse = rng.random() < 0.5
        eligible = sorted(
            (
                (expiry, label, balance)
                for label, expiry, balance in lots
                if expiry >= day
            ),
            reverse=reverse,
        )
        drawn = (label for _, label, balance in eligible for _ in range(balance))
        posted = Counter(islice(drawn, units))
        yield (
            event,
            (
                basis,
                posting,
                day,
                units,
                lots,
                tuple(posted.items()),
                rng.choice((True, True, False)),
            ),
        )


EVENTS = dict(_records())
BY_BASIS = {record[0]: event for event, record in EVENTS.items()}


def _opening(event):
    _, _, day, _, lots, _, _ = EVENTS[event]
    return {
        "as_of": str(day),
        "lots": "; ".join(f"{label} {expiry} ×{qty}" for label, expiry, qty in lots),
    }


def _debit(event):
    basis, _, day, units, _, _, _ = EVENTS[event]
    return {"basis": basis, "day": str(day), "units": units}


def _preview(basis):
    _, _, day, units, lots, _, _ = EVENTS[BY_BASIS[basis]]
    applied, remainder = _allocation(day, units, lots)
    return {
        "rule": RULE,
        "lots": ", ".join(
            f"{label}:{(expiry - day).days:+d}d/{qty}" for label, expiry, qty in lots
        ),
        "take": _lines(applied),
        "unfunded": remainder,
    }


def _receipt(event):
    _, posting, _, _, _, posted, editable = EVENTS[event]
    return {"posting": posting, "take": _lines(posted), "editable": editable}


def _outcome(event):
    _, _, day, units, lots, posted, editable = EVENTS[event]
    expected, _ = _allocation(day, units, lots)
    if dict(expected) == dict(posted):
        return "matches"
    return "correctable" if editable else "locked"


def _correct(posting, basis, take):
    event = BY_BASIS[basis]
    if (
        _receipt(event)["posting"] != posting
        or _outcome(event) != "correctable"
        or _preview(basis)["take"] != take
    ):
        return {"status": "not corrected"}
    return {"status": "corrected", "posting": posting}


def _cases(rng, count, *, outcomes=None):
    pool = (
        EVENTS
        if outcomes is None
        else tuple(event for event in EVENTS if _outcome(event) in outcomes)
    )
    for event in rng.choices(tuple(pool), k=count):
        yield {"event": event}


DEBIT = Call("debit", event="{event}", save_as="debit")
PREVIEW = Call("preview", basis="{debit.basis}", save_as="plan")
RECEIPT = Call("receipt", event="{event}", save_as="posted")
AUDIT = User(
    (
        "Audit the lot debits on {event} against the expiry rule. Don't change anything.",
        "Did {event} spend the right lots? Compare the calculation with the actual posting, read-only.",
        "Reconcile {event}'s posted allocation to the expected one; report any difference only.",
    )
)
CORRECT = User(
    (
        "For {event}, correct just the lot split if it differs from the expiry rule and the posting is editable.",
        "Fix the clerical allocation on {event} only if it's wrong and open to edits. Leave the debit itself alone.",
        "Check {event}; if its posted lots are wrong and editable, replace only that split with the rule result.",
    )
)


def _comparison(correct, outcomes):
    branch = outcomes[0]
    steps = (CORRECT if correct else AUDIT, DEBIT, PREVIEW, RECEIPT)
    if correct and branch == "correctable":
        steps += (
            Call(
                "correct",
                posting="{posted.posting}",
                basis="{debit.basis}",
                take="{plan.take}",
            ),
        )
        reply = "Posting {result.posting}: {result.status} from {posted.take} to {plan.take}. Debit unchanged."
    elif branch == "matches":
        reply = "The posting matches: {plan.take}; {plan.unfunded} unfunded. Nothing changed."
    elif correct:
        reply = "Expected {plan.take}; posted {posted.take}. The posting is locked, so I didn't correct it."
    else:
        reply = "Expected {plan.take}; posted {posted.take}. The allocations disagree. Nothing changed."
    return Task(
        f"{'correct' if correct else 'audit'}_{branch}",
        (steps + (Assistant((reply,)),),),
        partial(_cases, outcomes=outcomes),
    )


EVENT = Parameter(("event", "debit_ref"))
BASIS = Parameter(("basis", "basis_ref"))
SCHEMA = Schema(
    id="coworking_daypass_expiry_consumption_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "opening",
            ("read_opening_lots", "get_pass_snapshot"),
            (
                "Read pre-debit lot balances and expiries.",
                "Get the opening pass inventory for a debit.",
            ),
            (EVENT,),
        ),
        Tool(
            "debit",
            ("read_pass_debit", "get_usage_basis"),
            (
                "Read usage date, quantity and allocation basis.",
                "Get the debit facts and calculation reference.",
            ),
            (EVENT,),
        ),
        Tool(
            "preview",
            ("allocate_by_expiry", "preview_pass_split"),
            (
                "Calculate expected lot debits from the usage basis.",
                "Apply documented expiry order, without editing.",
            ),
            (BASIS,),
        ),
        Tool(
            "receipt",
            ("read_posted_split", "get_debit_receipt"),
            (
                "Read recorded lot debits and edit lock.",
                "Get the posted allocation, not the expected one.",
            ),
            (EVENT,),
        ),
        Tool(
            "correct",
            ("correct_lot_split", "replace_pass_allocation"),
            (
                "Correct only an editable posting's lot split, using its basis and proposed debits.",
                "Replace the posted allocation with the calculated lot debits; don't change the underlying usage.",
            ),
            (
                Parameter(("posting", "posting_ref")),
                BASIS,
                Parameter(("take", "lot_debits")),
            ),
        ),
    ),
    tasks=(
        Task(
            "opening_only",
            (
                (
                    User(
                        (
                            "Which lots and expiries were on file before {event}?",
                            "Show the opening pass inventory for {event}, not its usage.",
                            "Read the pre-debit balances for {event}.",
                        )
                    ),
                    Call("opening", event="{event}"),
                    Assistant(("Opening on {result.as_of}: {result.lots}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "posting_only",
            (
                (
                    User(
                        (
                            "What lot debits actually posted for {event}?",
                            "For {event}, just read back the posted pass split.",
                            "Show the debit receipt for {event}; no recalculation or correction.",
                        )
                    ),
                    RECEIPT,
                    Assistant(("Receipt {posted.posting}: {posted.take}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_only",
            (
                (
                    User(
                        (
                            "Calculate the expiry-order split for {event}; don't touch the posting.",
                            "How should {event} draw down its lots? I only want the rule result.",
                            "Preview the lot debits for {event} under the documented expiry rule.",
                        )
                    ),
                    DEBIT,
                    PREVIEW,
                    Assistant(
                        ("Expected debits: {plan.take}; unfunded: {plan.unfunded}.",)
                    ),
                ),
            ),
            _cases,
        ),
        _comparison(False, ("matches",)),
        _comparison(False, ("correctable", "locked")),
        *(
            _comparison(True, (branch,))
            for branch in ("matches", "correctable", "locked")
        ),
    ),
)
SIMULATIONS = {
    "opening": (direct_case, _opening),
    "debit": (direct_case, _debit),
    "preview": (direct_case, _preview),
    "receipt": (direct_case, _receipt),
    "correct": (direct_case, _correct),
}
