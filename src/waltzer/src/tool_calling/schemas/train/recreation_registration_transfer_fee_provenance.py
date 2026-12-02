"""Keep an old posting, portable tuition credit and a new fee separate."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _enrollments():
    rng = Random("recreation transfer ledgers")
    sources = rng.sample(range(10000, 99999), 4600)
    credits = rng.sample(range(10000, 99999), len(sources))
    classes = rng.sample(range(10000, 99999), len(sources))
    rows = {}
    for source, credit, session in zip(sources, credits, classes):
        posted = rng.choice((2500, 4000, 5500, 7000, 9500, 12000))
        portable = max(0, posted - rng.choice((0, 0, 1000, 2500, posted)))
        tuition = rng.choice((3000, 4500, 6000, 8500, 11000))
        fee = rng.choice((0, 300, 500, 750, 1000, 1500))
        reconciled = rng.random() >= 0.22
        same_household = rng.random() >= 0.24
        # The desk slip has its own copied authorization and fee inputs.
        desk_credit = rng.choice((portable, portable, portable, posted, 0))
        desk_fee = rng.choice((fee, fee, fee, 0))
        desk_total = tuition - min(tuition, desk_credit) + desk_fee
        rows[f"EN-{source}"] = (
            f"CR-{credit}",
            f"CL-{session}",
            posted,
            portable,
            tuition,
            fee,
            reconciled,
            same_household,
            desk_total,
        )
    return rows


_ENROLLMENTS = _enrollments()
_CREDITS = {row[0]: row for row in _ENROLLMENTS.values()}
_CLASSES = {row[1]: row for row in _ENROLLMENTS.values()}


def _money(cents):
    return f"${cents // 100}.{cents % 100:02d}"


def _source(enrollment):
    credit, _, posted, _, _, _, reconciled, *_ = _ENROLLMENTS[enrollment]
    return {
        "credit": credit,
        "posted": _money(posted),
        "record": "reconciled" if reconciled else "unreconciled",
    }


def _fees(session):
    _, _, _, _, tuition, fee, *_ = _CLASSES[session]
    return {
        "tuition": _money(tuition),
        "new_fee": _money(fee),
        "rule": "Credit offsets tuition only.",
    }


def _credit(credit, session):
    _, linked, _, portable, _, _, _, same_household, _ = _CREDITS[credit]
    in_scope = linked == session and same_household
    return {
        "scope": "same household" if in_scope else "different household",
        "transferable": _money(portable if in_scope else 0),
    }


def _preview(credit, session):
    _, linked, _, portable, tuition, fee, reconciled, same_household, _ = _CREDITS[
        credit
    ]
    if linked != session or not reconciled or not same_household:
        raise InvalidCombination
    applied = min(portable, tuition)
    return {
        "tuition": _money(tuition),
        "applied": _money(applied),
        "new_fee": _money(fee),
        "payable": _money(tuition - applied + fee),
    }


def _compare(quote, desk):
    return {"finding": "matches" if quote == desk else "differs from"}


def _cases(state=None):
    candidates = [
        key
        for key, (
            _,
            _,
            _,
            _,
            _,
            _,
            reconciled,
            same_household,
            _,
        ) in _ENROLLMENTS.items()
        if (
            state is None
            or state == "ready"
            and reconciled
            and same_household
            or state == "unreconciled"
            and not reconciled
            and same_household
            or state == "wrong household"
            and reconciled
            and not same_household
        )
    ]

    def cases(rng, count):
        for enrollment in rng.sample(candidates, count):
            credit, session, *_, desk = _ENROLLMENTS[enrollment]
            yield {
                "enrollment": enrollment,
                "session": session,
                "credit_ref": credit,
                "desk": _money(desk),
            }

    return cases


_SESSION = Parameter(("session", "destination_class"))
_CREDIT = Parameter(("credit", "credit_ref"))
_SOURCE = Call("source", save_as="source", enrollment="{enrollment}")
_SCOPE = Call(
    "credit", save_as="portable", credit="{source.credit}", session="{session}"
)
_PREVIEW = Call(
    "preview", save_as="preview", credit="{source.credit}", session="{session}"
)
_FEES = Call("fees", save_as="fees", session="{session}")
_PRICE = User(
    (
        "Preview a move from {enrollment} to {session}. Separate the posted credit, usable credit and new fee. Don't transfer or charge anything.",
        "What would a move from {enrollment} into {session} cost? Trace the old posting and what carries over; this is a quote only.",
        "Can you price {enrollment} to {session} on paper? Show the original posting, transferable amount and destination fee; no transaction.",
    )
)
_AUDIT = User(
    (
        "The desk slip says {desk} due for {enrollment} to {session}. Check it against a fresh preview; don't charge.",
        "Verify the desk's {desk} total for moving {enrollment} into {session}. Recalculate without posting credit or charging a fee.",
        "For {enrollment} to {session}, compare the clerk's estimate of {desk} to the current transfer calculation. No actual move.",
    )
)
_EXPLANATION = (
    "The old posting was {source.posted}. Of {portable.transferable} transferable, "
    "{preview.applied} would offset {preview.tuition} tuition. The separate new fee is {preview.new_fee}; "
    "total due would be {preview.payable}. No charge or transfer was made."
)
_UNRECONCILED = (
    "The old ledger shows {source.posted}, but that posting is unreconciled, so transferable credit "
    "is unverified. The destination lists a separate {fees.new_fee} fee. "
    "I can't confirm a total due. Nothing was charged or transferred."
)
_OUT_OF_SCOPE = (
    "The old posting is {source.posted}. Transferable credit is {portable.transferable} because "
    "the destination is in a different household. Its separately listed fee is {fees.new_fee}. "
    "I can't confirm a total for this move. Nothing was charged or transferred."
)


def _task(name, prompt, calls, answer, state=None):
    return Task(name, ((prompt, *calls, Assistant((answer,))),), _cases(state))


SCHEMA = Schema(
    "recreation_registration_transfer_fee_provenance",
    (
        Tool(
            "source",
            ("read_source_credit_posting", "old_enrollment_ledger"),
            (
                "Find the posted credit amount, credit reference and reconciliation state.",
                "Read the original enrollment posting; it is not the amount allowed to transfer.",
            ),
            (Parameter(("enrollment", "source_enrollment")),),
        ),
        Tool(
            "fees",
            ("destination_fee_schedule", "read_new_class_fees"),
            (
                "Read the new class tuition, separate transfer fee and fee rule.",
                "Find what the destination charges before credit, without opening the source ledger.",
            ),
            (_SESSION,),
        ),
        Tool(
            "credit",
            ("check_credit_portability", "transferable_credit_lookup"),
            (
                "Check the credit's household scope and transferable amount for this class.",
                "Read the amount allowed to carry to a particular destination and its scope.",
            ),
            (_CREDIT, _SESSION),
        ),
        Tool(
            "preview",
            ("preview_class_transfer", "quote_recreation_move"),
            (
                "Quote only a reconciled, in-household move. Separate tuition credit and new fee; never charge.",
                "Calculate the move's payable amount after allowed tuition credit, without transferring or charging.",
            ),
            (_CREDIT, _SESSION),
        ),
        Tool(
            "compare",
            ("compare_transfer_estimate", "audit_move_total"),
            (
                "Compare the fresh transfer quote with a clerk's independently recorded total.",
                "Check numerical agreement between a simulated quote and the desk slip.",
            ),
            (Parameter(("quote", "computed_due")), Parameter(("desk", "slip_due"))),
        ),
    ),
    (
        _task(
            "quote_reconciled_move",
            _PRICE,
            (_SOURCE, _SCOPE, _PREVIEW),
            _EXPLANATION,
            "ready",
        ),
        _task(
            "quote_unreconciled_posting",
            _PRICE,
            (_SOURCE, _FEES),
            _UNRECONCILED,
            "unreconciled",
        ),
        _task(
            "quote_other_household",
            _PRICE,
            (_SOURCE, _SCOPE, _FEES),
            _OUT_OF_SCOPE,
            "wrong household",
        ),
        _task(
            "read_source_only",
            User(
                (
                    "Read {enrollment}'s original credit entry. Don't calculate any move.",
                    "What credit is posted against {enrollment}, and is it reconciled?",
                    "Check the old enrollment ledger for {enrollment}; no destination quote.",
                )
            ),
            (_SOURCE,),
            "The ledger shows {source.posted}, {source.record}, under {source.credit}.",
        ),
        _task(
            "read_destination_fees",
            User(
                (
                    "For {session}, what tuition and new fee are listed before credit?",
                    "Look up {session}'s fee schedule, not any old enrollment balance.",
                    "What does the destination charge for {session}, before applying any credit?",
                )
            ),
            (_FEES,),
            "Tuition: {fees.tuition}. New fee: {fees.new_fee}. {fees.rule}",
        ),
        _task(
            "read_credit_scope",
            User(
                (
                    "Check how much of {credit_ref} is portable to {session}, not what it originally posted for.",
                    "Is {credit_ref} in scope for {session}, and what's its transferable amount?",
                    "Read the credit permission for {credit_ref} into {session}; don't quote a transfer.",
                )
            ),
            (
                Call(
                    "credit",
                    save_as="portable",
                    credit="{credit_ref}",
                    session="{session}",
                ),
            ),
            "Scope: {portable.scope}; transferable to this class: {portable.transferable}.",
        ),
        _task(
            "verify_desk_total",
            _AUDIT,
            (
                _SOURCE,
                _SCOPE,
                _PREVIEW,
                Call(
                    "compare", save_as="audit", quote="{preview.payable}", desk="{desk}"
                ),
            ),
            "The quote of {preview.payable} {audit.finding} the desk's {desk}. No transaction was made.",
            "ready",
        ),
        _task(
            "verify_unreconciled_posting",
            _AUDIT,
            (_SOURCE, _FEES),
            _UNRECONCILED,
            "unreconciled",
        ),
        _task(
            "verify_other_household",
            _AUDIT,
            (_SOURCE, _SCOPE, _FEES),
            _OUT_OF_SCOPE,
            "wrong household",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "source": (direct_case, _source),
    "fees": (direct_case, _fees),
    "credit": (direct_case, _credit),
    "preview": (direct_case, _preview),
    "compare": (direct_case, _compare),
}
