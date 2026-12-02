"""Track acknowledgment against exact receipt-line and party pairs."""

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
    rng = Random(46102)
    receipts, registers, inboxes, reviews = {}, {}, {}, {}
    keys = iter(rng.sample(range(100000, 999999), 7200))
    people = ("Mira", "Sol", "Etta", "Nico", "Kit", "Rin")
    for index in range(1800):
        receipt, register, inbox, review = (
            f"{prefix}{next(keys)}" for prefix in ("r", "g", "i", "k")
        )
        lines = {
            f"L{line}": rng.sample(people, rng.choice((1, 2)))
            for line in rng.sample(range(1, 10), rng.choice((2, 3)))
        }
        pairs = [(line, party) for line, parties in lines.items() for party in parties]
        rng.shuffle(pairs)
        mode = index % 6
        accepted = (
            len(pairs)
            if mode == 0
            else rng.randrange(1, len(pairs))
            if mode in (1, 2, 5)
            else 0
        )
        filed = dict.fromkeys(pairs[:accepted], "ack")
        if mode in (2, 4):
            filed[pairs[accepted]] = "reject"
        signed = dict(filed)
        if mode == 5:
            del signed[pairs[0]]
            signed[pairs[-1]] = "ack"
        receipts[receipt] = {"required": lines, "register": register, "inbox": inbox}
        registers[register] = (review, filed)
        inboxes[inbox] = signed
        reviews[review] = receipt
    return receipts, registers, inboxes, reviews


_RECEIPTS, _REGISTERS, _INBOXES, _REVIEWS = _fixtures()


def _labels(pairs):
    return ", ".join(f"{line}/{party}" for line, party in sorted(pairs)) or "none"


def _entries(records):
    return {
        state: _labels(pair for pair, value in records.items() if value == state)
        for state in ("ack", "reject")
    }


def _receipt(receipt):
    return _RECEIPTS[receipt]


def _register(register):
    return _entries(_REGISTERS[register][1])


def _inbox(inbox):
    return _entries(_INBOXES[inbox])


def _verify(register, inbox):
    review, filed = _REGISTERS[register]
    header = _RECEIPTS[_REVIEWS[review]]
    if inbox != header["inbox"]:
        return {"verification": "wrong inbox"}
    signed = _INBOXES[inbox]
    if filed != signed:
        return {
            "verification": "conflict",
            "differences": "; ".join(
                f"{line}/{party}: register {filed.get((line, party), 'silent')}, inbox {signed.get((line, party), 'silent')}"
                for line, party in sorted(filed.keys() | signed.keys())
                if filed.get((line, party)) != signed.get((line, party))
            ),
        }
    required = {
        (line, party)
        for line, parties in header["required"].items()
        for party in parties
    }
    count = sum(signed.get(pair) == "ack" for pair in required)
    state = (
        "full"
        if count == len(required)
        else "partial"
        if count
        else "no acknowledgment"
    )
    pending = required - signed.keys()
    return {
        "verification": "matched",
        "state": state,
        "count": count,
        "required": len(required),
        **_entries(signed),
        "pending": _labels(pending),
        **({"review": review} if pending else {}),
    }


def _draft(review):
    receipt = _REVIEWS[review]
    header = _RECEIPTS[receipt]
    report = _verify(header["register"], header["inbox"])
    if report.get("review") != review:
        return {"status": "blocked"}
    return {"status": "preview only", "for": report["pending"]}


def _cases(rng, count, branch=None):
    options = []
    for receipt, header in _RECEIPTS.items():
        report = _verify(header["register"], header["inbox"])
        outcome = (
            "conflict"
            if report["verification"] == "conflict"
            else "pending"
            if "review" in report
            else "closed"
        )
        if branch is None or outcome == branch:
            options.append(receipt)
    for receipt in rng.sample(options, count):
        header = _RECEIPTS[receipt]
        yield {
            "receipt": receipt,
            "register": header["register"],
            "inbox": header["inbox"],
        }


def _pending(rng, count):
    yield from _cases(rng, count, "pending")


def _closed(rng, count):
    yield from _cases(rng, count, "closed")


def _conflict(rng, count):
    yield from _cases(rng, count, "conflict")


_FOLLOW_UP = User(
    (
        "Check {receipt} against original replies, then draft a reminder only for pairs still silent and only if the records match.",
        "For receipt {receipt}, reconcile the two reply sources. If they agree, prepare a preview for outstanding silent line-party pairs only.",
        "Can you draft, not send, an acknowledgment nudge for {receipt}? Include only verified silence, and stop if the records disagree.",
    )
)
_STATE = User(
    (
        "Is {receipt} fully, partly or not acknowledged? Verify exact line and party replies without drafting anything.",
        "Reconcile acknowledgment for {receipt}. Separate silence from explicit refusal; this is just a status check.",
        "Check the original replies against the register for {receipt} and report which line-party pairs count as acknowledged.",
    )
)
_HEADER = Call("receipt", save_as="header", receipt="{receipt}")
_VERIFY = Call(
    "verify", save_as="check", register="{header.register}", inbox="{header.inbox}"
)
_REPORT = Assistant(
    (
        "{check.state}: {check.count}/{check.required} required pairs acknowledged ({check.ack}). Explicitly rejected: {check.reject}. Silent: {check.pending}.",
    )
)
_DISPUTE = Assistant(
    (
        "The sources disagree: {check.differences}. I can't certify the acknowledgment state. No reminder drafted.",
    )
)
_P_REGISTER = Parameter(("register", "filed_reply_ref"))
_P_INBOX = Parameter(("inbox", "signed_reply_ref"))

SCHEMA = Schema(
    "timebank_receipt_partial_acknowledgment_state",
    (
        Tool(
            "receipt",
            ("read_ack_requirements", "receipt_reply_scope"),
            (
                "Find the required parties on each receipt line and both reply sources.",
                "Read the receipt's exact acknowledgment pairs and reply references.",
            ),
            (Parameter(("receipt", "receipt_key")),),
        ),
        Tool(
            "register",
            ("read_ack_register", "filed_ack_events"),
            (
                "Show acknowledgments and explicit rejections filed in the reply register.",
                "Read recorded replies without checking the original inbox.",
            ),
            (_P_REGISTER,),
        ),
        Tool(
            "inbox",
            ("read_signed_replies", "receipt_inbox_events"),
            (
                "Show the original signed replies, not their filed transcription.",
                "Read original line-specific acknowledgments and refusals in one inbox.",
            ),
            (_P_INBOX,),
        ),
        Tool(
            "verify",
            ("reconcile_acknowledgment", "verify_line_party_replies"),
            (
                "Compare exact filed and signed replies; report acknowledgment and silence by required pair if matched.",
                "Verify a register against its original inbox and issue a review reference only for matched pending replies.",
            ),
            (_P_REGISTER, _P_INBOX),
        ),
        Tool(
            "draft",
            ("preview_ack_reminder", "draft_silent_pair_nudges"),
            (
                "Draft a reminder for verified silent pairs under a review reference; never send.",
                "Prepare an unsent nudge excluding acknowledgments and explicit refusals.",
            ),
            (Parameter(("review", "verified_pending_ref")),),
        ),
    ),
    (
        Task(
            "follow_up_pending",
            (
                (
                    _FOLLOW_UP,
                    _HEADER,
                    _VERIFY,
                    Call("draft", review="{check.review}"),
                    Assistant(
                        (
                            "{check.state}. Reminder preview for {result.for} only. Explicit refusals ({check.reject}) aren't treated as silence; nothing sent.",
                        )
                    ),
                ),
            ),
            _pending,
        ),
        Task(
            "follow_up_closed",
            (
                (
                    _FOLLOW_UP,
                    _HEADER,
                    _VERIFY,
                    Assistant(
                        (
                            "{check.state}: {check.count}/{check.required} acknowledged. Nobody is silent. No reminder drafted.",
                        )
                    ),
                ),
            ),
            _closed,
        ),
        Task(
            "follow_up_disputed", ((_FOLLOW_UP, _HEADER, _VERIFY, _DISPUTE),), _conflict
        ),
        Task("state_pending", ((_STATE, _HEADER, _VERIFY, _REPORT),), _pending),
        Task("state_closed", ((_STATE, _HEADER, _VERIFY, _REPORT),), _closed),
        Task("state_disputed", ((_STATE, _HEADER, _VERIFY, _DISPUTE),), _conflict),
        Task(
            "requirements",
            (
                (
                    User(
                        (
                            "Who must acknowledge each line of receipt {receipt}?",
                            "Which line-party pairs are required on {receipt}? Just read the receipt.",
                            "Open {receipt} and show the required parties; don't check reply status yet.",
                        )
                    ),
                    _HEADER,
                    Assistant(("Required by line: {header.required}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_replies",
            (
                (
                    User(
                        (
                            "What acknowledgments and refusals are filed in {register}?",
                            "Read the register {register} as recorded, without reconciling it.",
                            "Show the line-party replies entered in register {register}.",
                        )
                    ),
                    Call("register", register="{register}"),
                    Assistant(
                        (
                            "Filed acknowledgments: {result.ack}. Explicit refusals: {result.reject}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "original_replies",
            (
                (
                    User(
                        (
                            "Which signed replies are in inbox {inbox}?",
                            "Show the original replies for {inbox}, not the filed copy.",
                            "Read inbox {inbox} for direct line-party acknowledgments and refusals.",
                        )
                    ),
                    Call("inbox", inbox="{inbox}"),
                    Assistant(
                        (
                            "Signed acknowledgments: {result.ack}. Signed refusals: {result.reject}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "receipt": (direct_case, _receipt),
    "register": (direct_case, _register),
    "inbox": (direct_case, _inbox),
    "verify": (direct_case, _verify),
    "draft": (direct_case, _draft),
}
