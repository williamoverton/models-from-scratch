"""Compare independent return-desk and issue-desk receipts for a size exchange."""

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


_STATES = ("proposed", "old_returned", "new_issued", "complete", "mismatch")
_SIZES = ("1/8", "1/4", "1/2", "3/4", "4/4")


def _matches(slip, proposal, exchange, side):
    return (slip["exchange"], slip["player"], slip["asset"], slip["size"]) == (
        exchange,
        proposal["player"],
        proposal[side],
        proposal[f"{side}_size"],
    )


def _classify(exchange, proposal, returned, issued):
    for desk, slip, side in (("return", returned, "old"), ("issue", issued, "new")):
        if slip and not _matches(slip, proposal, exchange, side):
            return "mismatch"
    return ("proposed", "old_returned", "new_issued", "complete")[
        bool(returned) + 2 * bool(issued)
    ]


def _fixtures():
    rng = Random(81130)
    ids = iter(rng.sample(range(0x10000, 0x100000), 9 * 205 * len(_STATES)))
    for state in _STATES:
        for _ in range(205):
            (
                exchange,
                player,
                old,
                new,
                return_ref,
                issue_ref,
                other_exchange,
                other_player,
                other_asset,
            ) = (f"{next(ids):05X}" for _ in range(9))
            i = rng.randrange(len(_SIZES) - 1)
            old_size, new_size = _SIZES[i : i + 2]
            if rng.randrange(3) == 0:
                old_size, new_size = new_size, old_size
            proposal = {
                "player": player,
                "old": old,
                "old_size": old_size,
                "new": new,
                "new_size": new_size,
                "return_ref": return_ref,
                "issue_ref": issue_ref,
            }
            returned = dict(exchange=exchange, player=player, asset=old, size=old_size)
            issued = dict(exchange=exchange, player=player, asset=new, size=new_size)
            case = {
                "exchange": exchange,
                "return_ref": return_ref,
                "issue_ref": issue_ref,
            }
            if state == "mismatch":
                desk, slip = rng.choice((("return", returned), ("issue", issued)))
                values = {
                    "exchange": other_exchange,
                    "player": other_player,
                    "asset": other_asset,
                    "size": new_size if desk == "return" else old_size,
                }
                field = rng.choice(tuple(values))
                expected = slip[field]
                slip[field] = values[field]
                difference = f"receipt {field} is {slip[field]}, expected {expected}"
                if rng.randrange(3) == 0:
                    if desk == "return":
                        issued = None
                    else:
                        returned = None
                case["return_evidence"] = (
                    difference
                    if desk == "return"
                    else (
                        "receipt matches the proposed old return"
                        if returned
                        else "no receipt filed"
                    )
                )
                case["issue_evidence"] = (
                    difference
                    if desk == "issue"
                    else (
                        "receipt matches the proposed new issue"
                        if issued
                        else "no receipt filed"
                    )
                )
            else:
                if state not in ("old_returned", "complete"):
                    returned = None
                if state not in ("new_issued", "complete"):
                    issued = None
            yield state, case, proposal, returned, issued


_FIXTURES = tuple(_fixtures())
_PROPOSALS = {case["exchange"]: proposal for _, case, proposal, _, _ in _FIXTURES}
_RETURNS = {case["return_ref"]: slip for _, case, _, slip, _ in _FIXTURES}
_ISSUES = {case["issue_ref"]: slip for _, case, _, _, slip in _FIXTURES}


def _proposal(exchange):
    return _PROPOSALS[exchange]


def _summary(slip):
    if slip is None:
        return "no receipt filed"
    return f"{slip['exchange']}, player {slip['player']}, tag {slip['asset']}, size {slip['size']}"


def _return_receipt(return_ref):
    return {"entry": _summary(_RETURNS[return_ref])}


def _issue_receipt(issue_ref):
    return {"entry": _summary(_ISSUES[issue_ref])}


def _preview(exchange):
    proposal = _proposal(exchange)
    state = _classify(
        exchange,
        proposal,
        _RETURNS[proposal["return_ref"]],
        _ISSUES[proposal["issue_ref"]],
    )
    return {"eligible": state == "complete", "evidence": state.replace("_", " ")}


def _close(exchange, return_ref, issue_ref):
    proposal = _proposal(exchange)
    if (return_ref, issue_ref) != (proposal["return_ref"], proposal["issue_ref"]):
        return {"closed": False}
    if (
        _classify(exchange, proposal, _RETURNS[return_ref], _ISSUES[issue_ref])
        != "complete"
    ):
        return {"closed": False}
    return {"closed": True, "exchange": exchange}


def _cases(rng, count, *, state=None, eligible=None):
    return rng.sample(
        [
            case
            for branch, case, _, _, _ in _FIXTURES
            if (state is None or branch == state)
            and (eligible is None or (branch == "complete") == eligible)
        ],
        count,
    )


_REVIEW = User(
    (
        "For size exchange {exchange}, compare the return and issue receipts. Close it only if both receipts match the proposal; otherwise say which stage the evidence supports.",
        "Where does exchange {exchange} stand? Verify the old return and new issue separately and close it only if both match.",
        "Classify size swap {exchange} from both desks' evidence. Record completion only when the old instrument was returned and the new one issued exactly as proposed.",
    )
)
_PREVIEW_REQUEST = User(
    (
        "Preview closing exchange {exchange}. Report eligibility only; don't close it.",
        "Can size exchange {exchange} be closed on the filed evidence? Run a preview, no changes.",
        "Show the read-only closure preview for {exchange}, including why it cannot close if blocked.",
    )
)
_REPLIES = {
    "proposed": "Still proposed: neither receipt is filed. Left the exchange open.",
    "old_returned": "Old instrument {plan.old} was returned as proposed; no issue receipt is filed. Left the exchange open.",
    "new_issued": "New instrument {plan.new} was issued as proposed; no return receipt is filed. Left the exchange open.",
    "complete": "Closed {result.exchange}. The old return and new issue both match the proposal.",
    "mismatch": "Return desk: {return_evidence}. Issue desk: {issue_evidence}. Left the exchange open.",
}
_PROPOSAL = Call("proposal", exchange="{exchange}", save_as="plan")


def _review(state):
    steps = (
        _REVIEW,
        _PROPOSAL,
        Call("return", return_ref="{plan.return_ref}", save_as="returned"),
        Call("issue", issue_ref="{plan.issue_ref}", save_as="issued"),
    )
    if state == "complete":
        steps += (
            Call(
                "close",
                exchange="{exchange}",
                return_ref="{plan.return_ref}",
                issue_ref="{plan.issue_ref}",
            ),
        )
    return (*steps, Assistant((_REPLIES[state],)))


_EXCHANGE = Parameter(("exchange", "swap_ref"))
_RETURN = Parameter(("return_ref", "return_receipt"))
_ISSUE = Parameter(("issue_ref", "issue_receipt"))
SIMULATIONS = {
    "proposal": (direct_case, _proposal),
    "return": (direct_case, _return_receipt),
    "issue": (direct_case, _issue_receipt),
    "preview": (direct_case, _preview),
    "close": (direct_case, _close),
}

SCHEMA = Schema(
    id="orchestra_instrument_size_exchange_record",
    offer_all_tools=True,
    tools=(
        Tool(
            "proposal",
            ("read_size_exchange", "open_swap_proposal"),
            (
                "Read expected tags, sizes and desk references.",
                "Get the size proposal and its receipt pointers.",
            ),
            (_EXCHANGE,),
        ),
        Tool(
            "return",
            ("read_return_receipt", "get_checkin_slip"),
            (
                "Read the old instrument's return-desk receipt.",
                "Look up the check-in entry or its absence.",
            ),
            (_RETURN,),
        ),
        Tool(
            "issue",
            ("read_issue_receipt", "get_checkout_slip"),
            (
                "Read the new instrument's issue-desk receipt.",
                "Look up the checkout entry or its absence.",
            ),
            (_ISSUE,),
        ),
        Tool(
            "preview",
            ("preview_exchange_close", "dry_run_swap_close"),
            (
                "Check closure eligibility without recording it.",
                "Preview whether the desk evidence supports closure.",
            ),
            (_EXCHANGE,),
        ),
        Tool(
            "close",
            ("close_size_exchange", "record_swap_complete"),
            (
                "Record completion against both exact receipts.",
                "Close the exchange with matching check-in and checkout evidence.",
            ),
            (_EXCHANGE, _RETURN, _ISSUE),
        ),
    ),
    tasks=(
        *(
            Task(state, (_review(state),), partial(_cases, state=state))
            for state in _STATES
        ),
        Task(
            "return_read",
            (
                (
                    User(
                        (
                            "Read the return-desk receipt {return_ref} without evaluating the exchange.",
                            "Is there a filed check-in slip at {return_ref}? If so, show its entry.",
                            "What does check-in reference {return_ref} contain? Don't read the new issue.",
                        )
                    ),
                    Call("return", return_ref="{return_ref}"),
                    Assistant(("Return desk: {result.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "issue_read",
            (
                (
                    User(
                        (
                            "Read issue-desk receipt {issue_ref}; no closure review.",
                            "Show the new instrument checkout entry, if filed, at {issue_ref}.",
                            "What did the issue desk file at {issue_ref}? Don't pull the return slip.",
                        )
                    ),
                    Call("issue", issue_ref="{issue_ref}"),
                    Assistant(("Issue desk: {result.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "closure_preview_eligible",
            (
                (
                    _PREVIEW_REQUEST,
                    Call("preview", exchange="{exchange}"),
                    Assistant(
                        (
                            "Eligible to close: both receipts match. No closure recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "closure_preview_blocked",
            (
                (
                    _PREVIEW_REQUEST,
                    Call("preview", exchange="{exchange}"),
                    Assistant(
                        (
                            "Not eligible to close; evidence classification is {result.evidence}. No closure recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
    ),
)
