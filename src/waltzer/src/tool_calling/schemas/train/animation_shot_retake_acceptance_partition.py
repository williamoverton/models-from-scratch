"""Accept only retake elements covered by scope, review, and signoff."""

from contextvars import ContextVar

from ...schema_types import (
    Assistant,
    Call,
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
)


_active = ContextVar("retake_partition_case")


def _prepare(*, task_id, case):
    _active.set(case)
    return Decision(case, {"shot": case["shot"]})


def _read(field):
    def resolve(shot):
        case = _active.get()
        if shot != case["shot"]:
            return "No record for this shot."
        return case[field]

    return resolve


def _accept(shot, elements):
    case = _active.get()
    chosen = elements.split(",")
    allowed = (
        set(case["scope"]["in_scope"])
        & set(case["review"]["clear"])
        & set(case["signoff"]["signed"])
    )
    previous = set(case["ledger"]["accepted"])
    if (
        shot != case["shot"]
        or chosen != sorted(set(chosen))
        or not set(chosen) <= allowed - previous
    ):
        return "Acceptance refused."
    return {
        "accepted": chosen,
        "open": sorted(set(case["items"]) - previous - set(chosen)),
    }


def _cases(branch):
    def cases(rng, count):
        partial = (
            set(rng.sample(range(count), (count + 1) // 2))
            if branch == "one_eligible"
            else set()
        )
        for index, ref in enumerate(rng.sample(range(2**24), count)):
            items = [f"{n:05x}" for n in rng.sample(range(2**20), 3)]
            inside = rng.sample(items, 2)
            outside = next(item for item in items if item not in inside)
            clear, signed = items.copy(), items.copy()
            logged = []
            if branch == "one_eligible":
                if index in partial:
                    logged = rng.sample(inside, 1)
                else:
                    candidates = rng.choice((clear, signed))
                    candidates.remove(rng.choice(inside))
            elif branch == "already_accepted":
                logged = inside.copy()
            elif branch == "review_blocked":
                clear = [outside]
            elif branch == "signoff_blocked":
                signed = [outside]
            elif branch == "empty_scope":
                inside = []
            elif branch == "read_review":
                clear = rng.sample(items, rng.randrange(4))
            elif branch == "read_signoff":
                signed = rng.sample(items, rng.randrange(4))
            if branch in ("audit_clean", "audit_leak"):
                logged = rng.sample(inside, rng.randrange(1, len(inside) + 1))
            if branch == "audit_leak":
                logged.append(outside)
            rng.shuffle(clear)
            rng.shuffle(signed)
            rng.shuffle(logged)
            chosen = sorted((set(inside) & set(clear) & set(signed)) - set(logged))
            yield {
                "shot": f"{ref:06x}",
                "items": items,
                "selected": ",".join(chosen),
                "scope": {"in_scope": inside},
                "review": {"clear": clear},
                "signoff": {"signed": signed},
                "ledger": {"accepted": logged},
            }

    return cases


_ACCEPT = User(
    (
        "For {shot}, accept only open items in ticket scope that cleared review and have signoff. Keep prior acceptances and leave other items open.",
        "Close the eligible open retake elements on {shot}: in scope, review cleared, and signed off. Don't repost an acceptance.",
        "On {shot}, accept the in-scope, review-cleared, signed-off items not already accepted. Leave all other statuses alone.",
    )
)
_AUDIT = User(
    (
        "Audit the posted acceptances on {shot} against ticket scope. Did any out-of-scope element get accepted? Don't edit.",
        "Check {shot}'s ledger for acceptances beyond the ticket. Read only.",
        "Verify that the previously accepted items for {shot} stayed inside retake scope. No changes.",
    )
)
_REVIEW_ONLY = User(
    (
        "Which items on {shot} cleared creative review? Don't accept them.",
        "List the elements the retake review cleared on {shot}.",
        "Just read review clearance for {shot}, not signoff or acceptance.",
    )
)
_SIGNOFF_ONLY = User(
    (
        "Which retake elements on {shot} are signed off? Don't change anything.",
        "Read the supervisor's signoff list for {shot}.",
        "Get recorded signoffs for {shot}; don't accept elements yet.",
    )
)
_SCOPE = Call("scope", save_as="ticket")
_SCOPE_AGAIN = Call("scope", save_as="ticket", shot="{shot}")
_REVIEW = Call("review", save_as="review_log", shot="{shot}")
_SIGNOFF = Call("signoff", save_as="signed_log", shot="{shot}")
_EVIDENCE = (_SCOPE, _REVIEW, _SIGNOFF, Call("ledger", save_as="posted", shot="{shot}"))
_POST = Call("accept", save_as="receipt", shot="{shot}", elements="{selected}")
_AUDIT_CALLS = (Call("ledger", save_as="posted"), _SCOPE_AGAIN)


def _task(branch, prompt, calls, answer):
    return Task(branch, ((prompt, *calls, Assistant((answer,))),), _cases(branch))


_SHOT = Parameter(("shot", "shot_ref"))
SCHEMA = Schema(
    id="animation_shot_retake_acceptance_partition",
    offer_all_tools=True,
    tools=(
        Tool(
            "scope",
            ("read_retake_scope", "get_ticket_elements"),
            (
                "Read the element IDs scoped by the retake ticket.",
                "Look up which items the ticket covers.",
            ),
            (_SHOT,),
        ),
        Tool(
            "review",
            ("read_retake_clearance", "get_reviewed_elements"),
            (
                "Read which elements cleared creative review.",
                "Return review-cleared retake elements.",
            ),
            (_SHOT,),
        ),
        Tool(
            "signoff",
            ("read_retake_signoffs", "get_signed_elements"),
            (
                "Read the supervisor's signed-off elements.",
                "Look up approved signoffs by shot.",
            ),
            (_SHOT,),
        ),
        Tool(
            "ledger",
            ("read_acceptance_ledger", "get_posted_acceptances"),
            (
                "Read already-posted retake acceptances.",
                "Look up the accepted subset in the ledger.",
            ),
            (_SHOT,),
        ),
        Tool(
            "accept",
            ("accept_retake_elements", "post_element_acceptance"),
            (
                "Accept only the supplied IDs, comma-separated and sorted.",
                "Post acceptance for sorted element IDs separated by commas.",
            ),
            (_SHOT, Parameter(("elements", "element_ids"))),
        ),
    ),
    tasks=(
        _task(
            "all_eligible",
            _ACCEPT,
            (*_EVIDENCE, _POST),
            "Accepted {receipt.accepted}. Left {receipt.open} open outside ticket scope.",
        ),
        _task(
            "one_eligible",
            _ACCEPT,
            (*_EVIDENCE, _POST),
            "Newly accepted {receipt.accepted}. Items still open: {receipt.open}.",
        ),
        _task(
            "review_blocked",
            _ACCEPT,
            _EVIDENCE,
            "Nothing accepted: none of the scoped elements cleared review. All remain open.",
        ),
        _task(
            "signoff_blocked",
            _ACCEPT,
            _EVIDENCE,
            "Nothing accepted: the scoped elements cleared review but have no signoff. All remain open.",
        ),
        _task(
            "empty_scope",
            _ACCEPT,
            _EVIDENCE,
            "The ticket lists no elements in scope. Nothing was accepted.",
        ),
        _task(
            "already_accepted",
            _ACCEPT,
            _EVIDENCE,
            "All eligible elements were already accepted. Nothing was posted again.",
        ),
        _task(
            "read_review",
            _REVIEW_ONLY,
            (Call("review", save_as="review_log"),),
            "Cleared in review: {review_log.clear}. Nothing was accepted.",
        ),
        _task(
            "read_signoff",
            _SIGNOFF_ONLY,
            (Call("signoff", save_as="signed_log"),),
            "Signed off: {signed_log.signed}. Nothing was accepted.",
        ),
        _task(
            "audit_clean",
            _AUDIT,
            _AUDIT_CALLS,
            "All posted acceptances ({posted.accepted}) are inside ticket scope. No changes made.",
        ),
        _task(
            "audit_leak",
            _AUDIT,
            _AUDIT_CALLS,
            "The ledger lists {posted.accepted}, but ticket scope is {ticket.in_scope}. An out-of-scope element was accepted. I made no changes.",
        ),
    ),
)

SIMULATIONS = {
    "scope": (_prepare, _read("scope")),
    "review": (_prepare, _read("review")),
    "signoff": (_prepare, _read("signoff")),
    "ledger": (_prepare, _read("ledger")),
    "accept": (_prepare, _accept),
}
