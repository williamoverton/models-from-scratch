"""Apply donor terms only to the tagged instrument or accessory they cover."""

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


_KINDS = ("instrument", "accessory")
_USES = (
    "overnight loan",
    "tour loan",
    "home practice",
    "school concert",
    "outdoor recital",
)
_STATES = ("permitted", "prohibited", "no_exact_rule", "unsigned_rule")
_COLLECTIONS = ("strings", "woodwind", "brass", "percussion")


def _fixtures():
    rng = Random(53821)
    ids = iter(rng.sample(range(0x10000, 0x100000), 3 * 205 * len(_STATES)))
    for state in _STATES:
        for _ in range(205):
            tag, other, deed = (f"{next(ids):05X}" for _ in range(3))
            kind, opposite = rng.sample(_KINDS, 2)
            use, different_use = rng.sample(_USES, 2)
            decision = {"permitted": "allow", "prohibited": "forbid"}.get(state)
            if decision is None:
                decision = rng.choice(("allow", "forbid"))
            rule = {
                "kind": kind,
                "tag": tag,
                "use": use,
                "decision": decision,
                "signed": state != "unsigned_rule",
            }
            neighbors = (
                {"tag": other},
                {"kind": opposite},
                {"use": different_use},
            )
            first_miss, second_miss = rng.sample(neighbors, 2)
            other_rule = {
                **rule,
                **second_miss,
                "decision": "forbid" if decision == "allow" else "allow",
                "signed": True,
            }
            if state == "no_exact_rule":
                rule.update(first_miss)
            rules = [rule, other_rule]
            rng.shuffle(rules)
            case = {"kind": kind, "tag": tag, "use": use, "deed": deed}
            holding = {"collection": rng.choice(_COLLECTIONS), "terms_ref": deed}
            yield state, case, holding, {"rules": rules}


_FIXTURES = tuple(_fixtures())
_HOLDINGS = {(case["kind"], case["tag"]): record for _, case, record, _ in _FIXTURES}
_TERMS = {case["deed"]: terms for _, case, _, terms in _FIXTURES}


def _holding(kind, tag):
    return _HOLDINGS[kind, tag]


def _terms(terms_ref):
    return _TERMS[terms_ref]


def _decision(kind, tag, use, terms):
    exact_match = False
    choices = set()
    for rule in terms["rules"]:
        if (rule["kind"], rule["tag"], rule["use"]) == (kind, tag, use):
            exact_match = True
            if rule["signed"]:
                choices.add(rule["decision"])
    if choices == {"allow"}:
        return "permitted"
    if choices == {"forbid"}:
        return "prohibited"
    if not exact_match:
        return "no_exact_rule"
    if not choices:
        return "unsigned_rule"
    return "conflicting_rules"


_PREVIEW_BASIS = {
    "permitted": "signed terms permit the exact asset and use",
    "prohibited": "signed terms prohibit the exact asset and use",
    "no_exact_rule": "authority is unknown because no rule covers the exact asset and use",
    "unsigned_rule": "authority is unknown because the exact rule is unsigned",
    "conflicting_rules": "authority is unknown because signed rules for the exact asset and use conflict",
}


def _preview(kind, tag, use):
    terms = _terms(_holding(kind, tag)["terms_ref"])
    decision = _decision(kind, tag, use, terms)
    return {"eligible": decision == "permitted", "basis": _PREVIEW_BASIS[decision]}


def _record_permission(kind, tag, use, terms_ref):
    if _holding(kind, tag)["terms_ref"] != terms_ref:
        return {"recorded": False}
    if _decision(kind, tag, use, _terms(terms_ref)) != "permitted":
        return {"recorded": False}
    return {"recorded": True, "use": use}


def _cases(rng, count, *, state=None, eligible=None):
    return rng.sample(
        [
            case
            for branch, case, _, _ in _FIXTURES
            if (state is None or state == branch)
            and (eligible is None or (branch == "permitted") == eligible)
        ],
        count,
    )


_HOLDING = Call("holding", kind="{kind}", tag="{tag}", save_as="holding")
_REVIEW = User(
    (
        "Check donor terms for {kind} {tag} for a {use}. Record donor clearance only if signed terms explicitly allow this exact asset and use.",
        "Does the deed allow a {use} for {kind} {tag}? Record clearance only on an explicit signed match; tell me if it's barred or authority is unknown.",
        "For {kind} tag {tag}, check donor authority for a {use}. Enter clearance only if a signed rule covers it and permits it.",
    )
)
_PREVIEW_REQUEST = User(
    (
        "Preview donor clearance for a {use} of {kind} {tag}. Don't record it.",
        "Show the read-only clearance preview for {kind} {tag}, {use}, including any reason it's ineligible.",
        "Is a {use} of {kind} {tag} eligible for donor clearance? Preview only and leave the record alone.",
    )
)
_REPLIES = {
    "permitted": "Recorded donor clearance for {kind} {tag}, {result.use}. The signed permission matches both the asset and use.",
    "prohibited": "No clearance recorded. Signed terms specifically prohibit a {use} for {kind} {tag}.",
    "no_exact_rule": "No clearance recorded. No rule covers that exact asset and use. Authority is unknown, not prohibited.",
    "unsigned_rule": "No clearance recorded. The exact rule is unsigned, so authority is unknown, not a confirmed prohibition.",
}


def _review(state):
    steps = (
        _REVIEW,
        _HOLDING,
        Call("terms", terms_ref="{holding.terms_ref}", save_as="document"),
    )
    if state == "permitted":
        steps += (
            Call(
                "record",
                kind="{kind}",
                tag="{tag}",
                use="{use}",
                terms_ref="{holding.terms_ref}",
            ),
        )
    return (*steps, Assistant((_REPLIES[state],)))


_KIND = Parameter(("kind", "asset_type"))
_TAG = Parameter(("tag", "asset_label"))
_USE = Parameter(("use", "loan_purpose"))
_TERMS_REF = Parameter(("terms_ref", "deed_extract"))
_PREVIEW = Call("preview", kind="{kind}", tag="{tag}", use="{use}")
SIMULATIONS = {
    "holding": (direct_case, _holding),
    "terms": (direct_case, _terms),
    "preview": (direct_case, _preview),
    "record": (direct_case, _record_permission),
}

SCHEMA = Schema(
    id="orchestra_instrument_loan_restriction_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "holding",
            ("read_orchestra_holding", "find_asset_donation_link"),
            (
                "Read a tagged holding's donor terms reference.",
                "Find the current deed link for an asset type and tag.",
            ),
            (_KIND, _TAG),
        ),
        Tool(
            "terms",
            ("read_donor_terms", "open_deed_extract"),
            (
                "Read scoped rules and their signature status.",
                "Open a donor deed extract without applying it.",
            ),
            (_TERMS_REF,),
        ),
        Tool(
            "preview",
            ("preview_donor_clearance", "simulate_loan_permission"),
            (
                "Preview donor eligibility without recording it.",
                "Show the terms check without changing clearance.",
            ),
            (_KIND, _TAG, _USE),
        ),
        Tool(
            "record",
            ("record_donor_clearance", "enter_loan_permission"),
            (
                "Record exact signed donor permission, not a loan.",
                "Enter clearance supported by the current deed.",
            ),
            (_KIND, _TAG, _USE, _TERMS_REF),
        ),
        Tool(
            "borrower",
            ("read_player_loan_policy", "get_borrower_requirements"),
            (
                "Read borrower rules for a proposed use, not donor terms.",
                "Show general lending requirements for that activity.",
            ),
            (_USE,),
        ),
    ),
    tasks=(
        *(
            Task(state, (_review(state),), partial(_cases, state=state))
            for state in _STATES
        ),
        Task(
            "preview_permitted",
            (
                (
                    _PREVIEW_REQUEST,
                    _PREVIEW,
                    Assistant(
                        (
                            "Eligible on donor terms for that exact use. No clearance recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "preview_ineligible",
            (
                (
                    _PREVIEW_REQUEST,
                    _PREVIEW,
                    Assistant(
                        (
                            "Not eligible for clearance in this preview: {result.basis}. Nothing recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        Task(
            "read_holding",
            (
                (
                    User(
                        (
                            "Which collection and donor deed link are on {kind} {tag}? No interpretation yet.",
                            "Read the holding entry for {kind} {tag}; give me its current terms reference.",
                            "Find {kind} {tag} in the holding register, not in the deed itself.",
                        )
                    ),
                    _HOLDING,
                    Assistant(
                        (
                            "Collection: {holding.collection}. Current donor terms reference: {holding.terms_ref}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_terms",
            (
                (
                    User(
                        (
                            "Read deed extract {deed} as written, including whether each rule is signed.",
                            "Show the scope and signature status of the rules in donor extract {deed}.",
                            "Pull the rules printed on {deed}. Don't grant clearance or check a holding.",
                        )
                    ),
                    Call("terms", terms_ref="{deed}"),
                    Assistant(("Rules on {deed}: {result.rules}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
