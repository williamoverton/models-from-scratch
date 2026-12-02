"""Judge set completeness from issue, substitution, policy and tray records."""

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


_POLICIES = {
    "original issue": "Only original members count.",
    "study set": "An approved, present replacement may cover its named original.",
    "handling set": "An approved, present replacement may cover its named original.",
}


def _registers():
    rng = Random(75391)
    ids = iter(rng.sample(range(10000, 98000), 8640))
    members, changes, trays = {}, {}, {}
    for i in range(1440):
        set_id, first, second, facsimile, loose, audit = (
            f"{p}{next(ids)}" for p in "SPPPPA"
        )
        route = i % 6
        policy = (
            "original issue"
            if route == 4
            else rng.choice(("study set", "handling set"))
        )
        if route == 0:
            policy = rng.choice(tuple(_POLICIES))
        members[set_id] = {
            "first": first,
            "second": second,
            "policy": policy,
            "audit": audit,
        }
        approval = (
            rng.choice(("signed", "draft"))
            if route == 0
            else "draft"
            if route == 3
            else "signed"
        )
        changes[set_id] = {
            "covers": first if route == 5 else second,
            "replacement": facsimile,
            "approval": approval,
        }
        on_tray = [first, second if route == 0 else loose if route == 2 else facsimile]
        if rng.randrange(4) == 0 and loose not in on_tray:
            on_tray.append(loose)
        rng.shuffle(on_tray)
        trays[audit] = {"seen": ", ".join(on_tray)}
    return members, changes, trays


_MEMBERS, _CHANGES, _TRAYS = _registers()


def _issue(set_id):
    return _MEMBERS[set_id]


def _replacement(set_id):
    return _CHANGES[set_id]


def _tray(audit):
    return _TRAYS[audit]


def _policy(policy):
    return {"rule": _POLICIES[policy]}


def _basis(issue, change, tray):
    seen = set(tray["seen"].split(", "))
    missing = {issue["first"], issue["second"]} - seen
    if not missing:
        return "originals"
    if change["replacement"] not in seen:
        return "not_present"
    if missing != {change["covers"]}:
        return "wrong_coverage"
    if issue["policy"] == "original issue":
        return "original_required"
    if change["approval"] != "signed":
        return "not_approved"
    return "covered"


def _file(set_id, audit):
    issue = _MEMBERS[set_id]
    basis = _basis(issue, _CHANGES[set_id], _TRAYS[audit])
    if audit != issue["audit"] or basis not in ("originals", "covered"):
        return {"status": "refused"}
    return {"status": "complete recorded"}


def _cases(rng, count, *, outcome=None):
    eligible = []
    for set_id, issue in _MEMBERS.items():
        audit = issue["audit"]
        if outcome is None or outcome == _basis(issue, _CHANGES[set_id], _TRAYS[audit]):
            eligible.append(
                {"set_id": set_id, "audit": audit, "policy": issue["policy"]}
            )
    return rng.sample(eligible, count)


SET = Parameter(("set_id", "label_set"))
AUDIT = Parameter(("audit", "tray_sheet"))
POLICY = Parameter(("policy", "set_rule"))
ISSUE = Call("issue", set_id="{set_id}", save_as="issued")
REPLACEMENT = Call("replacement", set_id="{set_id}", save_as="change")
REVIEW = User(
    (
        "Is set {set_id} complete? Compare its original list, replacement record and tray check under the listed policy. File it complete only if they support that.",
        "Review {set_id} for completeness, not just piece count. Use the issue list, substitution ledger, tray sheet and applicable rule; mark complete only if warranted.",
        "Please file {set_id} as complete only if its tray covers the original membership under its set policy. Check any replacements against their register.",
    )
)


def _review(outcome):
    steps = (
        REVIEW,
        ISSUE,
        REPLACEMENT,
        Call("tray", audit="{issued.audit}", save_as="tray"),
        Call("policy", policy="{issued.policy}", save_as="rule"),
    )
    if outcome in ("originals", "covered"):
        summary = (
            "Recorded complete: originals {issued.first} and {issued.second} are both on the tray."
            if outcome == "originals"
            else "Recorded complete: {issued.first} is present and approved replacement {change.replacement} is on the tray covering {change.covers} under {issued.policy} policy."
        )
        return (
            *steps,
            Call("file", set_id="{set_id}", audit="{issued.audit}"),
            Assistant((summary,)),
        )
    return (
        *steps,
        Assistant(
            (
                {
                    "not_present": "Not filed. The tray has {tray.seen}; neither original {issued.second} nor its registered replacement {change.replacement} is there.",
                    "original_required": "Not filed. {change.replacement} is on the tray, but the policy requires original {issued.second}.",
                    "not_approved": "Not filed. Replacement {change.replacement} is present but only listed in a draft, so it can't cover {change.covers}.",
                    "wrong_coverage": "Not filed. {change.replacement} is present and signed, but covers {change.covers}, not the missing original {issued.second}.",
                }[outcome],
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("issue", _issue),
        ("replacement", _replacement),
        ("tray", _tray),
        ("policy", _policy),
        ("file", _file),
    )
}

SCHEMA = Schema(
    id="letterpress_label_set_completeness_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "issue",
            ("read_issue_list", "get_original_members"),
            (
                "Read original set membership, policy and tray sheet reference.",
                "Find the two papers issued as members of the set.",
            ),
            (SET,),
        ),
        Tool(
            "replacement",
            ("read_substitution_ledger", "get_replacement_coverage"),
            (
                "Read which original a replacement covers and its approval.",
                "Find a replacement's target member and sign-off state.",
            ),
            (SET,),
        ),
        Tool(
            "tray",
            ("read_tray_audit", "get_physical_inventory"),
            (
                "Read paper IDs actually seen on the numbered tray sheet.",
                "Read current physical sightings independently of the issue list.",
            ),
            (AUDIT,),
        ),
        Tool(
            "policy",
            ("read_set_policy", "get_completeness_rule"),
            (
                "Check whether the named rule allows replacements.",
                "Read the coverage rule for a class of sets.",
            ),
            (POLICY,),
        ),
        Tool(
            "file",
            ("record_set_complete", "file_completeness"),
            (
                "File a verified complete status against its tray audit.",
                "Record a set as complete using the checked audit sheet.",
            ),
            (SET, AUDIT),
        ),
    ),
    tasks=(
        *(
            Task(outcome, (_review(outcome),), partial(_cases, outcome=outcome))
            for outcome in (
                "originals",
                "covered",
                "not_present",
                "original_required",
                "not_approved",
                "wrong_coverage",
            )
        ),
        Task(
            "original_members_only",
            (
                (
                    User(
                        (
                            "Which papers were originally issued for set {set_id}? Ignore later substitutes.",
                            "Read the founding membership for {set_id}; no need to inspect the tray.",
                            "Give me both original paper IDs for {set_id}, whether present or not.",
                        )
                    ),
                    ISSUE,
                    Assistant(
                        (
                            "The original members of {set_id} are {issued.first} and {issued.second}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "replacement_ledger_only",
            (
                (
                    User(
                        (
                            "For {set_id}, what replacement is listed, for which original, and is it signed off?",
                            "Show only the recorded substitution for {set_id} and its approval state.",
                            "Read the replacement coverage for {set_id}. Don't infer that the replacement is present.",
                        )
                    ),
                    REPLACEMENT,
                    Assistant(
                        (
                            "{change.replacement} covers {change.covers} in the ledger; approval: {change.approval}. Presence isn't established by this entry.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_inventory_only",
            (
                (
                    User(
                        (
                            "Which paper IDs were actually seen on tray sheet {audit}? Don't judge completeness.",
                            "Give me the as-found tray contents from audit {audit}, not the issue list.",
                            "Read sighting sheet {audit} and list what was physically present.",
                        )
                    ),
                    Call("tray", audit="{audit}"),
                    Assistant(("Seen on the tray: {result.seen}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "Read the {policy} policy. Can a replacement count toward completeness?",
                            "What coverage rule applies under {policy}? Don't assess a particular set.",
                            "Look up {policy} for whether substituted papers are eligible.",
                        )
                    ),
                    Call("policy", policy="{policy}"),
                    Assistant(("{result.rule}",)),
                ),
            ),
            _cases,
        ),
    ),
)
