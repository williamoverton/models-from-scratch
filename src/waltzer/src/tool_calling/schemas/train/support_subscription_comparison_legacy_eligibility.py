"""Compare plans and reconcile a legacy offer rule with independent enrollment evidence."""

from datetime import date, timedelta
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


def _assessment(rule, enrollment):
    status = enrollment["status"]
    if status == "never enrolled":
        return "ineligible", "legacy is closed to new signups"
    if status == "left legacy":
        return "ineligible", "leaving legacy ends the right to return"
    joined = enrollment["since"]
    if joined is None:
        return "unknown", "the original enrollment date is missing"
    if joined >= rule["before"]:
        return "ineligible", f"enrollment on {joined} is not before {rule['before']}"
    return "eligible", f"continuous enrollment since {joined} predates {rule['before']}"


def _build():
    rng = Random(50281)
    sheets, rules, enrollments, reviews, public = {}, {}, {}, {}, {}
    pools = {"agrees": [], "conflicts": [], "missing": []}
    for offset, number in enumerate(rng.sample(range(10000, 99999), 1120)):
        pair = f"PL-{number}"
        account = f"AC-{rng.randrange(10000, 99999)}"
        review_ref = f"RV-{rng.getrandbits(40):010x}"
        cutoff = date(2030, rng.randint(2, 11), rng.randint(2, 24))
        rule = {
            "before": cutoff.isoformat(),
            "new": "closed",
            "return": "closed",
            "continue": "uninterrupted only",
        }
        rules[pair] = rule
        current = rng.choice(("Reed", "Slope", "Fern", "Crest"))
        cost = rng.randint(12, 45)
        limit = rng.choice((20, 35, 50, 75))
        sheets[pair] = {
            "legacy_usd": cost,
            "legacy_gb": limit,
            "current": current,
            "current_usd": cost + rng.randint(3, 18),
            "current_gb": limit + rng.choice((15, 25, 50)),
        }
        public[pair] = {"open": current, "closed": "legacy"}
        status = ("active legacy", "left legacy", "never enrolled", "active legacy")[
            offset % 4
        ]
        delta = rng.choice((0, -1, 1, -30, -180, 5))
        missing = status == "active legacy" and (offset // 4) % 3 == 0
        since = (
            None
            if status == "never enrolled" or missing
            else (cutoff + timedelta(days=delta)).isoformat()
        )
        enrollment = {"status": status, "since": since, "review": review_ref}
        enrollments[account, pair] = enrollment

        # Separately recorded review verdict: stale approvals and denials are possible.
        desk = "eligible" if status == "active legacy" and delta < 0 else "ineligible"
        if (offset // 4) % 5 == 0:
            desk = "eligible" if desk == "ineligible" else "ineligible"
        if missing and rng.random() < 0.5:
            desk = "pending"
        reviews[review_ref] = {"verdict": desk}
        local, reason = _assessment(rule, enrollment)
        branch = "missing" if missing else "agrees" if local == desk else "conflicts"
        pools[branch].append(
            {
                "pair": pair,
                "account": account,
                "eligibility": local,
                "reason": reason,
                "enrollment_date": since or "not on file",
            }
        )
    return sheets, rules, enrollments, reviews, public, pools


SHEETS, RULES, ENROLLMENTS, REVIEWS, PUBLIC, POOLS = _build()


def _sheet(plan_pair):
    return SHEETS[plan_pair]


def _rule(plan_pair):
    return RULES[plan_pair]


def _enrollment(account, plan_pair):
    return ENROLLMENTS[account, plan_pair]


def _review(review_ref):
    return REVIEWS[review_ref]


def _signup(plan_pair):
    return PUBLIC[plan_pair]


def _cases(rng, count, *, outcome=None):
    pool = (
        [case for group in POOLS.values() for case in group]
        if outcome is None
        else POOLS[outcome]
    )
    yield from rng.sample(pool, count)


def _task(task_id, prompt, steps, reply, outcome=None):
    return Task(
        task_id,
        ((prompt, *steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


PAIR = Parameter(("plan_pair", "offer_comparison"))
ACCOUNT = Parameter(("account", "subscriber"))
PAIR_ARG = {"plan_pair": "{pair}"}
SHEET = Call("sheet", **PAIR_ARG, save_as="plans")
RULE = Call("rule", **PAIR_ARG, save_as="rules")
ENROLLMENT = Call("enrollment", **PAIR_ARG, account="{account}", save_as="entry")
REVIEW = Call("review", review_ref="{entry.review}", save_as="desk")
COMPARE = User(
    (
        "For {account} and {pair}, compare storage and monthly prices. Can this account use legacy under the rule and its eligibility review? Don't switch anything.",
        "Compare both offers in {pair} for {account}; check whether legacy is available using enrollment, the cutoff rule, and the desk verdict. No switching.",
        "I need a price and capacity comparison for {pair}, plus verified legacy eligibility for {account}. Leave the subscription alone.",
    )
)
PRICES = "Legacy: ${plans.legacy_usd}/month, {plans.legacy_gb} GB. {plans.current}: ${plans.current_usd}/month, {plans.current_gb} GB."

SCHEMA = Schema(
    id="support_subscription_comparison_legacy_eligibility",
    tools=(
        Tool(
            "sheet",
            ("read_plan_comparison", "get_offer_terms"),
            (
                "Read both offers' monthly USD prices and capacities.",
                "Fetch legacy and current storage plan terms, without eligibility.",
            ),
            (PAIR,),
        ),
        Tool(
            "rule",
            ("read_legacy_enrollment_rule", "get_grandfathering_cutoff"),
            (
                "Read the exclusive signup cutoff and continuation or return rules.",
                "Fetch requirements for retaining legacy access.",
            ),
            (PAIR,),
        ),
        Tool(
            "enrollment",
            ("read_enrollment_history", "get_legacy_membership"),
            (
                "Read original legacy date, continuity status and review reference.",
                "Fetch the account's legacy enrollment record for this offer pair.",
            ),
            (PAIR, ACCOUNT),
        ),
        Tool(
            "review",
            ("read_legacy_desk_review", "get_entitlement_verdict"),
            (
                "Read the separately recorded legacy eligibility decision.",
                "Fetch the support desk verdict by its review reference.",
            ),
            (Parameter(("review_ref", "desk_record")),),
        ),
        Tool(
            "signup",
            ("read_public_signup", "get_open_enrollment_offers"),
            (
                "Read public availability for brand-new subscribers.",
                "List which of the two offers accepts public signup.",
            ),
            (PAIR,),
        ),
    ),
    tasks=(
        _task(
            "agrees",
            COMPARE,
            (SHEET, RULE, ENROLLMENT, REVIEW),
            PRICES + " Legacy: {eligibility}; {reason}. The desk agrees.",
            "agrees",
        ),
        _task(
            "review_conflicts",
            COMPARE,
            (SHEET, RULE, ENROLLMENT, REVIEW),
            PRICES
            + " Rule outcome: {eligibility}; {reason}. The desk says {desk.verdict}, so eligibility isn't verified.",
            "conflicts",
        ),
        _task(
            "missing_enrollment_date",
            COMPARE,
            (SHEET, RULE, ENROLLMENT, REVIEW),
            PRICES
            + " The desk says {desk.verdict}, but the enrollment date is missing. I can't verify the cutoff.",
            "missing",
        ),
        _task(
            "public_signup",
            User(
                (
                    "Which offer in {pair} accepts a completely new subscriber?",
                    "Check public sign-up for {pair}. I'm not asking about a grandfathered account.",
                    "For a new customer with no history, what's open in {pair}?",
                )
            ),
            (Call("signup", **PAIR_ARG, save_as="signup"),),
            "{signup.open} is open to new subscribers; {signup.closed} isn't.",
        ),
        _task(
            "rule_only",
            User(
                (
                    "For {pair}, what is the legacy date cutoff, and can someone return after leaving?",
                    "Read the {pair} grandfathering policy: does enrollment on the cutoff day count, and is return allowed?",
                    "For {pair}, give me the legacy date test and whether continuation has to be uninterrupted.",
                )
            ),
            (RULE,),
            "Enrollment must be before {rules.before}; continued access must be uninterrupted. Return is closed.",
        ),
        _task(
            "enrollment_only",
            User(
                (
                    "For {account} in {pair}, what's the recorded legacy enrollment status and original date? No eligibility ruling yet.",
                    "Look up {account}'s history for {pair}: have they kept legacy or left, and what's the start date on file?",
                    "For {pair}, what does the raw enrollment record say about {account}'s continuity and start date?",
                )
            ),
            (ENROLLMENT,),
            "Enrollment: {entry.status}. Original date: {enrollment_date}.",
        ),
        _task(
            "unspecified_preference",
            User(
                (
                    "Which is better in {pair}? I haven't set a budget or storage target. Don't change plans.",
                    "Compare the {pair} offers. I'm not sure whether to prioritize more space or a smaller bill.",
                    "Can you tell which offer in {pair} is better? I haven't decided whether storage or price matters more.",
                )
            ),
            (SHEET,),
            PRICES
            + " Legacy costs less if eligible; the current offer has more storage. Which matters more to you?",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("sheet", _sheet),
        ("rule", _rule),
        ("enrollment", _enrollment),
        ("review", _review),
        ("signup", _signup),
    )
}
