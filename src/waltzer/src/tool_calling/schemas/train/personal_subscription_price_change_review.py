from datetime import date, timedelta
from decimal import Decimal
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


def _terms(subscription):
    rng = Random(f"notice:{subscription}")
    current = rng.choice(("5.99", "8.50", "12.00", "14.99", "21.00"))
    revised = f"{Decimal(current) + rng.choice((1, 2, 3, 5)):.2f}"
    starts = date(2025, 1, 15) + timedelta(days=rng.randrange(330))
    return current, revised, starts


def cases(rng, count):
    for _ in range(count):
        sub = f"SB-{rng.randrange(10000, 100000)}"
        old, new, starts = _terms(sub)
        cycle = starts + timedelta(days=rng.randrange(-29, 30))
        yield {
            "subscription": sub,
            "proposed_cycle": cycle.isoformat(),
            "old": old,
            "new": new,
            "effective": starts.isoformat(),
        }


def notice(subscription):
    old, new, starts = _terms(subscription)
    return {
        "old": old,
        "new": new,
        "effective": starts.isoformat(),
        "basis": "cycle start; no proration",
    }


def statement(subscription):
    old, new, starts = _terms(subscription)
    rng = Random(f"statement:{subscription}")
    cycle = starts + timedelta(days=rng.choice((-21, -5, -1, 0, 1, 8, 22)))
    base = new if cycle >= starts else old
    base = rng.choice((base, base, base, old, new))
    posted = cycle + timedelta(days=rng.randrange(5))
    extras = rng.choice(("0.00", "1.49", "3.00", "6.50"))
    return {
        "bill": f"{subscription}-1",
        "cycle": cycle.isoformat(),
        "posted": posted.isoformat(),
        "base": base,
        "extras": extras,
    }


def base_rate(cycle, effective, old, new):
    return new if date.fromisoformat(cycle) >= date.fromisoformat(effective) else old


def compare_base(expected, charged):
    delta = Decimal(charged) - Decimal(expected)
    if delta > 0:
        return f"base charge is ${delta:.2f} above the notice rate"
    if delta < 0:
        return f"base charge is ${-delta:.2f} below the notice rate"
    return "base charge matches the notice rate"


def draft_query(bill, expected, charged):
    if charged == expected:
        return f"For {bill}, the ${charged} base charge matches the notice. Can you itemize any separate fees?"
    return f"For {bill}, the base charge is ${charged}, but the notice implies ${expected}. Can you explain the difference?"


_NOTICE = Call("notice", save_as="terms", subscription="{subscription}")
_STATEMENT = Call("statement", save_as="invoice", subscription="{subscription}")
_BILLED_RATE = Call(
    "rate",
    save_as="expected",
    cycle="{invoice.cycle}",
    effective="{terms.effective}",
    old="{terms.old}",
    new="{terms.new}",
)

SCHEMA = Schema(
    id="personal_subscription_price_change_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "notice",
            ("read_price_notice", "lookup_subscription_terms"),
            (
                "Read both rates, effective date, and cycle rule from the notice.",
                "Find the pricing notice for a subscription.",
            ),
            (Parameter(("subscription", "plan_ref")),),
        ),
        Tool(
            "statement",
            ("read_subscription_bill", "lookup_posted_statement"),
            (
                "Read cycle start, posting date, base charge and extras.",
                "Retrieve actual statement charges for the subscription.",
            ),
            (Parameter(("subscription", "billing_ref")),),
        ),
        Tool(
            "rate",
            ("price_for_cycle", "apply_notice_rate"),
            (
                "Pick old or new base rate by cycle start, without proration.",
                "Compute the non-prorated base fee under the effective date.",
            ),
            (
                Parameter(("cycle", "cycle_start")),
                Parameter(("effective", "effective_date")),
                Parameter(("old", "former_rate")),
                Parameter(("new", "revised_rate")),
            ),
        ),
        Tool(
            "compare",
            ("compare_base_charge", "reconcile_billed_rate"),
            (
                "Compare expected and posted base amounts only.",
                "Measure the base fee difference, excluding add-ons and tax.",
            ),
            (
                Parameter(("expected", "notice_rate")),
                Parameter(("charged", "actual_base")),
            ),
        ),
        Tool(
            "draft",
            ("draft_billing_question", "prepare_unsent_billing_note"),
            (
                "Draft an unsent question about the statement's base charge.",
                "Write a billing inquiry without sending it or opening a dispute.",
            ),
            (
                Parameter(("bill", "statement_id")),
                Parameter(("expected", "notice_rate")),
                Parameter(("charged", "actual_base")),
            ),
        ),
    ),
    tasks=(
        Task(
            "notice_terms",
            (
                (
                    User(
                        (
                            "When does the price change for {subscription}, and which cycles get the new rate?",
                            "Read {subscription}'s price-change notice; I don't need the statement.",
                            "What rates and effective date did the notice give for {subscription}?",
                        )
                    ),
                    _NOTICE,
                    Assistant(
                        (
                            "The base goes from ${terms.old} to ${terms.new} for cycles starting on or after "
                            "{terms.effective}, without proration.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "posted_bill",
            (
                (
                    User(
                        (
                            "What base fee and extras actually appeared on {subscription}'s statement?",
                            "Show me the posted charge breakdown for {subscription}, not the new price announcement.",
                            "For {subscription}, give me the actual cycle, posting date and amounts billed.",
                        )
                    ),
                    _STATEMENT,
                    Assistant(
                        (
                            "{invoice.bill}: ${invoice.base} base and ${invoice.extras} in extras; cycle starts "
                            "{invoice.cycle}, posted {invoice.posted}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "rate_projection",
            (
                (
                    User(
                        (
                            "Under the notice for {subscription}, what would a cycle starting {proposed_cycle} cost before extras?",
                            "Check the announced base price for {subscription} if its next cycle starts {proposed_cycle}.",
                            "Use {subscription}'s notice to price a hypothetical cycle beginning {proposed_cycle}; don't look at charges.",
                        )
                    ),
                    _NOTICE,
                    Call(
                        "rate",
                        cycle="{proposed_cycle}",
                        effective="{terms.effective}",
                        old="{terms.old}",
                        new="{terms.new}",
                    ),
                    Assistant(
                        (
                            "A cycle starting {proposed_cycle} has a ${result} base fee under the notice.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "quoted_terms",
            (
                (
                    User(
                        (
                            "The notice for {subscription} says ${old} before {effective}, ${new} for cycles starting on or after, with no proration. "
                            "What's the base fee if the cycle starts {proposed_cycle}?",
                            "For {subscription}, use my notice: cycles starting on/after {effective} cost ${new}; earlier ones cost ${old}. "
                            "No proration. Price the cycle starting {proposed_cycle}.",
                            "{subscription}'s notice switches the base from ${old} to ${new} on {effective} by cycle start, no proration. "
                            "What does a {proposed_cycle} start pay?",
                        )
                    ),
                    Call(
                        "rate",
                        cycle="{proposed_cycle}",
                        effective="{effective}",
                        old="{old}",
                        new="{new}",
                    ),
                    Assistant(
                        ("The base fee for that cycle is ${result}, before extras.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "billing_review",
            (
                (
                    User(
                        (
                            "Did {subscription}'s base fee follow the notice? Reconcile the bill, but don't contact billing.",
                            "Compare the actual base charge on {subscription} to the notice for its cycle. This is just a review.",
                            "Check the billed rate against the price-change notice for {subscription}; don't open a dispute.",
                        )
                    ),
                    _STATEMENT,
                    _NOTICE,
                    _BILLED_RATE,
                    Call("compare", expected="{expected}", charged="{invoice.base}"),
                    Assistant(
                        (
                            "Cycle start {invoice.cycle} controls, not the posting date. Expected ${expected}, billed "
                            "${invoice.base}: {result}. Extras aren't part of the base comparison.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "query_handoff",
            (
                (
                    User(
                        (
                            "Check {subscription}'s bill against the notice and draft a billing question. Do not send it.",
                            "Write an unsent note about the actual and expected base fees on {subscription}; check the notice first.",
                            "For {subscription}, work out the base fee from the notice, then draft a question to billing without filing anything.",
                        )
                    ),
                    _STATEMENT,
                    _NOTICE,
                    _BILLED_RATE,
                    Call(
                        "draft",
                        bill="{invoice.bill}",
                        expected="{expected}",
                        charged="{invoice.base}",
                    ),
                    Assistant(("Unsent draft: {result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "billing_intake",
            (
                (
                    User(
                        (
                            "{subscription} looks dearer; show me this bill first. I haven't decided whether to challenge it.",
                            "Can we look into {subscription}? For now pull the posted statement so I can decide what to do.",
                            "I'm undecided about escalating {subscription}'s charge. Start with the balance breakdown, please.",
                        )
                    ),
                    _STATEMENT,
                    Assistant(
                        (
                            "The posted bill has a ${invoice.base} base charge and ${invoice.extras} in extras. "
                            "I haven't contacted billing or opened a dispute.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "notice": (direct_case, notice),
    "statement": (direct_case, statement),
    "rate": (direct_case, base_rate),
    "compare": (direct_case, compare_base),
    "draft": (direct_case, draft_query),
}
