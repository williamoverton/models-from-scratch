"""Compare exact sheet carryforward under two debit rounding rules."""

from fractions import Fraction
from functools import partial
from math import ceil
import random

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


def _bundles():
    rng = random.Random(71638)
    for number in rng.sample(range(10000, 99999), 384):
        bundle = f"B{number}"
        ticket, claim = (f"E{n}" for n in rng.sample(range(100, 999), 2))
        items = rng.randint(2, 8)
        per_item = rng.choice(
            (
                Fraction(1, 3),
                Fraction(2, 5),
                Fraction(3, 8),
                Fraction(3, 4),
                Fraction(5, 6),
            )
        )
        opening = rng.randint(items + 2, items + 10) + rng.choice(
            (Fraction(1, 4), Fraction(2, 3), Fraction(3, 8))
        )
        method = rng.choice(("bundle", "per-item"))
        # Archived clerk worksheet fields are distinct from the intake ticket.
        billed_items = 1 if method == "bundle" else items
        each = per_item * items / billed_items
        clerk_debit = billed_items * (-(-each.numerator // each.denominator))
        posted = opening - clerk_debit + rng.choice((0, 0, 0, Fraction(1, 2), -1))
        gap = rng.choice(
            ("gift tag missing", "sheet lot missing", "duplicate attribution dispute")
        )
        yield bundle, (ticket, items, per_item, opening, claim, gap, method, posted)


BUNDLES = dict(_bundles())


def _ticket(bundle):
    ticket, items, per_item, opening, claim, gap, _, _ = BUNDLES[bundle]
    return {
        "ticket": ticket,
        "opening": str(opening),
        "confirmed": f"{items} × {per_item} sheets",
        "held": claim,
        "gap": gap,
    }


def _balances(items, per_item, opening):
    return {
        "bundle": opening - ceil(items * per_item),
        "per-item": opening - items * ceil(per_item),
    }


def _calculate(bundle, ticket):
    expected, items, per_item, opening, claim, _, _, _ = BUNDLES[bundle]
    if ticket != expected:
        return {
            "error": "Ticket does not identify this bundle's confirmed allocations."
        }
    balances = _balances(items, per_item, opening)
    return {
        "exact_use": str(items * per_item),
        "bundle": str(balances["bundle"]),
        "per_item": str(balances["per-item"]),
        "held": claim,
    }


def _posting(bundle):
    *_, method, posted = BUNDLES[bundle]
    return {"method": method, "carry": str(posted)}


def _claim(bundle, evidence):
    _, _, _, _, claim, gap, _, _ = BUNDLES[bundle]
    if evidence != claim:
        return {"status": "not found", "gap": "no matching allocation evidence"}
    return {"status": "unresolved", "gap": gap}


def _rules(bundle):
    return {
        "bundle": "sum confirmed uses, round debit up once",
        "per_item": "round each confirmed debit up, then sum",
        "carry": "opening less debit, without rounding opening or carry",
        "held": "keep unresolved evidence outside both debits",
    }


def _cases(rng, count, *, match=None):
    keys = list(BUNDLES)
    if match is not None:
        keys = [bundle for bundle in keys if _agrees(bundle) == match]
    for _ in range(count):
        bundle = rng.choice(keys)
        yield {"bundle": bundle, "evidence": BUNDLES[bundle][4]}


def _agrees(bundle):
    _, items, per_item, opening, _, _, method, posted = BUNDLES[bundle]
    return _balances(items, per_item, opening)[method] == posted


TICKET = Call("ticket", bundle="{bundle}", save_as="intake")
CALCULATE = Call(
    "calculate", bundle="{bundle}", ticket="{intake.ticket}", save_as="computed"
)
POSTING = Call("posting", bundle="{bundle}", save_as="posted")
BALANCES = "Exact confirmed use: {computed.exact_use} sheets. Carry: {computed.bundle} by bundle, {computed.per_item} per item. {computed.held} stays open ({intake.gap})."
AUDIT = User(
    (
        "For {bundle}, compute both carries, then check the clerk's posting against its stated rounding method. Keep unresolved claims open.",
        "Audit {bundle}: compare the posted carry to the appropriate replay, and show both rounding options without resolving claims.",
        "Does {bundle}'s archived carry match its rounding method? Show both exact closing balances and flag held evidence.",
    )
)


def _audit(match):
    verdict = "matches" if match else "does not match"
    reply = Assistant(
        (
            f"Posted {{posted.carry}} sheets ({{posted.method}}) {verdict} its replay. "
            + BALANCES,
        )
    )
    return Task(
        "posting_matches" if match else "posting_differs",
        ((AUDIT, TICKET, CALCULATE, POSTING, reply),),
        partial(_cases, match=match),
    )


BUNDLE = Parameter(("bundle", "wrap_bundle"))
SCHEMA = Schema(
    id="gift_wrap_ledger_bundle_fraction_carryforward",
    offer_all_tools=True,
    tools=(
        Tool(
            "ticket",
            ("read_bundle_ticket", "get_sheet_fraction_intake"),
            (
                "Read confirmed use and held evidence.",
                "Get opening and item fractions for calculation.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "calculate",
            ("compute_fractional_carry", "compare_carry_rules"),
            (
                "Compute carry under both debit rules.",
                "Replay rounding from a confirmed ticket.",
            ),
            (BUNDLE, Parameter(("ticket", "intake_ref"))),
        ),
        Tool(
            "posting",
            ("read_clerk_carry", "get_posted_sheet_balance"),
            (
                "Read the archived carry and rule.",
                "Get the clerk's independent close entry.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "claim",
            ("read_allocation_claim", "inspect_held_evidence"),
            (
                "Read evidence for one allocation claim.",
                "Check a claim's unresolved attribution.",
            ),
            (BUNDLE, Parameter(("evidence", "claim_ref"))),
        ),
        Tool(
            "rules",
            ("read_carry_rounding", "get_sheet_debit_policy"),
            (
                "Read debit rounding rules.",
                "Get the policy for rounding and held claims.",
            ),
            (BUNDLE,),
        ),
    ),
    tasks=(
        _audit(True),
        _audit(False),
        Task(
            "compare_methods",
            (
                (
                    User(
                        (
                            "Compare both exact carryforward balances for {bundle} using only confirmed allocations; don't check the posting.",
                            "For {bundle}, what carries under rounding per bundle versus per item? Exclude held evidence.",
                            "Compute the two possible carries for {bundle} from its ticket, not from the clerk's posting.",
                        )
                    ),
                    TICKET,
                    CALCULATE,
                    Assistant((BALANCES,)),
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
                            "Tell me what carry and method the clerk actually posted for {bundle}; no recalculation.",
                            "Read the archived entry for {bundle}, not the intake ticket.",
                            "For {bundle}, I just want the posted sheet balance and its rounding rule.",
                        )
                    ),
                    POSTING,
                    Assistant(
                        (
                            "The clerk posted {posted.carry} sheets using {posted.method} rounding.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "held_claim",
            (
                (
                    User(
                        (
                            "Could I add {evidence} to {bundle}'s debit? Check the allocation evidence before counting it.",
                            "Check {evidence} for {bundle}: what evidence would we need before charging it?",
                            "For {bundle}, inspect claim {evidence} and tell me whether it belongs in confirmed use.",
                        )
                    ),
                    Call("claim", bundle="{bundle}", evidence="{evidence}"),
                    Assistant(
                        (
                            "Leave {evidence} {result.status} and outside the debit: {result.gap}.",
                        )
                    ),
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
                            "Read the rounding policy for {bundle}; don't calculate amounts.",
                            "For {bundle}, which part rounds and how do the two rules differ? I want just the policy.",
                            "Explain {bundle}'s debit rounding and carry rules without replaying its ticket.",
                        )
                    ),
                    Call("rules", bundle="{bundle}"),
                    Assistant(
                        (
                            "Bundle: {result.bundle}. Per item: {result.per_item}. Carry: {result.carry}. Held: {result.held}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "ticket": (direct_case, _ticket),
    "calculate": (direct_case, _calculate),
    "posting": (direct_case, _posting),
    "claim": (direct_case, _claim),
    "rules": (direct_case, _rules),
}
