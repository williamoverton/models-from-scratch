"""Review a flagged fictional subscription seat without changing access or billing."""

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


USAGE = ("complete: zero activity", "complete: activity found", "incomplete logs")
RATES_USD = (12, 16, 20, 24, 30, 48)


def _allocation(subscription):
    rng = Random(f"seat roster {subscription}")
    return {
        "seat": f"S{rng.randrange(100000, 999999)}",
        "role": rng.choice(("editor", "dispatcher", "report viewer", "scheduler")),
    }


def _usage(seat):
    rng = Random(f"activity export {seat}")
    return {"last_30_days": rng.choice(USAGE)}


def _terms(subscription):
    rng = Random(f"billing terms {subscription}")
    return {
        "renewal": (date(2027, 1, 1) + timedelta(days=rng.randrange(90))).isoformat(),
        "seat_usd": rng.choice(RATES_USD),
        "now": "access ends today; no current-cycle refund",
        "renew": "access ends at renewal; no current-cycle refund",
    }


def _billing_preview(subscription):
    # This archived billing run can predate the current rates.
    return {
        "next_cycle_savings_usd": Random(
            f"saved billing preview {subscription}"
        ).choice(RATES_USD)
    }


def _stage(subscription, seat, effective_on):
    terms = _terms(subscription)
    if (
        seat != _allocation(subscription)["seat"]
        or effective_on != terms["renewal"]
        or _usage(seat)["last_30_days"] != USAGE[0]
    ):
        return {"status": "not drafted"}
    return {"status": "draft only", "next_cycle_savings_usd": terms["seat_usd"]}


def _cases(rng, count, *, usage=None, preview_matches=None):
    for _ in range(count):
        while True:
            subscription = f"P{rng.randrange(100000, 999999)}"
            seat = _allocation(subscription)["seat"]
            if usage is not None and _usage(seat)["last_30_days"] != usage:
                continue
            if preview_matches is not None:
                matches = (
                    _billing_preview(subscription)["next_cycle_savings_usd"]
                    == _terms(subscription)["seat_usd"]
                )
                if matches != preview_matches:
                    continue
            yield {"subscription": subscription, "seat": seat}
            break


SUB = Parameter(("subscription", "plan_ref"))
SEAT = Parameter(("seat", "seat_ref"))
ALLOC = Call("allocation", subscription="{subscription}", save_as="allocation")
TERMS = Call("terms", subscription="{subscription}", save_as="terms")
HISTORY = Call("usage", seat="{allocation.seat}", save_as="history")
PREVIEW = Call("preview", subscription="{subscription}", save_as="preview")
PLAN = User(
    (
        "For {subscription}, draft removal of the flagged seat at renewal only if complete 30-day logs show no activity. Preserve access now; don't apply anything.",
        "Please check the flagged seat on {subscription}. If complete 30-day records show zero use, stage a renewal-only removal. Never revoke access now or apply the plan.",
        "Stage, don't execute, a renewal removal for {subscription}'s flagged seat only after confirming complete logs with no activity in 30 days. Keep access until renewal.",
    )
)
VERIFY = User(
    (
        "Does {subscription}'s saved billing preview for dropping one seat at renewal match the current plan terms? Read only.",
        "Check the saved one-seat renewal savings for {subscription} against the current seat rate; don't change the plan.",
        "Reconcile the current plan rate for {subscription} with its saved estimate for removing one seat next cycle. No changes.",
    )
)

SCHEMA = Schema(
    id="small_business_subscription_seat_plan",
    offer_all_tools=True,
    tools=(
        Tool(
            "allocation",
            ("read_flagged_seat", "lookup_seat_assignment"),
            (
                "Read the flagged seat and role on a subscription.",
                "Find which assigned seat is up for review.",
            ),
            (SUB,),
        ),
        Tool(
            "usage",
            ("read_seat_activity", "lookup_usage_history"),
            (
                "Read use and log completeness over the last 30 days.",
                "Check recorded seat activity and coverage for 30 days.",
            ),
            (SEAT,),
        ),
        Tool(
            "terms",
            ("read_seat_terms", "read_billing_cycle_policy"),
            (
                "Read renewal date, per-seat price and access effects.",
                "Get plan pricing and removal rules for both effective dates.",
            ),
            (SUB,),
        ),
        Tool(
            "preview",
            ("read_saved_seat_preview", "saved_renewal_estimate"),
            (
                "Read saved next-cycle savings for a one-seat removal.",
                "Get the billing preview on file for removing one seat at renewal.",
            ),
            (SUB,),
        ),
        Tool(
            "stage",
            ("draft_seat_removal", "stage_renewal_plan"),
            (
                "Create a dated removal draft; do not activate it.",
                "Stage one seat's future removal without changing access or billing.",
            ),
            (SUB, SEAT, Parameter(("effective_on", "removal_date"))),
        ),
    ),
    tasks=(
        Task(
            "plan_idle",
            (
                (
                    PLAN,
                    ALLOC,
                    HISTORY,
                    TERMS,
                    Call(
                        "stage",
                        subscription="{subscription}",
                        seat="{allocation.seat}",
                        effective_on="{terms.renewal}",
                    ),
                    Assistant(
                        (
                            "I drafted removal of {allocation.seat} for {terms.renewal}, saving ${result.next_cycle_savings_usd} next cycle if applied. Access and billing have not changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, usage=USAGE[0]),
        ),
        Task(
            "plan_active",
            (
                (
                    PLAN,
                    ALLOC,
                    HISTORY,
                    Assistant(
                        (
                            "Complete logs show activity on {allocation.seat} in the last 30 days. I left access and billing alone and did not draft removal.",
                        )
                    ),
                ),
            ),
            partial(_cases, usage=USAGE[1]),
        ),
        Task(
            "plan_unknown",
            (
                (
                    PLAN,
                    ALLOC,
                    HISTORY,
                    Assistant(
                        (
                            "The 30-day logs for {allocation.seat} are incomplete, so I can't establish that it was unused. No draft or changes; wait for complete records.",
                        )
                    ),
                ),
            ),
            partial(_cases, usage=USAGE[2]),
        ),
        Task(
            "timing_comparison",
            (
                (
                    User(
                        (
                            "For {subscription}, compare removing one seat today or at renewal: when does access end and what happens to cost? Don't draft either.",
                            "Would I save more by removing a seat now on {subscription}, and when would access stop? Compare with waiting for renewal.",
                            "Give me the immediate and renewal options for {subscription}: access cutoff, this-cycle refund and next-cycle savings. Just explain.",
                        )
                    ),
                    TERMS,
                    Assistant(
                        (
                            "Remove now and {terms.now}. Remove at renewal on {terms.renewal} and {terms.renew}. Either way the next cycle costs ${terms.seat_usd} less. Nothing was staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "usage_only",
            (
                (
                    User(
                        (
                            "Read the last 30 days of usage for seat {seat}. Are the logs complete?",
                            "For {seat}, tell me whether the 30-day activity records are complete and whether they show any use.",
                            "Check {seat}'s usage report only, including gaps in its 30-day window.",
                        )
                    ),
                    Call("usage", seat="{seat}"),
                    Assistant(("30-day status for {seat}: {result.last_30_days}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "allocation_only",
            (
                (
                    User(
                        (
                            "Which seat is flagged on {subscription}, and what role is assigned to it?",
                            "Find the flagged seat's ID and role for {subscription}. Don't assess usage yet.",
                            "Just read the flagged assignment on {subscription}: seat and role.",
                        )
                    ),
                    ALLOC,
                    Assistant(
                        (
                            "Seat {allocation.seat} is flagged; its assigned role is {allocation.role}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_match",
            (
                (
                    VERIFY,
                    TERMS,
                    PREVIEW,
                    Assistant(
                        (
                            "The saved savings and current one-seat rate both show ${terms.seat_usd} for the next cycle. No changes.",
                        )
                    ),
                ),
            ),
            partial(_cases, preview_matches=True),
        ),
        Task(
            "verify_mismatch",
            (
                (
                    VERIFY,
                    TERMS,
                    PREVIEW,
                    Assistant(
                        (
                            "The saved estimate is ${preview.next_cycle_savings_usd}, but the current one-seat rate implies ${terms.seat_usd} savings at renewal. I left the plan alone.",
                        )
                    ),
                ),
            ),
            partial(_cases, preview_matches=False),
        ),
    ),
)

SIMULATIONS = {
    "allocation": (direct_case, _allocation),
    "usage": (direct_case, _usage),
    "terms": (direct_case, _terms),
    "preview": (direct_case, _billing_preview),
    "stage": (direct_case, _stage),
}
