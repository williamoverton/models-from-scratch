"""Compare fictional pass quotas under calendar and whole-month rules."""

from calendar import monthrange
from datetime import date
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


CALENDAR_RULE = "Weight both quotas by actual days; cutover is first new day. Round final total half up."
MONTH_RULE = "Use the quota active on day 1 for the whole month."


def _calendar_total(length, old_days, old, new):
    weighted = old * old_days + new * (length - old_days)
    return (2 * weighted + length) // (2 * length)


def _totals(cutover, old, new):
    length = monthrange(cutover.year, cutover.month)[1]
    return _calendar_total(
        length, cutover.day - 1, old, new
    ), new if cutover.day == 1 else old


def _records():
    rng = Random(27903)
    refs = rng.sample(range(1000, 10000), 2 * 480)
    for i in range(0, len(refs), 2):
        order, snapshot = f"O{refs[i]}", f"S{refs[i + 1]}"
        year = rng.choice((2026, 2027, 2028))
        month = rng.randint(1, 12)
        length = monthrange(year, month)[1]
        cutover = date(
            year,
            month,
            rng.choice((1, length, rng.randint(2, length - 1), length // 2 + 1)),
        )
        old, new = rng.sample(range(2, 17), 2)
        election = rng.choice(("calendar", "whole month", "unfiled"))
        # The separate roster export reflects the method actually used by the
        # clerk, which can differ from the filed basis and admit boundary errors.
        method = rng.choice(("day-weighted", "day-one", "late cutover", "entry error"))
        if method == "day-one":
            posted = new if cutover.day == 1 else old
        elif method == "entry error":
            posted = rng.randint(1, 17)
        else:
            old_days = cutover.day - 1 + (method == "late cutover")
            posted = _calendar_total(length, old_days, old, new)
        yield order, (snapshot, cutover, old, new, election, posted)


ORDERS = dict(_records())
BY_SNAPSHOT = {record[0]: order for order, record in ORDERS.items()}


def _change(order):
    snapshot, cutover, old, new, _, _ = ORDERS[order]
    return {
        "snapshot": snapshot,
        "cutover": str(cutover),
        "old_quota": old,
        "new_quota": new,
    }


def _rules(order):
    return {"calendar": CALENDAR_RULE, "whole_month": MONTH_RULE}


def _compare(snapshot):
    _, cutover, old, new, _, _ = ORDERS[BY_SNAPSHOT[snapshot]]
    length = monthrange(cutover.year, cutover.month)[1]
    days = cutover.day - 1
    calendar, whole = _totals(cutover, old, new)
    weighted = old * days + new * (length - days)
    return {
        "old_days": days,
        "new_days": length - days,
        "unrounded": f"{weighted}/{length}",
        "calendar": calendar,
        "whole_month": whole,
    }


def _election(order):
    return {"basis": ORDERS[order][4]}


def _roster(order):
    return {"posted": ORDERS[order][5]}


def _match(order):
    _, cutover, old, new, _, posted = ORDERS[order]
    calendar, whole = _totals(cutover, old, new)
    if posted == calendar == whole:
        return "both"
    if posted == calendar:
        return "calendar"
    if posted == whole:
        return "whole"
    return "neither"


def _cases(rng, count, *, match=None):
    pool = tuple(order for order in ORDERS if match is None or _match(order) == match)
    for order in rng.choices(pool, k=count):
        yield {"order": order}


CHANGE = Call("change", order="{order}", save_as="change")
COMPARE = Call("compare", snapshot="{change.snapshot}", save_as="calc")
ROSTER = Call("roster", order="{order}", save_as="roster")
AUDIT = User(
    (
        "Does the quota posted on {order} match calendar proration, whole-month treatment, both, or neither?",
        "Reconcile {order}'s roster total with both calculation bases. Don't change the quota.",
        "Audit the actual pass count on {order} against both methods; tell me which results it matches.",
    )
)


def _audit(match, reply):
    return Task(
        f"audit_{match}",
        ((AUDIT, CHANGE, COMPARE, ROSTER, Assistant((reply,))),),
        partial(_cases, match=match),
    )


ORDER = Parameter(("order", "change_ref"))
SCHEMA = Schema(
    id="coworking_daypass_plan_change_proration_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "change",
            ("read_plan_change", "get_quota_inputs"),
            (
                "Read cutover, old and new quotas, and snapshot ref.",
                "Get filed change inputs for pass calculation.",
            ),
            (ORDER,),
        ),
        Tool(
            "rules",
            ("read_proration_terms", "get_quota_basis_rules"),
            (
                "Read both day allocation and rounding rules.",
                "Get documented calendar and whole-month terms.",
            ),
            (ORDER,),
        ),
        Tool(
            "compare",
            ("compare_quota_methods", "calculate_both_prorations"),
            (
                "Calculate calendar and whole-month quotas from the change snapshot.",
                "Compare the two pass counts using the filed cutover and rounding.",
            ),
            (Parameter(("snapshot", "input_ref")),),
        ),
        Tool(
            "election",
            ("read_filed_basis", "get_basis_election"),
            (
                "Read the selected basis, if filed.",
                "Get the recorded method election, not a posted quota.",
            ),
            (ORDER,),
        ),
        Tool(
            "roster",
            ("read_posted_quota", "get_roster_total"),
            (
                "Read actual quota in the independent roster.",
                "Get the posted pass total without recalculating.",
            ),
            (ORDER,),
        ),
    ),
    tasks=(
        Task(
            "rules_only",
            (
                (
                    User(
                        (
                            "What are the day-count and rounding rules for both bases on {order}?",
                            "On {order}, explain the cutoff conventions, without calculating passes.",
                            "Read the proration terms for {order}. I only want the two rules.",
                        )
                    ),
                    Call("rules", order="{order}"),
                    Assistant(
                        (
                            "Calendar: {result.calendar} Whole month: {result.whole_month}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "basis_only",
            (
                (
                    User(
                        (
                            "I might change the basis on {order} later. Which one is filed now?",
                            "Before deciding on a change for {order}, check whether a basis was selected.",
                            "Read the recorded election for {order}; don't pick one for me.",
                        )
                    ),
                    Call("election", order="{order}"),
                    Assistant(("Recorded basis: {result.basis}. Nothing changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "posted_only",
            (
                (
                    User(
                        (
                            "How many passes actually appear in the roster for {order}?",
                            "Read the posted total on {order}; I don't need a proration.",
                            "For {order}, show me the filed quota, not either estimate.",
                        )
                    ),
                    ROSTER,
                    Assistant(("Posted quota: {roster.posted} passes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "calculate",
            (
                (
                    User(
                        (
                            "Compare calendar and whole-month passes for {order}, including how the cutover counts.",
                            "Calculate both quota options on {order}; show the split of old and new days.",
                            "Before picking a basis for {order}, give me the two pass totals and the calendar rounding.",
                        )
                    ),
                    CHANGE,
                    COMPARE,
                    Assistant(
                        (
                            "Calendar: {calc.old_days} old and {calc.new_days} new days, {calc.unrounded} rounded half up to {calc.calendar}. Whole month: {calc.whole_month} passes at the day-one rate.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _audit(
            "both",
            "Posted {roster.posted} matches both methods. The count alone doesn't identify the basis used.",
        ),
        _audit(
            "calendar",
            "Posted {roster.posted} matches calendar ({calc.calendar}), not whole month ({calc.whole_month}).",
        ),
        _audit(
            "whole",
            "Posted {roster.posted} matches whole month ({calc.whole_month}), not calendar ({calc.calendar}).",
        ),
        _audit(
            "neither",
            "Posted {roster.posted} matches neither calendar ({calc.calendar}) nor whole month ({calc.whole_month}).",
        ),
    ),
)
SIMULATIONS = {
    "change": (direct_case, _change),
    "rules": (direct_case, _rules),
    "compare": (direct_case, _compare),
    "election": (direct_case, _election),
    "roster": (direct_case, _roster),
}
