"""Classify activity windows under fictional notice rules, not real law."""

from datetime import date, timedelta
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


ACTIVITIES = ("display", "stall", "rehearsal", "delivery")
LABELS = ("full", "partial", "none")


def _span(start, end):
    return f"{start}/{end}"


def _fixtures():
    rng = Random(51942)
    rules = {
        f"R{number}": ",".join(rng.sample(ACTIVITIES, rng.randrange(1, 4)))
        for number in rng.sample(range(100, 999), 30)
    }
    notices = {}
    for number in rng.sample(range(1000, 9999), 360):
        start = date(2026, 1, 1) + timedelta(days=rng.randrange(270))
        end = start + timedelta(days=rng.randrange(3, 10))
        begin = start + timedelta(days=rng.randrange(-4, 12))
        finish = begin + timedelta(days=rng.randrange(1, 8))
        rule = rng.choice(tuple(rules))
        activity = rng.choice(ACTIVITIES)
        # The printed card is independent of the dates and rule in the register.
        notices[f"N{number}"] = (
            _span(start, end),
            rule,
            activity,
            _span(begin, finish),
            rng.choice(LABELS),
        )
    return rules, notices


RULES, NOTICES = _fixtures()


def schedule(notice):
    window, rule, _, _, _ = NOTICES[notice]
    return {"window": window, "rule": rule}


def activities(rule):
    return {"listed": RULES[rule]}


def classify(window, listed, period, activity):
    start, end = map(date.fromisoformat, window.split("/"))
    begin, finish = map(date.fromisoformat, period.split("/"))
    lo, hi = max(start, begin), min(end, finish)
    if activity not in (name.strip() for name in listed.split(",")):
        return {"label": "none", "overlap": "none", "basis": "activity not listed"}
    if lo >= hi:
        return {"label": "none", "overlap": "none", "basis": "no date overlap"}
    label = "full" if (lo, hi) == (begin, finish) else "partial"
    return {"label": label, "overlap": _span(lo, hi), "basis": "listed activity"}


def printed(notice):
    _, _, activity, period, label = NOTICES[notice]
    return {"activity": activity, "period": period, "label": label}


def compare(printed, calculated):
    return {"finding": "matches" if printed == calculated else "disagrees"}


def cases(rng, count):
    for notice in rng.sample(tuple(NOTICES), count):
        window, rule, activity, period, _ = NOTICES[notice]
        yield {
            "notice": notice,
            "window": window,
            "rule": rule,
            "listed": RULES[rule],
            "activity": activity,
            "period": period,
        }


NOTICE = Parameter(("notice", "notice_ref"))
RULE = Parameter(("rule", "rule_card"))
SCHEDULE = Call("schedule", save_as="dates", notice="{notice}")
RULE_FROM_NOTICE = Call("activities", save_as="rulecard", rule="{dates.rule}")
PRINTED = Call("printed", save_as="card", notice="{notice}")
FIND_SCOPE = Call(
    "classify",
    save_as="scope",
    window="{dates.window}",
    listed="{rulecard.listed}",
    period="{period}",
    activity="{activity}",
)
SCOPE_REPLY = Assistant(
    (
        "Fictional scope: {scope.label}; {scope.basis}. Covered dates: {scope.overlap} (end excluded).",
    )
)


SCHEMA = Schema(
    id="civic_notice_effective_rule_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "schedule",
            ("read_notice_window", "lookup_effective_dates"),
            (
                "Read the notice's start/end dates and governing rule card. End excluded.",
                "Fetch the notice's half-open effective window and linked rule ID.",
            ),
            (NOTICE,),
        ),
        Tool(
            "activities",
            ("read_listed_activities", "lookup_rule_categories"),
            (
                "Read the exact included activity names on a fictional rule card.",
                "Get a rule card's activity list, not the dates or a scope finding.",
            ),
            (RULE,),
        ),
        Tool(
            "classify",
            ("classify_notice_scope", "intersect_activity_window"),
            (
                "Classify a request from notice and request start/end (ends excluded), activity and comma-separated list.",
                "Find full, partial or no window overlap for a listed activity; unlisted activities are out.",
            ),
            (
                Parameter(("window", "notice_span")),
                Parameter(("listed", "allowed_list")),
                Parameter(("period", "request_span")),
                Parameter(("activity", "use_name")),
            ),
        ),
        Tool(
            "printed",
            ("read_printed_scope_card", "lookup_bulletin_label"),
            (
                "Read the printed scope label and the request to which it refers.",
                "Get the bulletin's recorded finding, not the one implied by the register.",
            ),
            (NOTICE,),
        ),
        Tool(
            "compare",
            ("compare_scope_labels", "flag_bulletin_disagreement"),
            (
                "Compare a printed full/partial/none label with an independently calculated one.",
                "Check whether the saved and recomputed scope categories agree.",
            ),
            (
                Parameter(("printed", "bulletin_label")),
                Parameter(("calculated", "computed_label")),
            ),
        ),
    ),
    tasks=(
        Task(
            "dates_without_activity",
            (
                (
                    User(
                        (
                            "I haven't chosen an activity for {notice}. Read its effective dates and rule ID only.",
                            "What's {notice}'s date window and linked rule? Don't classify a use until I name it.",
                            "Fetch the effective start/end and rule reference for {notice}. Activity is still unknown.",
                        )
                    ),
                    SCHEDULE,
                    Assistant(
                        (
                            "Effective {dates.window} (end excluded), rule {dates.rule}. Need an activity to classify scope.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "rule_categories",
            (
                (
                    User(
                        (
                            "List the activities named on fictional rule {rule}; don't infer dates.",
                            "What kinds of uses are listed on card {rule}? I only need the list.",
                            "Read the exact covered activity names from {rule}; no notice scope decision.",
                        )
                    ),
                    Call("activities", rule="{rule}"),
                    Assistant(("Listed on {rule}: {result.listed}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "printed_card",
            (
                (
                    User(
                        (
                            "What was printed for {notice}: activity, requested dates and scope label? Don't recalculate it.",
                            "Read the bulletin card for {notice} as printed; I need the label and the request it describes.",
                            "What did {notice}'s posted card say about the request? No comparison yet.",
                        )
                    ),
                    PRINTED,
                    Assistant(
                        (
                            "Printed: {card.activity}, {card.period}, labelled {card.label}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "classify_transcribed_rule",
            (
                (
                    User(
                        (
                            "Notice dates {window}; listed uses {listed}. Is {activity} over {period} in scope? End dates excluded.",
                            "Using these fictional inputs, classify {activity} on {period}: effective {window}, activities {listed}. Ends excluded.",
                            "Compare request {activity} {period} to notice {window} and list {listed}. Use half-open dates.",
                        )
                    ),
                    Call(
                        "classify",
                        save_as="scope",
                        window="{window}",
                        listed="{listed}",
                        period="{period}",
                        activity="{activity}",
                    ),
                    SCOPE_REPLY,
                ),
            ),
            cases,
        ),
        Task(
            "classify_from_notice",
            (
                (
                    User(
                        (
                            "For {notice}, what part of {period} is in scope for {activity}? Read the notice and its linked rule.",
                            "I have a {activity} request for {period}. Check its window and activity under fictional notice {notice}.",
                            "Use {notice}'s effective dates and activity list to classify {activity} over {period} (end excluded).",
                        )
                    ),
                    SCHEDULE,
                    RULE_FROM_NOTICE,
                    FIND_SCOPE,
                    SCOPE_REPLY,
                ),
            ),
            cases,
        ),
        Task(
            "audit_printed_card",
            (
                (
                    User(
                        (
                            "Read {notice}'s printed scope card first, then check its label against the register dates and linked rule.",
                            "Check for a wrong bulletin label on {notice}. Start with the printed request, then recalculate from the register.",
                            "For {notice}, compare what the bulletin printed to independent scope for that same request. Read only.",
                        )
                    ),
                    PRINTED,
                    SCHEDULE,
                    RULE_FROM_NOTICE,
                    Call(
                        "classify",
                        save_as="scope",
                        window="{dates.window}",
                        listed="{rulecard.listed}",
                        period="{card.period}",
                        activity="{card.activity}",
                    ),
                    Call("compare", printed="{card.label}", calculated="{scope.label}"),
                    Assistant(
                        (
                            "Printed {card.label}; register implies {scope.label}. The printed label {result.finding}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "schedule": (direct_case, schedule),
    "activities": (direct_case, activities),
    "classify": (direct_case, classify),
    "printed": (direct_case, printed),
    "compare": (direct_case, compare),
}
