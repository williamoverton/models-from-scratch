"""Resolve one street-cleaning visit from its weekly plan and scoped bulletins."""

from datetime import date, timedelta
from functools import partial
from itertools import product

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


STOPS = (
    "Alder Library",
    "Birch School",
    "Cedar Court",
    "Dover Market",
    "Elm Green",
    "Grove Square",
    "Hazel Hall",
    "Ivy Terrace",
    "Juniper Depot",
    "Maple Station",
    "Oak Gardens",
    "Pine Bridge",
)
WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
TIMES = ("06:00", "07:30", "08:00", "09:15", "10:00", "11:30")
DATES = tuple(date(2026, 11, 1) + timedelta(days=n) for n in range(30))


def _move(rng, service_date, regular_time):
    replacement_date = service_date + timedelta(days=rng.choice((0, 1, 2, 3)))
    replacement_time = rng.choice([time for time in TIMES if time != regular_time])
    return f"rescheduled to {replacement_date} {replacement_time}"


def _replacement_cases(rng, count):
    refs = iter(rng.sample(range(0x100000, 0x1000000), count))
    for stop, day in rng.sample(list(product(STOPS, DATES)), count):
        change = _move(rng, day, rng.choice(TIMES))
        yield {"notice": f"NT-{next(refs):06X} | {day} | {stop} | {change}"}


def _replacement(notice):
    ref, _, stop, effect = notice.split(" | ")
    _, replacement = effect.split("rescheduled to ", 1)
    return f"{ref} moves the cleaning at {stop} to {replacement}."


def _cases(rng, count, *, outcome="moved"):
    refs = iter(rng.sample(range(0x100000, 0x1000000), 2 * count))
    for stop, day in rng.sample(list(product(STOPS, DATES)), count):
        other_stop = rng.choice([name for name in STOPS if name != stop])
        weekday = day.weekday()
        omitted_stop = outcome == "not_scheduled" and rng.choice((False, True))
        wrong_weekday = outcome == "not_scheduled" and not omitted_stop
        if wrong_weekday:
            weekday = rng.choice([n for n in range(7) if n != weekday])
        planned_time = rng.choice(TIMES)
        first_stop = (
            rng.choice([name for name in STOPS if name not in (stop, other_stop)])
            if omitted_stop
            else stop
        )
        targets = [first_stop, other_stop]
        rng.shuffle(targets)
        plan = f"{WEEKDAYS[weekday]} | {planned_time} | {', '.join(targets)}"
        query = f"{day} | {stop}"
        notice_stop, notice_date = rng.choice((stop, "all route stops")), day
        if outcome == "other_date" or wrong_weekday:
            notice_date = day + timedelta(days=rng.choice((-14, -7, 7, 14)))
            if wrong_weekday:
                notice_date += timedelta(days=(weekday - notice_date.weekday()) % 7)
        elif outcome == "other_stop" or omitted_stop:
            notice_stop = other_stop
        effect = (
            "canceled"
            if outcome == "canceled"
            or (outcome != "moved" and rng.choice((False, True)))
            else _move(rng, notice_date, planned_time)
        )
        distractor_date, distractor_stop = (
            day + timedelta(days=rng.choice((-7, 7))),
            stop,
        )
        if wrong_weekday:
            distractor_date = notice_date + timedelta(days=rng.choice((-7, 7)))
        elif notice_stop != "all route stops" and rng.choice((False, True)):
            distractor_date, distractor_stop = day, other_stop
            if notice_date == day and notice_stop == other_stop:
                distractor_date = notice_date + timedelta(days=7)
        alternate = rng.choice(("canceled", _move(rng, distractor_date, planned_time)))
        if outcome == "conflict":
            distractor_date, distractor_stop = (
                day,
                rng.choice((stop, "all route stops")),
            )
            alternate = (
                _move(rng, day, planned_time) if effect == "canceled" else "canceled"
            )
        ids = (f"NT-{next(refs):06X}", f"NT-{next(refs):06X}")
        notices = [
            f"{ids[0]} | {notice_date} | {notice_stop} | {effect}",
            f"{ids[1]} | {distractor_date} | {distractor_stop} | {alternate}",
        ]
        rng.shuffle(notices)
        observations = (
            "canceled",
            f"scheduled {day} {planned_time}",
            _move(rng, day, planned_time),
        )
        published = rng.choice(observations)
        dispatch = (
            rng.choice([entry for entry in observations if entry != published])
            if outcome == "audit_conflict"
            else published
        )
        yield {
            "query": query,
            "plan": plan,
            "notices": "\n".join(notices),
            "published": published,
            "dispatch": dispatch,
        }


def _scope(query, notices):
    day, stop = query.split(" | ")
    matches = []
    for line in notices.splitlines():
        ref, affected_day, affected_stop, effect = line.split(" | ")
        if affected_day == day and affected_stop in (stop, "all route stops"):
            matches.append((ref, effect))
    if not matches:
        return {"ruling": "none"}
    if len({effect for _, effect in matches}) > 1:
        return {"ruling": "conflict"}
    effect = matches[0][1]
    refs = ", ".join(ref for ref, _ in matches)
    return {"ruling": f"{effect} | {refs}"}


def _plan(query, plan):
    day, stop = query.split(" | ")
    weekday, time, stops = plan.split(" | ")
    if (
        stop not in stops.split(", ")
        or WEEKDAYS[date.fromisoformat(day).weekday()] != weekday
    ):
        return "No visit in the weekly plan."
    return f"Weekly plan: {day} at {time}."


def _resolve(query, plan, ruling):
    if ruling == "none":
        return f"No applicable notice. {_plan(query, plan)}"
    if ruling == "conflict":
        return "Applicable notices conflict. Confirm with dispatch."
    effect, refs = ruling.split(" | ")
    return f"Visit {effect} ({refs})."


def _verify(published, dispatch):
    if published != dispatch:
        return f"Not confirmed: calendar {published}; dispatch {dispatch}."
    return f"Dispatch confirms: {dispatch}."


EFFECTIVE = User(
    (
        "When will cleaning run for {query}?\nWeekly: {plan}\nNotices:\n{notices}",
        "What should residents expect for {query}?\nPlan: {plan}\nBulletins:\n{notices}",
        "Resolve the visit for {query}.\nWeekly: {plan}\n{notices}",
    )
)
AUDIT = User(
    (
        "For {query}, does the dispatch sheet ({dispatch}) verify the public calendar ({published})?",
        "Compare the two independent entries for {query}: public calendar {published}; dispatch sheet {dispatch}.",
        "Can I rely on the calendar entry for {query}? It reads {published}; the crew’s separate run sheet reads {dispatch}.",
    )
)
SCOPE = Call("scope", save_as="scope", query="{query}", notices="{notices}")
SHOW = Assistant(("{result}",))
AUDIT_TRACE = (
    AUDIT,
    Call("audit", published="{published}", dispatch="{dispatch}"),
    SHOW,
)


def _effective(task_id, outcome):
    return Task(
        task_id,
        (
            (
                EFFECTIVE,
                SCOPE,
                Call(
                    "resolve", query="{query}", plan="{plan}", ruling="{scope.ruling}"
                ),
                SHOW,
            ),
        ),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    "municipal_service_recurring_route_exception",
    (
        Tool(
            "scope",
            ("scope_notices", "match_bulletins"),
            ("Match notices by date and stop.", "Find bulletins covering the visit."),
            (Parameter(("query", "visit")), Parameter(("notices", "bulletins"))),
        ),
        Tool(
            "resolve",
            ("resolve_visit", "apply_exception"),
            (
                "Apply a scoped ruling to the weekly plan.",
                "Resolve service using plan and notice ruling.",
            ),
            (
                Parameter(("query", "visit")),
                Parameter(("plan", "schedule")),
                Parameter(("ruling", "override")),
            ),
        ),
        Tool(
            "plan",
            ("read_plan", "lookup_weekly"),
            ("Read the plan without exceptions.", "Check the regular stop and date."),
            (Parameter(("query", "visit")), Parameter(("plan", "schedule"))),
        ),
        Tool(
            "audit",
            ("verify_calendar", "check_dispatch"),
            (
                "Compare calendar against independent dispatch.",
                "Verify the calendar using dispatch.",
            ),
            (
                Parameter(("published", "calendar")),
                Parameter(("dispatch", "crew_sheet")),
            ),
        ),
        Tool(
            "move_details",
            ("read_move", "get_new_time"),
            (
                "Extract a bulletin's replacement date and time.",
                "Read when a moved visit will run.",
            ),
            (Parameter(("notice", "bulletin")),),
        ),
    ),
    (
        _effective("apply_reschedule", "moved"),
        _effective("apply_cancellation", "canceled"),
        _effective("ignore_other_service_date", "other_date"),
        _effective("ignore_other_route_stop", "other_stop"),
        _effective("no_scheduled_visit", "not_scheduled"),
        Task(
            "read_recurring_plan_only",
            (
                (
                    User(
                        (
                            "What does the recurring plan say for {query}? Ignore exceptions for this check. Plan: {plan}",
                            "Just give me the normal visit for {query} from the weekly plan: {plan}.",
                            "I need the base schedule, not tonight’s exceptions, for {query}. Weekly plan: {plan}",
                        )
                    ),
                    Call("plan", query="{query}", plan="{plan}"),
                    SHOW,
                ),
            ),
            _cases,
        ),
        _effective("conflicting_applicable_notices", "conflict"),
        Task("verify_calendar_agreement", (AUDIT_TRACE,), _cases),
        Task(
            "flag_calendar_disagreement",
            (AUDIT_TRACE,),
            partial(_cases, outcome="audit_conflict"),
        ),
        Task(
            "read_new_appointment",
            (
                (
                    User(
                        (
                            "What date and time did this notice move the cleaning to? {notice}",
                            "Read the replacement booking off this bulletin: {notice}.",
                            "Just extract the new visit time and date from this notice: {notice}.",
                        )
                    ),
                    Call("move_details", notice="{notice}"),
                    SHOW,
                ),
            ),
            _replacement_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "scope": (direct_case, _scope),
    "resolve": (direct_case, _resolve),
    "plan": (direct_case, _plan),
    "audit": (direct_case, _verify),
    "move_details": (direct_case, _replacement),
}
