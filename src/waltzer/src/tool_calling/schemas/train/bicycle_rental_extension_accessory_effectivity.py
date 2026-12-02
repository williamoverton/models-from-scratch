"""Grant only the extension expressly approved for the named accessory line."""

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


LINES = ("helmet", "lock", "trailer", "light kit", "pannier", "basket")


def _build():
    rng = Random(19671)
    schedules, notices, sources, tickets = {}, {}, {}, {}
    for i in range(1800):
        rental = f"R{(i * 6427 + 73) % 10007:04d}"
        queried, other = rng.sample(LINES, 2)
        base = date(2027, 2, 1) + timedelta(days=rng.randrange(60))
        for line in ("bicycle", queried, other):
            due = base + timedelta(days=rng.randrange(8))
            signed_due = base + timedelta(days=rng.randrange(8))
            scope = (
                line
                if line != queried
                else rng.choice((line, line, line, other, "bicycle"))
            )
            state = rng.choice(("signed", "signed", "signed", "withdrawn"))
            approval = f"{rng.getrandbits(48):012x}"
            ticket = f"{rng.getrandbits(48):012x}"
            schedules[rental, line] = {"due": due.isoformat()}
            notices[rental, line] = approval
            sources[approval] = {
                "rental": rental,
                "line": scope,
                "due": signed_due.isoformat(),
                "state": state,
                "approval": approval,
            }
            tickets[rental, line, approval] = ticket
    return schedules, notices, sources, tickets


SCHEDULES, NOTICES, APPROVALS, TICKETS = _build()
BY_TICKET = {ticket: refs for refs, ticket in TICKETS.items()}


def _schedule(rental, line):
    return SCHEDULES[rental, line]


def _approval(rental, line):
    return APPROVALS[NOTICES[rental, line]]


def _bike(rental):
    return SCHEDULES[rental, "bicycle"]


def _scope_problem(rental, line, notice):
    if notice["rental"] != rental:
        return "the authorization is for a different rental"
    if notice["line"] != line:
        return f"the authorization names {notice['line']}, not {line}"
    if notice["state"] != "signed":
        return "the authorization was withdrawn"
    return ""


def _preview(rental, line, approval):
    if line not in LINES:
        return {"reason": "only accessory deadlines can be extended here"}
    notice = APPROVALS[approval]
    problem = _scope_problem(rental, line, notice)
    if problem:
        return {"reason": problem}
    booking = _schedule(rental, line)
    if notice["due"] == booking["due"]:
        return {"reason": "the approved date is already effective"}
    if notice["due"] < booking["due"]:
        return {"reason": "the approved date would shorten the effective term"}
    if (rental, line, approval) not in TICKETS:
        return {"reason": "no preview ticket for this authorization"}
    return {
        "ticket": TICKETS[rental, line, approval],
        "reason": "cleared to extend this line",
    }


def _apply(ticket):
    rental, line, approval = BY_TICKET[ticket]
    if _preview(rental, line, approval).get("ticket") != ticket:
        return {"status": "not applied"}
    return {"line": line, "due": APPROVALS[approval]["due"]}


def _cases(rng, count, *, branch):
    pool = []
    for (rental, line), approval in NOTICES.items():
        if line == "bicycle":
            continue
        eligible = "ticket" in _preview(rental, line, approval)
        if branch is None or eligible == branch:
            notice = APPROVALS[approval]
            problem = _scope_problem(rental, line, notice)
            if problem:
                audit = f"No usable approval for this line: {problem}."
            elif notice["due"] == _schedule(rental, line)["due"]:
                audit = "The signed date is already effective."
            else:
                audit = "The signed date and effective date differ."
            same = _bike(rental)["due"] == _schedule(rental, line)["due"]
            pool.append(
                {
                    "rental": rental,
                    "line": line,
                    "audit": audit,
                    "comparison": "The dates match." if same else "The dates differ.",
                }
            )
    yield from rng.sample(pool, count)


def _bicycle_cases(rng, count):
    rentals = [rental for rental, line in SCHEDULES if line == "bicycle"]
    for rental in rng.sample(rentals, count):
        yield {"rental": rental}


def _task(id, user, steps, reply, *, branch=None, bicycle_only=False):
    cases = _bicycle_cases if bicycle_only else partial(_cases, branch=branch)
    return Task(id, ((user, *steps, Assistant((reply,))),), cases)


RENTAL = Parameter(("rental", "booking"))
LINE = Parameter(("line", "accessory"))
SCOPE = {"rental": "{rental}", "line": "{line}"}
SCHEDULE = Call("schedule", save_as="term", **SCOPE)
APPROVAL = Call("approval", save_as="notice", **SCOPE)
BIKE = Call("bike", save_as="cycle", rental="{rental}")
PREVIEW = Call("preview", save_as="gate", **SCOPE, approval="{notice.approval}")
EXTEND = User(
    (
        "Extend {rental}'s {line} to its authorized date only if the approval is for that exact line and the preview clears.",
        "Apply any cleared extension for the {line} on {rental}. Don't use a term approved for the bicycle or another item.",
        "For booking {rental}, post the approved new due date for the {line} only if the preview confirms it can be applied.",
    )
)

SCHEMA = Schema(
    "bicycle_rental_extension_accessory_effectivity",
    (
        Tool(
            "schedule",
            ("accessory_effective_due", "line_return_schedule"),
            (
                "Read the due date currently effective for an accessory.",
                "Look up one line's active return deadline.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "approval",
            ("lookup_extension_approval", "read_term_authorization"),
            (
                "Read the authorization on file for a named line.",
                "Show the deadline, scope and status on an extension notice.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "bike",
            ("bicycle_effective_due", "bike_term_lookup"),
            (
                "Read the bicycle deadline only.",
                "Look up the bicycle's current due date, not its accessories.",
            ),
            (RENTAL,),
        ),
        Tool(
            "preview",
            ("preview_line_extension", "check_extension_ticket"),
            (
                "Check eligibility for this line using its approval reference.",
                "Preview applying a specific authorization to one accessory.",
            ),
            (RENTAL, LINE, Parameter(("approval", "notice_ref"))),
        ),
        Tool(
            "apply",
            ("apply_accessory_extension", "post_line_deadline"),
            (
                "Apply the new due date from a cleared ticket to one line.",
                "Post a previewed extension without changing other terms.",
            ),
            (Parameter(("ticket", "preview_token")),),
        ),
    ),
    (
        _task(
            "active_accessory_due",
            User(
                (
                    "When is the {line} actually due on rental {rental}?",
                    "Read the effective deadline for {rental}'s {line}, not the authorization.",
                    "What's the return date presently in force for the {line} on {rental}?",
                )
            ),
            (SCHEDULE,),
            "The {line} is currently due {term.due}.",
        ),
        _task(
            "read_authorization",
            User(
                (
                    "What does the extension notice on file for {rental}'s {line} say?",
                    "Show the authorization naming and term for the {line} on {rental}.",
                    "Read the extension paperwork associated with the {line} on {rental}; don't post it.",
                )
            ),
            (APPROVAL,),
            "The {notice.state} notice names {notice.line}, with due date {notice.due}.",
        ),
        _task(
            "active_bicycle_due",
            User(
                (
                    "When is the bike itself due on {rental}?",
                    "Give me just the bicycle return term for {rental}.",
                    "Look up the active bicycle deadline on {rental}, excluding accessories.",
                )
            ),
            (BIKE,),
            "The bicycle is due {cycle.due}.",
            bicycle_only=True,
        ),
        _task(
            "compare_due_dates",
            User(
                (
                    "Are the bike and the {line} on {rental} under the same effective term? Give both dates.",
                    "Compare the current return dates for the bicycle and the {line} on {rental}.",
                    "For {rental}, check the bicycle deadline separately from the {line} and tell me both.",
                )
            ),
            (BIKE, SCHEDULE),
            "Bicycle: {cycle.due}. {line}: {term.due}. {comparison}",
        ),
        _task(
            "audit_effectivity",
            User(
                (
                    "Is the signed extension for the {line} on {rental} actually in force?",
                    "Compare the extension notice to the effective deadline for {rental}'s {line}; make no changes.",
                    "Check whether the approved new date was reflected in the {line} schedule on {rental}.",
                )
            ),
            (APPROVAL, SCHEDULE),
            "Notice: {notice.due}; effective: {term.due}. {audit}",
        ),
        _task(
            "preview_only",
            User(
                (
                    "Would the extension preview clear the {line} on {rental}? Leave the schedule alone.",
                    "Preview applying the notice for {rental}'s {line}, without applying it.",
                    "Check whether I could extend the {line} on {rental} from the notice on file. Don't post.",
                )
            ),
            (APPROVAL, PREVIEW),
            "Preview: {gate.reason}. No deadline changed.",
        ),
        _task(
            "apply_clear",
            EXTEND,
            (APPROVAL, PREVIEW, Call("apply", ticket="{gate.ticket}")),
            "The {result.line} is now due {result.due}. No other deadline changed.",
            branch=True,
        ),
        _task(
            "apply_blocked",
            EXTEND,
            (APPROVAL, PREVIEW),
            "No deadline changed: {gate.reason}.",
            branch=False,
        ),
        _task(
            "unconfirmed_extension",
            User(
                (
                    "I may extend the {line} on {rental}. First show me the notice on file.",
                    "For {rental}'s {line}, read the extension authorization while I decide whether to apply it.",
                    "Check the paperwork for {rental}'s {line}, but leave the effective date alone.",
                )
            ),
            (APPROVAL,),
            "The {notice.state} notice names {notice.line} and lists {notice.due}. I didn't change the schedule.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("schedule", _schedule),
        ("approval", _approval),
        ("bike", _bike),
        ("preview", _preview),
        ("apply", _apply),
    )
}
