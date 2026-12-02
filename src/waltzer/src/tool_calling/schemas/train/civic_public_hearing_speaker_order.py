"""Alternate fictional hearing signup classes without reviving withdrawals."""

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


NAMES = ("Kit Moss", "Ren Cho", "Ari Webb", "Dee Shah", "Sol Park", "Jo Hill")
CLASSES = ("resident", "visitor")


def _policy(hearing):
    start = Random(f"hearing/policy/{hearing}").choice(CLASSES)
    return {
        "start": start,
        "rule": "Prefer the other class after each speaker; if empty, use the waiting class. FIFO within class. Skip withdrawals.",
    }


def _state(hearing):
    rng = Random(f"hearing/signups/{hearing}")
    names = rng.sample(NAMES, 4)
    if rng.random() < 0.4:
        names[3] = names[0]
    tickets = rng.sample(range(21, 100), 4)
    rows = [
        (str(ticket), name, rng.choice(CLASSES), rng.random() < 0.35)
        for ticket, name in zip(tickets, names)
    ]
    return rng.choice((*CLASSES, "none")), str(rng.randrange(100, 999)), rows


def _ledger(hearing):
    last, version, rows = _state(hearing)
    return {
        "last_class": last,
        "revision": version,
        "fifo": "; ".join(
            f"{ticket} {name} {cls} {'out' if out else 'waiting'}"
            for ticket, name, cls, out in rows
        ),
    }


def _projection(hearing):
    last, _, rows = _state(hearing)
    waiting = [row for row in rows if not row[3]]
    preferred = (
        _policy(hearing)["start"]
        if last == "none"
        else next(c for c in CLASSES if c != last)
    )
    order = []
    while waiting:
        row = next((row for row in waiting if row[2] == preferred), waiting[0])
        waiting.remove(row)
        order.append(row[0])
        preferred = next(c for c in CLASSES if c != row[2])
    return {"next": order[0] if order else "none", "order": ", ".join(order) or "none"}


def _floor(hearing, expected):
    # The clerk's cue is a separate observation and may be stale or blank.
    _, _, rows = _state(hearing)
    cue = Random(f"hearing/floor-cue/{hearing}").choice(
        ("none", *(row[0] for row in rows))
    )
    return {"cue": cue, "comparison": "match" if cue == expected else "mismatch"}


def _withdraw(hearing, ticket, revision):
    _, current, rows = _state(hearing)
    if revision != current or not any(row[0] == ticket and not row[3] for row in rows):
        return {"status": "not recorded", "ticket": ticket}
    return {"status": "recorded", "ticket": ticket}


def _cases(rng, count, *, selection=None):
    while count:
        hearing = f"H{rng.randrange(10000, 99999)}"
        case = {"hearing": hearing}
        if selection is not None:
            _, _, rows = _state(hearing)
            if selection == "duplicate":
                options = [
                    row
                    for row in rows
                    if not row[3]
                    and sum(other[1] == row[1] and not other[3] for other in rows) > 1
                ]
            else:
                options = [row for row in rows if row[3] == (selection == "out")]
            if not options:
                continue
            ticket, name, _, _ = rng.choice(options)
            case.update(ticket=ticket, speaker=name)
        yield case
        count -= 1


HEARING = Parameter(("hearing", "docket"))
WITHDRAW = User(
    (
        "For {hearing}, record ticket {ticket}'s withdrawal if it is still waiting.",
        "Withdraw signup {ticket} at hearing {hearing}, but only if it's active.",
        "Check ticket {ticket} on {hearing}; if it's still in line, mark it withdrawn.",
    )
)
LOOKUP = Call("ledger", save_as="ledger", hearing="{hearing}")
PROJECT = Call("project", save_as="draft", hearing="{hearing}")

SCHEMA = Schema(
    id="civic_public_hearing_speaker_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_signup_rule", "get_class_rotation"),
            (
                "Read this fictional hearing's class rotation rule.",
                "Get class priority and fallback rules.",
            ),
            (HEARING,),
        ),
        Tool(
            "ledger",
            ("read_signup_ledger", "list_hearing_tickets"),
            (
                "Read FIFO signups, withdrawals and ledger revision.",
                "See the raw ticket list and who last spoke by class.",
            ),
            (HEARING,),
        ),
        Tool(
            "project",
            ("project_call_order", "preview_speaker_line"),
            (
                "Calculate remaining call order from rule and ledger.",
                "Preview the queue with withdrawals excluded; no edits.",
            ),
            (HEARING,),
        ),
        Tool(
            "floor",
            ("check_floor_cue", "compare_clerk_card"),
            (
                "Compare the clerk's independent next cue with an expected ticket or none.",
                "Read the floor card and check it against the projected next ticket.",
            ),
            (HEARING, Parameter(("expected", "projected_ticket"))),
        ),
        Tool(
            "withdraw",
            ("mark_ticket_withdrawn", "record_signup_withdrawal"),
            (
                "Record withdrawal of one waiting ticket at the checked revision.",
                "Remove a confirmed ticket from the queue using the ledger revision.",
            ),
            (
                HEARING,
                Parameter(("ticket", "signup")),
                Parameter(("revision", "ledger_version")),
            ),
        ),
    ),
    tasks=(
        Task(
            "explain_rule",
            (
                (
                    User(
                        (
                            "What's the class rotation rule for {hearing}, including when one line runs out?",
                            "I'm briefing the chair. Give me {hearing}'s signup rule, not the current order.",
                            "For {hearing}, which class starts and how do we switch thereafter?",
                        )
                    ),
                    Call("policy", hearing="{hearing}"),
                    Assistant(("Start with {result.start}. {result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_ledger",
            (
                (
                    User(
                        (
                            "Read the raw signup sheet for {hearing}, withdrawals included.",
                            "Don't reorder anything; show the FIFO ledger and last class called for {hearing}.",
                            "I need the signups as entered for {hearing}, even tickets that dropped out.",
                        )
                    ),
                    LOOKUP,
                    Assistant(
                        (
                            "Last class: {ledger.last_class}. Signup ledger: {ledger.fifo}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_order",
            (
                (
                    User(
                        (
                            "Give me the remaining call order for {hearing} without editing the ledger.",
                            "Which tickets should the chair call and in what order at {hearing}?",
                            "Preview the speaker line for {hearing} after skipping withdrawals.",
                        )
                    ),
                    PROJECT,
                    Assistant(
                        ("Projected ticket order: {draft.order}. No changes made.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_floor",
            (
                (
                    User(
                        (
                            "Does the floor card at {hearing} match the next ticket in the projected order?",
                            "Cross-check {hearing}'s clerk cue against the signup rotation; don't change it.",
                            "Compare who the floor has up next at {hearing} with who should be next.",
                        )
                    ),
                    PROJECT,
                    Call("floor", hearing="{hearing}", expected="{draft.next}"),
                    Assistant(
                        (
                            "Projected next: {draft.next}; floor cue: {result.cue}. Comparison: {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "withdraw_waiting",
            (
                (
                    WITHDRAW,
                    LOOKUP,
                    Call(
                        "withdraw",
                        hearing="{hearing}",
                        ticket="{ticket}",
                        revision="{ledger.revision}",
                    ),
                    Assistant(
                        ("Withdrawal for ticket {result.ticket}: {result.status}.",)
                    ),
                ),
            ),
            partial(_cases, selection="waiting"),
        ),
        Task(
            "withdraw_already_out",
            (
                (
                    WITHDRAW,
                    LOOKUP,
                    Assistant(
                        (
                            "Ticket {ticket} is already withdrawn. I did not change the ledger.",
                        )
                    ),
                ),
            ),
            partial(_cases, selection="out"),
        ),
        Task(
            "ambiguous_withdrawal",
            (
                (
                    User(
                        (
                            "Take {speaker} off the list for {hearing}; I didn't get a ticket number.",
                            "Can you withdraw {speaker} from {hearing}? The name is all I have.",
                            "Please remove {speaker}'s signup at {hearing}; I only know their name.",
                        )
                    ),
                    LOOKUP,
                    Assistant(
                        (
                            "Two waiting tickets have that name. Which ticket should I withdraw? Nothing changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, selection="duplicate"),
        ),
    ),
)

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "ledger": (direct_case, _ledger),
    "project": (direct_case, _projection),
    "floor": (direct_case, _floor),
    "withdraw": (direct_case, _withdraw),
}
