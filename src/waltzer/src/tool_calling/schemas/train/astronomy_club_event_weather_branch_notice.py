"""Compose an unsent member notice from a confirmed club weather decision."""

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


BRANCHES = ("outdoors", "indoors", "postponed", "canceled")


def _events():
    rng = Random(57491)
    ids = rng.sample(range(0x100000, 0x1000000), 1500 * 5)
    for i in range(1500):
        event, decision, card, desk, draft = (
            f"{n:06x}" for n in ids[i * 5 : (i + 1) * 5]
        )
        mode = i % 5
        branch = rng.choice(BRANCHES)
        confirmed = mode != 1
        desk_branch = (
            rng.choice(tuple(b for b in BRANCHES if b != branch))
            if mode == 2
            else branch
        )
        day = (date(2027, 1, 1) + timedelta(days=rng.randrange(365))).isoformat()
        time = rng.choice(("18:30", "19:00", "19:30", "20:00"))
        notice = {
            "outdoors": f"Meet {day} {time} at {rng.choice(('north field', 'hill pad', 'east gate'))}.",
            "indoors": f"Meet {day} {time} in {rng.choice(('Room 4', 'west hall', 'the library'))}.",
            "postponed": f"No meeting {day}; next date not set.",
            "canceled": f"The {day} session will not take place.",
        }[branch]
        yield (
            event,
            (
                {
                    "ref": decision,
                    "day": day,
                    "branch": branch,
                    "status": "confirmed" if confirmed else "proposed",
                },
                {
                    "ref": card,
                    "notice": notice,
                    "status": "hold" if mode == 4 else "approved",
                },
                {
                    "ref": desk,
                    "day": day,
                    "branch": desk_branch,
                    "status": "logged" if mode != 3 else "unposted",
                },
                {
                    "cloud_pct": rng.randint(0, 100),
                    "gust_kph": rng.randint(5, 65),
                    "day": day,
                },
                draft,
            ),
        )


EVENTS = dict(_events())


def _decision(event):
    return EVENTS[event][0]


def _card(event, decision):
    record, card, _, _, _ = EVENTS[event]
    if record["status"] != "confirmed" or decision != record["ref"]:
        return {"status": "no confirmed card"}
    if card["status"] != "approved":
        return {"status": card["status"]}
    return card


def _desk(event):
    return EVENTS[event][2]


def _forecast(event):
    return EVENTS[event][3]


def _outcome(event):
    record, card, desk, _, _ = EVENTS[event]
    if record["status"] != "confirmed":
        return "unconfirmed"
    if desk["status"] != "logged":
        return "unposted"
    if desk["branch"] != record["branch"]:
        return "disagreement"
    return "draft" if card["status"] == "approved" else "wording_held"


def _draft(event, card, desk):
    _, filed, venue, _, receipt = EVENTS[event]
    if (card, desk) != (filed["ref"], venue["ref"]) or _outcome(event) != "draft":
        return {"status": "not drafted"}
    return {"receipt": receipt, "status": "unsent"}


def _cases(rng, count, *, outcome=None):
    pool = [event for event in EVENTS if outcome is None or _outcome(event) == outcome]
    for event in rng.sample(pool, count):
        yield {"event": event}


EVENT = Parameter(("event", "session_id"))
DECISION = Call("decision", event="{event}", save_as="decision")
DESK = Call("desk", event="{event}", save_as="desk")
CARD = Call("card", event="{event}", decision="{decision.ref}", save_as="card")
NOTICE = User(
    (
        "For {event}, save an unsent member notice only if the organizer confirmed a branch, the venue log agrees, and the notice card is approved.",
        "Can you prepare the member draft for {event}? Verify the confirmed branch matches the venue log and the wording isn't on hold. Don't send.",
        "Draft, never send, a notice for {event} using approved wording from the organizer card only if the confirmed branch matches the venue log.",
    )
)


def _conditional(outcome):
    trace = (NOTICE, DECISION)
    if outcome == "unconfirmed":
        trace += (
            Assistant(
                (
                    "The organizer proposed {decision.branch} but hasn't confirmed it. No notice drafted.",
                )
            ),
        )
    else:
        trace += (DESK,)
        if outcome == "unposted":
            trace += (
                Assistant(
                    (
                        "The organizer confirmed {decision.branch}, but the venue hasn't logged a branch. No notice drafted.",
                    )
                ),
            )
        elif outcome == "disagreement":
            trace += (
                Assistant(
                    (
                        "Organizer: {decision.branch}; venue log: {desk.branch}. They disagree, so I didn't draft a notice.",
                    )
                ),
            )
        else:
            trace += (CARD,)
            if outcome == "wording_held":
                trace += (
                    Assistant(
                        (
                            "The branch is confirmed as {decision.branch}, but the notice card is on hold. No draft saved.",
                        )
                    ),
                )
            else:
                trace += (
                    Call(
                        "draft", event="{event}", card="{card.ref}", desk="{desk.ref}"
                    ),
                    Assistant(("Unsent draft {result.receipt}: {card.notice}",)),
                )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="astronomy_club_event_weather_branch_notice",
    offer_all_tools=True,
    tools=(
        Tool(
            "decision",
            ("read_organizer_branch", "get_weather_decision"),
            (
                "Read the organizer's branch and confirmation status.",
                "Get the club decision, including whether it is only proposed.",
            ),
            (EVENT,),
        ),
        Tool(
            "desk",
            ("read_venue_branch_log", "get_desk_disposition"),
            (
                "Read the venue desk's independently logged branch.",
                "Get the venue's branch and whether the entry is posted.",
            ),
            (EVENT,),
        ),
        Tool(
            "forecast",
            ("read_event_forecast", "get_sky_outlook"),
            (
                "Read the archived cloud and gust outlook, not a decision.",
                "Get advisory cloud cover and gust values for the event.",
            ),
            (EVENT,),
        ),
        Tool(
            "card",
            ("preview_branch_notice_card", "get_notice_release_status"),
            (
                "Preview member wording and release status using the confirmed decision ref.",
                "Read the notice card and any hold using the organizer confirmation ref.",
            ),
            (EVENT, Parameter(("decision", "organizer_ref"))),
        ),
        Tool(
            "draft",
            ("save_unsent_branch_notice", "stage_membership_notice"),
            (
                "Save an unsent draft from the notice card and venue log refs.",
                "File member wording as a local draft using card and venue refs; never send.",
            ),
            (
                EVENT,
                Parameter(("card", "notice_ref")),
                Parameter(("desk", "venue_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            _conditional(outcome)
            for outcome in (
                "draft",
                "unconfirmed",
                "unposted",
                "disagreement",
                "wording_held",
            )
        ),
        Task(
            "organizer_status",
            (
                (
                    User(
                        (
                            "What branch did the organizer put down for {event}, and is it final? Don't draft yet.",
                            "Check the organizer's decision on {event}. I just want to know whether it's confirmed.",
                            "For {event}, read the organizer entry, not the forecast or venue log.",
                        )
                    ),
                    DECISION,
                    Assistant(
                        (
                            "{decision.day}: the organizer has {decision.branch} as {decision.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "venue_status",
            (
                (
                    User(
                        (
                            "Has the venue desk posted a branch for {event}? No notice needed.",
                            "Read the desk log for {event}; I want its branch and posting status only.",
                            "For {event}, what does the venue's own branch log say?",
                        )
                    ),
                    DESK,
                    Assistant(
                        (
                            "{desk.day} venue entry: {desk.branch}, marked {desk.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "forecast_only",
            (
                (
                    User(
                        (
                            "Give me the archived cloud and gust forecast for {event}; don't decide the event branch.",
                            "What was the sky outlook for {event}? No schedule or notice changes.",
                            "For {event}, I'm after cloud cover and gusts, not the organizer's call.",
                        )
                    ),
                    Call("forecast", event="{event}"),
                    Assistant(
                        (
                            "{result.day}: {result.cloud_pct}% cloud and gusts of {result.gust_kph} km/h. That's the outlook, not the club decision.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("decision", _decision),
        ("desk", _desk),
        ("forecast", _forecast),
        ("card", _card),
        ("draft", _draft),
    )
}
