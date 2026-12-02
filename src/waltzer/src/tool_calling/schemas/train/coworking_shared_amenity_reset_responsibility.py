"""Resolve reset ownership at the boundary between local amenity bookings."""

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


BRANCHES = ("unassignable", "no_note", "invalid_note", "valid_note")


def _fixtures():
    rng = Random(220512)
    codes = iter(rng.sample(range(10000, 999999), len(BRANCHES) * 224 * 5))
    for branch in BRANCHES:
        log_sources = ["outgoing", "incoming", "missing"] * 75
        rng.shuffle(log_sources)
        for index in range(224):
            boundary, earlier, later, note, log = (str(next(codes)) for _ in range(5))
            room, other = rng.sample(("Kiln", "Cove", "Mill", "Loft"), 2)
            day = (date(2027, 2, 1) + timedelta(days=rng.randrange(180))).isoformat()
            end = rng.randrange(20, 40) * 15
            cutoff = rng.choice((15, 30, 45))
            gap = rng.choice((0, 15, 30, 45, 60))
            default = earlier if gap <= cutoff else later
            override = later if default == earlier else earlier
            has_note = branch != "no_note"
            schedule = {
                "room": room,
                "day": day,
                "outgoing": earlier,
                "ends": _time(end),
                "incoming": later,
                "starts": _time(end + gap),
                "handoff": note if has_note else "none",
                "reset_log": log,
            }
            handoff = {
                "room": room,
                "boundary": boundary,
                "signed": True,
                "owner": override,
            }
            if branch == "unassignable":
                if index % 2:
                    schedule["starts"] = _time(end - rng.choice((15, 30)))
                else:
                    schedule["incoming"] = "none"
                    schedule["starts"] = "none"
            if branch == "invalid_note":
                key = ("room", "boundary", "signed", "owner")[index % 4]
                handoff[key] = {
                    "room": other,
                    "boundary": log,
                    "signed": False,
                    "owner": note,
                }[key]
            owner = override if has_note and branch != "invalid_note" else default
            # The observed actor comes from the staff log, not from the ownership decision.
            actor = {"outgoing": earlier, "incoming": later, "missing": "not logged"}[
                log_sources[index]
            ]
            observation = {"by": actor}
            yield (
                boundary,
                (branch, schedule, cutoff, handoff, observation, owner, note, log),
            )


def _time(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


BOUNDARIES = dict(_fixtures())
NOTES = {entry[6]: entry[3] for entry in BOUNDARIES.values()}
LOGS = {entry[7]: entry[4] for entry in BOUNDARIES.values()}


def _calendar(boundary):
    return BOUNDARIES[boundary][1]


def _rule(boundary):
    return {
        "room": BOUNDARIES[boundary][1]["room"],
        "cutoff": BOUNDARIES[boundary][2],
        "rule": "For non-overlapping neighbors, outgoing through cutoff minutes inclusive; incoming for longer gaps. A signed handoff for this room and boundary can name either neighbor instead.",
    }


def _handoff(note):
    return NOTES[note]


def _log(log):
    return LOGS[log]


def _bookings(boundary):
    schedule = BOUNDARIES[boundary][1]
    return {"outgoing": schedule["outgoing"], "incoming": schedule["incoming"]}


def _cases(rng, count, *, branch=None, notes_only=False):
    pool = [
        key
        for key, entry in BOUNDARIES.items()
        if (branch is None or entry[0] == branch)
        and (not notes_only or entry[0] in ("valid_note", "invalid_note"))
    ]
    for boundary in rng.sample(pool, count):
        _, schedule, _, handoff, observation, owner, note, log = BOUNDARIES[boundary]
        bad_evidence = ""
        if branch == "invalid_note":
            bad_evidence = next(
                reason
                for failed, reason in (
                    (handoff["room"] != schedule["room"], "it names another room"),
                    (handoff["boundary"] != boundary, "it names another boundary"),
                    (not handoff["signed"], "it isn't signed"),
                    (
                        handoff["owner"]
                        not in (schedule["outgoing"], schedule["incoming"]),
                        "it names neither neighbor",
                    ),
                )
                if failed
            )
        side = "outgoing" if owner == schedule["outgoing"] else "incoming"
        actor = observation["by"]
        if actor == "not logged":
            comparison = "The log doesn't identify who did the reset."
        elif actor == owner:
            comparison = "The log agrees with the ownership decision."
        else:
            comparison = "The recorded actor differs from the responsible booking."
        yield {
            "boundary": boundary,
            "owner": owner,
            "side": side,
            "note": note,
            "log": log,
            "bad_evidence": bad_evidence,
            "comparison": comparison,
        }


BOUNDARY = Parameter(("boundary", "handoff_slot"))
NOTE = Parameter(("note", "note_ref"))
LOG = Parameter(("log", "log_ref"))
CALENDAR = Call("calendar", boundary="{boundary}", save_as="calendar")
RULE = Call("rule", boundary="{boundary}", save_as="rule")
HANDOFF = Call("handoff", note="{calendar.handoff}", save_as="handoff")
LOGGED = Call("log", log="{calendar.reset_log}", save_as="logged")
BOOKINGS = Call("bookings", boundary="{boundary}", save_as="bookings")
AUDIT = User(
    (
        "Who owned the amenity reset at boundary {boundary}? Check the applicable rule and any linked handoff, then compare the reset log if you can establish an owner. Don't edit anything.",
        "Reconcile reset boundary {boundary}: identify the responsible adjacent booking, and if there is one, see who actually did it. Read only.",
        "For {boundary}, distinguish the booking that owed the reset from who did it. Verify against the log only after establishing responsibility; don't change the calendar.",
    )
)


def _audit(branch):
    trace = (AUDIT, CALENDAR)
    if branch == "unassignable":
        reply = "There is no valid non-overlapping pair at {calendar.room}: outgoing ends {calendar.ends}, incoming starts {calendar.starts}. I can't assign a reset from this boundary."
    else:
        trace += (RULE,)
        if branch != "no_note":
            trace += (HANDOFF,)
        trace += (LOGGED,)
        if branch == "invalid_note":
            reply = "The handoff doesn't apply because {bad_evidence}. The room's {rule.cutoff}-minute rule assigns the {side} booking ({owner})."
        elif branch == "valid_note":
            reply = "The signed handoff assigns the reset to booking {owner}."
        else:
            reply = "With no handoff, the {rule.cutoff}-minute rule assigns the {side} booking ({owner})."
        reply += " Logged actor: {logged.by}. {comparison}"
    return trace + (Assistant((reply,)),)


SCHEMA = Schema(
    "coworking_shared_amenity_reset_responsibility",
    (
        Tool(
            "calendar",
            ("reset_boundary_calendar", "neighboring_slots"),
            (
                "Read adjacent slot times and linked records.",
                "Look up timed amenity neighbors and audit references.",
            ),
            (BOUNDARY,),
        ),
        Tool(
            "rule",
            ("room_reset_policy", "reset_gap_rule"),
            (
                "Read the room's rule for a booking boundary.",
                "Find reset ownership rules and gap cutoff.",
            ),
            (BOUNDARY,),
        ),
        Tool(
            "handoff",
            ("read_reset_handoff", "signed_reset_note"),
            (
                "Read the named handoff and signoff scope.",
                "Open a reset handoff note by reference.",
            ),
            (NOTE,),
        ),
        Tool(
            "log",
            ("read_reset_log", "reset_observation"),
            (
                "Read who was observed doing the reset.",
                "Fetch the reset completion entry by reference.",
            ),
            (LOG,),
        ),
        Tool(
            "bookings",
            ("adjacent_booking_refs", "boundary_booking_ids"),
            (
                "List booking references on either side of a boundary.",
                "Find the departing and arriving booking IDs.",
            ),
            (BOUNDARY,),
        ),
    ),
    tuple(
        Task(branch, (_audit(branch),), partial(_cases, branch=branch))
        for branch in BRANCHES
    )
    + (
        Task(
            "policy",
            (
                (
                    User(
                        (
                            "Read the reset rule for boundary {boundary}; don't infer a specific owner.",
                            "What rule and minute cutoff apply at {boundary}?",
                            "Show the policy text behind amenity reset decisions for {boundary}.",
                        )
                    ),
                    RULE,
                    Assistant(
                        (
                            "At {rule.room}, the cutoff is {rule.cutoff} minutes. {rule.rule}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "booking_refs",
            (
                (
                    User(
                        (
                            "Which booking IDs sit on either side of {boundary}? Just the references.",
                            "Find the departing and arriving reservation IDs for {boundary}.",
                            "Who is booked before and after {boundary}? Don't assign reset responsibility.",
                        )
                    ),
                    BOOKINGS,
                    Assistant(
                        (
                            "Outgoing booking: {bookings.outgoing}; incoming booking: {bookings.incoming}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "note_only",
            (
                (
                    User(
                        (
                            "Read handoff note {note}. What's actually signed and which boundary does it name?",
                            "I only need the documented scope and signoff on handoff {note}, not a reset ruling.",
                            "Show the boundary, room, named booking and signature status from note {note}.",
                        )
                    ),
                    Call("handoff", note="{note}", save_as="handoff"),
                    Assistant(
                        (
                            "Note {note} names booking {handoff.owner} at {handoff.room} boundary {handoff.boundary}. Signed: {handoff.signed}.",
                        )
                    ),
                ),
            ),
            partial(_cases, notes_only=True),
        ),
        Task(
            "timing_only",
            (
                (
                    User(
                        (
                            "Show the slot times at boundary {boundary}; don't assign reset responsibility.",
                            "When do the bookings around {boundary} end and start? I only need the schedule.",
                            "Look up the room, date and adjacent booking times for {boundary}.",
                        )
                    ),
                    CALENDAR,
                    Assistant(
                        (
                            "{calendar.room} on {calendar.day}: outgoing ends {calendar.ends}; incoming starts {calendar.starts}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observation",
            (
                (
                    User(
                        (
                            "Read reset log {log}. I only need who was recorded doing it.",
                            "Check the observed reset actor in entry {log}; no ownership ruling.",
                            "Who actually reset the room according to log {log}?",
                        )
                    ),
                    Call("log", log="{log}", save_as="logged"),
                    Assistant(("Recorded actor: {logged.by}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("calendar", _calendar),
        ("rule", _rule),
        ("handoff", _handoff),
        ("log", _log),
        ("bookings", _bookings),
    )
}
