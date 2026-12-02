"""Bound section coverage without treating unknown RSVPs as commitments."""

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

PARTS = ("S", "A", "T")


def _fixtures():
    rng = Random(68023)
    for _ in range(420):
        key = f"Q{rng.getrandbits(40):010x}"
        people = rng.sample(
            ("Ada", "Bo", "Cal", "Dia", "Eli", "Fay", "Gia", "Hal", "Ira", "Jo"), 6
        )
        eligibility = dict(
            zip(
                people,
                ("SA", "AT", "T", "S", "A", rng.choice(("S", "A", "T", "ST"))),
                strict=True,
            )
        )
        attendance = {
            name: rng.choices(("yes", "no", "?"), (5, 2, 3))[0] for name in people
        }
        yield (
            key,
            {
                "needs": tuple(rng.choices((1, 2), (4, 1), k=3)),
                "distinct": rng.choice((True, False)),
                "eligibility": eligibility,
                "attendance": attendance,
                "door": rng.randint(
                    1, 6
                ),  # Independent entry count, not derived from the confirmations.
                "venue": rng.choice(("North loft", "Studio B", "Hall 3", "West annex")),
            },
        )


ROWS = dict(_fixtures())


def _parts(values):
    return ", ".join(
        f"{part}:{value}" for part, value in zip(PARTS, values, strict=True)
    )


def _rule(rehearsal):
    row = ROWS[rehearsal]
    mode = (
        "one part per singer" if row["distinct"] else "singers may cover multiple parts"
    )
    return f"Minimum {_parts(row['needs'])}; {mode}."


def _eligibility(rehearsal):
    return ", ".join(
        f"{name}:{parts}" for name, parts in ROWS[rehearsal]["eligibility"].items()
    )


def _rsvp(rehearsal):
    row = ROWS[rehearsal]
    return {
        "rsvp": ", ".join(f"{name}:{rsvp}" for name, rsvp in row["attendance"].items()),
        "door_log": row["venue"],
    }


def _door(rehearsal, door_log):
    row = ROWS[rehearsal]
    if row["venue"] != door_log:
        raise ValueError("Wrong check-in log for this rehearsal")
    return (
        f"{row['door']} rostered singers counted at the RSVP cutoff; no part breakdown."
    )


def _calendar(rehearsal):
    return (
        f"Rehearsal room: {ROWS[rehearsal]['venue']}. Calendar has no attendance marks."
    )


def _fits(eligibility, names, needs, distinct):
    if not distinct:
        return all(
            sum(part in eligibility[name] for name in names) >= need
            for part, need in zip(PARTS, needs, strict=True)
        )
    slots = tuple(
        part for part, need in zip(PARTS, needs, strict=True) for _ in range(need)
    )

    def match(index, available):
        if index == len(slots):
            return True
        return any(
            slots[index] in eligibility[name] and match(index + 1, available - {name})
            for name in available
        )

    return match(0, names)


def _cases(rng, count):
    for key in rng.sample(list(ROWS), count):
        row = ROWS[key]
        eligibility = row["eligibility"]
        confirmed = {name for name, mark in row["attendance"].items() if mark == "yes"}
        possible = {name for name, mark in row["attendance"].items() if mark != "no"}
        low = [sum(part in eligibility[name] for name in confirmed) for part in PARTS]
        high = [sum(part in eligibility[name] for name in possible) for part in PARTS]
        guaranteed = _fits(eligibility, confirmed, row["needs"], row["distinct"])
        feasible = _fits(eligibility, possible, row["needs"], row["distinct"])
        verdict = (
            "guaranteed"
            if guaranteed
            else "possible, not guaranteed"
            if feasible
            else "not possible"
        )
        yield {
            "key": key,
            "members": _eligibility(key),
            "policy": _rule(key),
            "room": row["venue"],
            "ranges": _parts(f"{a}–{b}" for a, b in zip(low, high, strict=True)),
            "verdict": verdict,
            "confirmed": len(confirmed),
            "door_total": row["door"],
            "comparison": "agree" if len(confirmed) == row["door"] else "disagree",
        }


KEY = Parameter(("rehearsal", "session_ref"))
RULE = Call("rule", rehearsal="{key}", save_as="rule")
ELIGIBILITY = Call("eligibility", rehearsal="{key}", save_as="eligibility")
RSVP = Call("rsvp", rehearsal="{key}", save_as="rsvp")
SCHEMA = Schema(
    id="vocal_rehearsal_quorum_uncertainty_bounds",
    offer_all_tools=True,
    tools=(
        Tool(
            "rule",
            ("quorum_rule", "read_section_minima"),
            (
                "Read part minima and sharing policy.",
                "Find required singers and whether roles can overlap.",
            ),
            (KEY,),
        ),
        Tool(
            "eligibility",
            ("section_eligibility", "eligible_parts"),
            (
                "Read parts each singer may cover.",
                "List approved voice assignments, including doubles.",
            ),
            (KEY,),
        ),
        Tool(
            "rsvp",
            ("rsvp_cutoff", "read_singer_replies"),
            (
                "Read RSVP statuses and check-in log label.",
                "Show confirmed, declined and unresolved replies (? = unknown).",
            ),
            (KEY,),
        ),
        Tool(
            "door",
            ("door_tally", "read_entry_count"),
            (
                "Read independent check-in total from the named log.",
                "Get the roster-only door count at RSVP cutoff.",
            ),
            (KEY, Parameter(("door_log", "register_label"))),
        ),
        Tool(
            "calendar",
            ("rehearsal_room", "calendar_venue"),
            ("Read the rehearsal room booking.", "Look up the booked location."),
            (KEY,),
        ),
    ),
    tasks=(
        Task(
            "whole_quorum",
            (
                (
                    User(
                        (
                            "For {key}, give each part's confirmed-to-possible range and tell me if all minima can be met together. Unknowns are independent.",
                            "Is quorum assured, merely possible or impossible for {key}? Use individual unresolved RSVPs and show the section ranges.",
                            "Work out the low and high section counts for {key} and whether we can cover every part at once. Treat open RSVPs independently.",
                        )
                    ),
                    RULE,
                    ELIGIBILITY,
                    RSVP,
                    Assistant(
                        (
                            "Part ranges: {ranges}. These are individual ranges, not additive. Simultaneous quorum is {verdict} under the filed rule.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "section_options",
            (
                (
                    User(
                        (
                            "Which parts may each singer cover in {key}? No headcount needed.",
                            "List approved doubles and single-part singers for {key}, regardless of attendance.",
                            "Pull the eligible voice parts for everyone on {key}, not their replies.",
                        )
                    ),
                    ELIGIBILITY,
                    Assistant(("Eligible parts: {members}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "confirm_rule",
            (
                (
                    User(
                        (
                            "What are the part minima and doubling rule for {key}? No RSVP analysis.",
                            "Check the filed quorum rule for {key}; can a singer count for multiple parts?",
                            "Read the coverage requirements for {key}, including whether singers must be distinct.",
                        )
                    ),
                    RULE,
                    Assistant(("{policy}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_counts",
            (
                (
                    User(
                        (
                            "For {key}, do confirmed replies and the independent cutoff door tally agree? Don't reconcile either record.",
                            "Compare the yes count on {key} with the entry register for the same cutoff. Keep both as filed.",
                            "Review {key}: does the check-in total match the number of confirmed RSVPs? Don't change any marks.",
                        )
                    ),
                    RSVP,
                    Call(
                        "door",
                        rehearsal="{key}",
                        door_log="{rsvp.door_log}",
                        save_as="door",
                    ),
                    Assistant(
                        (
                            "There are {confirmed} yes replies and {door_total} door entries; the counts {comparison}. Neither record was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "venue_only",
            (
                (
                    User(
                        (
                            "Where is {key} booked? Having a room isn't approval to call it quorate.",
                            "Just give me the calendar location for {key}; don't infer attendance from the booking.",
                            "Which room is reserved for {key}? Leave quorum undecided.",
                        )
                    ),
                    Call("calendar", rehearsal="{key}", save_as="location"),
                    Assistant(("{room}. The room booking doesn't establish quorum.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("rule", _rule),
        ("eligibility", _eligibility),
        ("rsvp", _rsvp),
        ("door", _door),
        ("calendar", _calendar),
    )
}
