"""Replay fictional art-day token occupancy within an exact station sitting."""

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


def _interleave(rng, chains):
    pending = [iter(chain) for chain in chains]
    heads = [next(chain) for chain in pending]
    timeline = []
    while heads:
        pos = rng.randrange(len(heads))
        timeline.append(heads[pos])
        following = next(pending[pos], None)
        if following is None:
            heads.pop(pos)
            pending.pop(pos)
        else:
            heads[pos] = following
    first_events = tuple(timeline)
    for _ in range(rng.randint(1, 4)):
        event = rng.choice(first_events)
        timeline.insert(rng.randint(timeline.index(event) + 1, len(timeline)), event)
    return timeline


def _fixtures():
    rng = Random(8167)
    ids = iter(rng.sample(range(1000, 10000), 4 * 180))
    limits, journals, counts, reservations, cases = {}, {}, {}, {}, []
    outcomes = [kind for kind in range(6) for _ in range(30)]
    rng.shuffle(outcomes)
    for kind in outcomes:
        scope, other, journal, capture = (
            f"{rng.choice(('Dye', 'Ink', 'Clay', 'Paper'))}-{next(ids)}"
            if prefix == "S"
            else f"{prefix}{next(ids)}"
            for prefix in "SSJC"
        )
        held, closed, picked, walkin = rng.sample("abcdefghjkmnpqrstuvwxyz", 4)
        a, b, c, d = (rng.randint(1, 5) for _ in range(4))
        events = _interleave(
            rng,
            (
                (("hold", held, a),),
                (("hold", closed, b), ("release", closed, 0)),
                (("hold", picked, c), ("issue", picked, 0)),
                (("walk-in", walkin, d),),
            ),
        )
        counted = a + c + d
        amount = rng.randint(1, 5)
        limits[scope] = (
            counted
            + amount
            + (rng.randint(1, 3) if kind == 0 else -1 if kind == 2 else 0)
        )
        journal_scope = other if kind == 4 else scope
        journals[journal] = (journal_scope, capture, events)
        counts[capture] = {
            "scope": other if kind == 5 else journal_scope,
            "used": counted + (rng.choice((-1, 1)) if kind == 3 else 0),
        }
        reservations[journal] = {
            held: ("held", a),
            closed: ("released", b),
            picked: ("issued", c),
        }
        cases.append(
            (scope, journal, capture, amount, rng.choice((held, closed, picked)))
        )
    return limits, journals, counts, reservations, cases


LIMITS, JOURNALS, COUNTS, RESERVATIONS, CASES = _fixtures()


def _limit(scope):
    return {"capacity": LIMITS[scope]}


def _policy(scope):
    return {
        "scope": scope,
        "hold_requires": "journal ref, number of units, explicit approval",
    }


def _journal(journal):
    scope, capture, events = JOURNALS[journal]
    return {
        "scope": scope,
        "count_ref": capture,
        "events": "; ".join(
            f"{action} {ref}" + (f":{n}" if n else "") for action, ref, n in events
        ),
    }


def _witness(capture):
    return COUNTS[capture]


def _reservation(journal, reservation):
    state, size = RESERVATIONS[journal][reservation]
    return {"scope": JOURNALS[journal][0], "state": state, "units": size}


def _replay(events):
    seen, entries = set(), {}
    for action, ref, units in events:
        if (action, ref) in seen:
            continue
        seen.add((action, ref))
        if action in ("hold", "walk-in"):
            entries[ref] = ("held" if action == "hold" else "issued", units)
        else:
            entries[ref] = (
                "issued" if action == "issue" else "released",
                entries[ref][1],
            )
    return sum(units for state, units in entries.values() if state != "released")


def _finding(scope, journal, amount):
    journal_scope, capture, events = JOURNALS[journal]
    if journal_scope != scope:
        return f"The journal covers {journal_scope}, not {scope}. I can't confirm room for this sitting."
    witness = _witness(capture)
    if witness["scope"] != scope:
        return f"The steward count covers {witness['scope']}, not {scope}. Capacity isn't verified."
    used = _replay(events)
    if used != witness["used"]:
        return f"Journal replay uses {used} units; the steward counted {witness['used']}. No capacity decision on conflicting counts."
    spare = LIMITS[scope] - used
    decision = "would fit" if amount <= spare else "would not fit"
    return f"Both records account for {used} occupied units, leaving {spare}. A hold of {amount} {decision}. No hold placed."


def _cases(rng, count):
    for scope, journal, capture, amount, reservation in rng.sample(CASES, count):
        yield dict(
            scope=scope,
            journal=journal,
            capture=capture,
            amount=amount,
            reservation=reservation,
            finding=_finding(scope, journal, amount),
        )


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


SCOPE = Parameter(("scope", "station_sitting"))
JOURNAL = Parameter(("journal", "event_log"))
CAPTURE = Parameter(("capture", "count_ref"))
RESERVATION = Parameter(("reservation", "hold_ref"))

SCHEMA = Schema(
    id="art_day_token_station_capacity_reservation_state",
    tools=(
        Tool(
            "limit",
            ("station_token_cap", "read_sitting_capacity"),
            (
                "Read the capacity for one station sitting.",
                "Get a token limit by exact station and sitting key.",
            ),
            (SCOPE,),
        ),
        Tool(
            "journal",
            ("read_token_events", "station_token_journal"),
            (
                "Read scoped token events; repeated action/ref pairs are copies.",
                "Get a scoped journal and count ref. Issue converts a hold; repeated events aren't new.",
            ),
            (JOURNAL,),
        ),
        Tool(
            "witness",
            ("steward_occupancy", "count_sheet_read"),
            (
                "Read independent occupied units and count scope.",
                "Get the steward's scoped count of held and issued units.",
            ),
            (CAPTURE,),
        ),
        Tool(
            "reservation",
            ("token_hold_status", "reservation_state_read"),
            (
                "Read one reservation's scoped state and original size.",
                "Look up held, released or issued status in one journal.",
            ),
            (JOURNAL, RESERVATION),
        ),
        Tool(
            "policy",
            ("token_hold_requirements", "read_sitting_hold_policy"),
            (
                "Read requirements for a new hold in one sitting.",
                "Get the station's hold intake rules, not current availability.",
            ),
            (SCOPE,),
        ),
    ),
    tasks=(
        _task(
            "assess_room",
            (
                "Would {amount} more fictional token units fit in {scope} using journal {journal}? Check against the steward count; don't book.",
                "For sitting {scope}, reconcile {journal} with the independent count before saying if {amount} units would fit.",
                "Dry run for {scope}: can it take a {amount}-unit hold? Replay {journal}, then check the count and cap.",
            ),
            Call("journal", journal="{journal}", save_as="events"),
            Call("limit", scope="{scope}", save_as="cap"),
            Call("witness", capture="{events.count_ref}"),
            Assistant(("{finding}",)),
        ),
        _task(
            "limit_only",
            (
                "What's the posted token capacity for {scope}, not the balance left?",
                "Pull the cap for sitting {scope}; I don't need a count.",
                "How many token units is {scope} allotted in total?",
            ),
            Call("limit", scope="{scope}"),
            Assistant(("The posted cap for {scope} is {result.capacity} units.",)),
        ),
        _task(
            "count_only",
            (
                "What occupied-unit number did the steward report on {capture}, and for which sitting?",
                "Read the independent occupancy sheet {capture}; don't replay the journal.",
                "Give me the steward tally and its scope from count sheet {capture}.",
            ),
            Call("witness", capture="{capture}"),
            Assistant(
                ("{result.scope}: the steward counted {result.used} occupied units.",)
            ),
        ),
        _task(
            "reservation_status",
            (
                "Is reservation {reservation} in {journal} still held, released or already issued?",
                "Find the current state and size of hold {reservation} in {journal}.",
                "What happened to reservation {reservation} on journal {journal}? Include the sitting and units.",
            ),
            Call("reservation", journal="{journal}", reservation="{reservation}"),
            Assistant(
                (
                    "Reservation {reservation} in {result.scope} is {result.state}; original size {result.units} units.",
                )
            ),
        ),
        _task(
            "intake_only",
            (
                "We might put aside some tokens for {scope}, but nothing is approved. What would a hold need?",
                "Could someone reserve a few units for {scope}? I don't have the amount or signoff. Read the intake rules.",
                "Check what I'd need before asking for a hold at {scope}; I haven't chosen a size or approved it.",
            ),
            Call("policy", scope="{scope}"),
            Assistant(
                (
                    "For {scope}, a new hold requires: {result.hold_requires}. Nothing booked.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)


SIMULATIONS = {
    "limit": (direct_case, _limit),
    "journal": (direct_case, _journal),
    "witness": (direct_case, _witness),
    "reservation": (direct_case, _reservation),
    "policy": (direct_case, _policy),
}
