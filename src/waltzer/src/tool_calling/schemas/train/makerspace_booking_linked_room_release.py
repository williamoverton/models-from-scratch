"""Reconcile retained room records after a scoped amendment in a fictional ledger."""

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

OUTCOMES = ("posted", "lag", "approval", "revision", "scope", "unchanged")
ROOMS = (
    "Alder",
    "Cedar",
    "Clover",
    "Elm",
    "Fern",
    "Iris",
    "Moss",
    "Oak",
    "Pine",
    "Reed",
    "Yew",
)
RULE = "Omit only rooms named for release. Omit a linked pair only if both rooms are named."


def _list(rooms):
    return ",".join(sorted(rooms)) or "none"


def _retained(original, pair, scope):
    release = set(scope)
    if not release.issuperset(pair):
        release.difference_update(pair)
    return set(original) - release


def _fixtures():
    rng = Random(51437)
    count = 192 * len(OUTCOMES)
    keys = iter(rng.sample(range(0x10000), count))
    receipts = iter(rng.sample(range(0x10000), count))
    rows, pools = {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(192):
            key = f"L{next(keys):04X}"
            original = sorted(rng.sample(ROOMS, rng.choice((3, 4))))
            pair = sorted(rng.sample(original, 2))
            scope = sorted(rng.sample(original, rng.randint(1, len(original))))
            expected = _retained(original, pair, scope)
            recorded = (
                expected
                if outcome == "unchanged"
                else expected ^ {rng.choice(original)}
            )
            revision = rng.randrange(2, 12)
            # The roster is built from independent held entries; a lagging export retains its old set.
            kept_entries = (
                set() if all(room in scope for room in pair) else set(pair)
            ) | {room for room in original if room not in pair and room not in scope}
            if outcome == "scope":
                scope = sorted(
                    scope
                    + [rng.choice([room for room in ROOMS if room not in original])]
                )
            rows[key] = {
                "booking": {
                    "revision": revision,
                    "original": original,
                    "linked": pair,
                    "retained": _list(recorded),
                },
                "amendment": {
                    "approved": outcome != "approval",
                    "base": revision - (outcome == "revision"),
                    "release": scope,
                },
                "roster": _list(
                    kept_entries if outcome in ("posted", "unchanged") else recorded
                ),
                "receipt": f"{next(receipts):04X}",
            }
            pools[outcome].append(key)
    return rows, pools


ROWS, POOLS = _fixtures()


def _booking(reservation):
    return ROWS[reservation]["booking"]


def _amendment(reservation):
    return ROWS[reservation]["amendment"]


def _rule(reservation):
    return {"rule": RULE}


def _roster(reservation):
    return {"retained": ROWS[reservation]["roster"]}


def _record(reservation, rooms):
    booking, amendment = _booking(reservation), _amendment(reservation)
    scope = amendment["release"]
    if (
        not amendment["approved"]
        or amendment["base"] != booking["revision"]
        or not set(scope) <= set(booking["original"])
    ):
        return {"status": "unsupported"}
    expected = _list(_retained(booking["original"], booking["linked"], scope))
    if rooms != expected or rooms == booking["retained"]:
        return {"status": "not written"}
    return {"receipt": ROWS[reservation]["receipt"]}


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for reservation in rng.sample(pool, count):
        booking, amendment = _booking(reservation), _amendment(reservation)
        scope = amendment["release"]
        yield {
            "reservation": reservation,
            "target": _list(_retained(booking["original"], booking["linked"], scope)),
            "outside": _list(set(scope) - set(booking["original"])),
        }


REQUEST = User(
    (
        "Correct {reservation}'s retained-room record under the linkage rule. Change it only for an approved amendment on the current revision naming only original rooms. Verify against the roster.",
        "For {reservation}, reconcile retained rooms with the linkage rule. Require approval, the same revision and an in-booking scope. Check the roster after any change.",
        "Fix the retained list for {reservation} if needed. Apply linkage only to an approved, revision-matched amendment limited to original rooms; confirm any write in the roster.",
    )
)
BOOKING = Call("booking", reservation="{reservation}", save_as="booking")
AMENDMENT = Call("amendment", reservation="{reservation}", save_as="amendment")
ROSTER = Call("roster", reservation="{reservation}", save_as="roster")
FINDINGS = {
    "posted": "Recorded retained rooms: {target} ({posting.receipt}). The roster also shows {roster.retained}.",
    "lag": "Recorded {target} ({posting.receipt}), but the roster shows {roster.retained}. The change isn't verified.",
    "approval": "No change: the amendment has no approval.",
    "revision": "No change: the amendment uses revision {amendment.base}, but the booking is on {booking.revision}.",
    "scope": "No change: {outside} is named for release but isn't in the original reservation.",
    "unchanged": "Applying the scoped release and linkage rule leaves {booking.retained}, already on record. No change.",
}


def _reconcile(outcome):
    steps = (REQUEST, BOOKING, AMENDMENT)
    if outcome in ("posted", "lag"):
        steps += (
            Call(
                "record",
                reservation="{reservation}",
                rooms="{target}",
                save_as="posting",
            ),
            ROSTER,
        )
    return Task(
        outcome,
        ((*steps, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


RESERVATION = Parameter(("reservation", "booking_ref"))
SCHEMA = Schema(
    "makerspace_booking_linked_room_release",
    (
        Tool(
            "booking",
            ("read_room_booking", "get_linked_rooms"),
            (
                f"Read original and retained rooms and revision. {RULE}",
                "Read the room ledger. Keep unnamed rooms. A linked room is released only if both partners are named.",
            ),
            (RESERVATION,),
        ),
        Tool(
            "amendment",
            ("read_room_amendment", "get_release_scope"),
            (
                "Read approval, base revision and named release scope.",
                "Show what the amendment requests and whether it is approved.",
            ),
            (RESERVATION,),
        ),
        Tool(
            "record",
            ("record_retained_rooms", "update_retention_ledger"),
            (
                "Replace retained room record with alphabetized CSV or none.",
                "Record the retained room set as sorted comma-separated names, or none.",
            ),
            (RESERVATION, Parameter(("rooms", "room_set"))),
        ),
        Tool(
            "roster",
            ("read_retained_roster", "get_room_export"),
            (
                "Read retained rooms from the separate roster.",
                "Show rooms reported retained in the independent export.",
            ),
            (RESERVATION,),
        ),
        Tool(
            "rule",
            ("read_release_link_rule", "get_linkage_policy"),
            (
                "Read the linked-pair release rule.",
                "Look up the policy on one-sided linked releases.",
            ),
            (RESERVATION,),
        ),
    ),
    (
        *(_reconcile(outcome) for outcome in OUTCOMES),
        _lookup(
            "booking",
            (
                "Which rooms are linked in {reservation}'s original booking?",
                "Read the linked pair on {reservation}, without making changes.",
                "What two rooms does the booking for {reservation} link?",
            ),
            BOOKING,
            "The linked pair is {booking.linked}.",
        ),
        _lookup(
            "amendment",
            (
                "Which rooms are named for release in {reservation}'s amendment?",
                "Show the requested release scope on {reservation}, not the actual retained list.",
                "Read the draft or approved release request for {reservation}; don't apply it.",
            ),
            AMENDMENT,
            "The amendment names {amendment.release}; approved: {amendment.approved}.",
        ),
        _lookup(
            "roster",
            (
                "Which rooms does the roster show as retained for {reservation}?",
                "Just read the exported retained room list for {reservation}.",
                "Show me the roster's view of {reservation}, not the booking ledger.",
            ),
            ROSTER,
            "The roster shows {roster.retained}.",
        ),
        _lookup(
            "rule",
            (
                "What happens to the linked pair if {reservation}'s amendment names only one of them?",
                "Read the linked-room release rule for {reservation}; don't apply it.",
                "For {reservation}, does one named room suffice to omit its linked pair?",
            ),
            Call("rule", reservation="{reservation}"),
            "{result.rule}",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "booking": (direct_case, _booking),
    "amendment": (direct_case, _amendment),
    "record": (direct_case, _record),
    "roster": (direct_case, _roster),
    "rule": (direct_case, _rule),
}
