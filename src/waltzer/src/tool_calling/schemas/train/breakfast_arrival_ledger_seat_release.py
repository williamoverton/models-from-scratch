"""Replay a fictional breakfast ledger without releasing or seating anyone."""

from collections import defaultdict
from itertools import permutations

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


def _events(ledger):
    for row in ledger.split("/"):
        minute, event = row.split(":")
        yield int(minute), event


def _timeline(ledger, cutoff):
    events = defaultdict(list)
    for minute, event in _events(ledger):
        events[minute].append(event)
    events[int(cutoff)].append("cutoff")
    return events


def _read_ledger(ledger):
    rows = sorted(_events(ledger))
    return {
        "entries": "/".join(f"{minute}:{event}" for minute, event in rows),
        "rows": len(rows),
    }


def _review_ties(ledger, cutoff):
    batches = _timeline(ledger, cutoff)
    tied = [
        f"{minute}:{','.join(batches[minute])}"
        for minute in sorted(batches)
        if len(batches[minute]) > 1
    ]
    return {"ties": "/".join(tied) or "none"}


def _orders(events, order):
    if order == "disputed":
        return tuple(permutations(events))
    arrival_first = order == "arrival-first"
    return (
        tuple(sorted(events, key=lambda event: event.startswith("+") != arrival_first)),
    )


def _step(state, places, order):
    state = list(state)
    for event in order:
        if event == "cutoff":
            state = ["R" if mark == "H" else mark for mark in state]
        else:
            slot = places[event[1:]]
            if state[slot] == "H":
                state[slot] = "A" if event.startswith("+") else "R"
    return tuple(state)


def _replay(holds, ledger, cutoff, order):
    places = {name: i for i, name in enumerate(holds.split("/"))}
    states = {("H",) * len(places)}
    timeline = _timeline(ledger, cutoff)
    for minute in sorted(timeline):
        orders = _orders(timeline[minute], order)
        states = {
            _step(state, places, sequence) for state in states for sequence in orders
        }
    counts = {state.count("R") for state in states}
    always, maybe, never = [], [], []
    for name, i in places.items():
        possibilities = {state[i] for state in states}
        group = (
            always
            if possibilities == {"R"}
            else maybe
            if "R" in possibilities
            else never
        )
        group.append(name)
    return {
        "bounds": f"{min(counts)}/{max(counts)}",
        "totals": "/".join(map(str, sorted(counts))),
        "always": "/".join(always) or "-",
        "maybe": "/".join(maybe) or "-",
        "claimed": "/".join(never) or "-",
    }


def _read_tally(tally):
    return {"reported": tally, "note": "blank" if tally == "?" else "recorded"}


def _audit(totals, reported):
    values = totals.split("/")
    if reported == "?":
        return {"finding": "blank tally; comparison unavailable"}
    if reported not in values:
        return {"finding": "the tally conflicts with every permitted replay"}
    if len(values) > 1:
        return {
            "finding": "the tally is possible but the ordering does not establish it"
        }
    return {"finding": "the tally matches the uniquely established count"}


def _cases(rng, count):
    for _ in range(count):
        first, second, third = rng.sample(
            ("Ada", "Bea", "Cal", "Dev", "Eli", "Fay", "Gus", "Ivy"), 3
        )
        cutoff = rng.randint(12, 48)
        first_time = cutoff + rng.choice((-2, -1, 0, 0, 1, 3))
        second_time = cutoff - rng.randint(2, 6)
        cancellation = second_time + rng.choice((-1, 0, 0, 1, 2))
        rows = [
            f"{first_time}:+{first}",
            f"{second_time}:+{second}",
            f"{cancellation}:-{second}",
        ]
        if rng.randrange(3):
            rows.append(f"{cutoff + rng.choice((-4, -1, 0, 1, 4))}:+{third}")
        rng.shuffle(rows)
        order = rng.choice(("disputed", "disputed", "arrival-first", "release-first"))
        tally = rng.choice(("0", "1", "1", "2", "2", "3", "?"))
        yield dict(
            holds=f"{first}/{second}/{third}",
            cutoff=str(cutoff),
            ledger="/".join(rows),
            order=order,
            tally=tally,
        )


def _ask(evidence, *variants):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, alternate, *params):
    return Tool(
        id_, (id_, alias), (desc, alternate), tuple(Parameter(p) for p in params)
    )


LEDGER = " Ledger minute:event rows: {ledger}; + arrival, - release request; row order means nothing."
CUT = " Automatic cutoff release at minute {cutoff}."
RULE = (
    " Initially held: {holds}. Arrival claims a held place; a release cannot undo a claim."
    " Cutoff releases all still held; releases are final. At ties use {order} (cutoff counts as a release); disputed means every order."
)
TALLY = " Independent closing tally of released places: {tally} (? blank)."
LEDGER_PARAM = ("ledger", "arrival_rows")
CUT_PARAM = ("cutoff", "release_minute")
TALLY_PARAM = ("tally", "closing_count")
REPLAY = Call(
    "replay_hold_ledger",
    save_as="replay",
    holds="{holds}",
    ledger="{ledger}",
    cutoff="{cutoff}",
    order="{order}",
)
READ = Call("read_closing_tally", save_as="record", tally="{tally}")

SCHEMA = Schema(
    "breakfast_arrival_ledger_seat_release",
    (
        _tool(
            "read_arrival_rows",
            "transcribe_place_ledger",
            "List recorded arrival and release events without replaying them.",
            "Read the ledger rows by minute, leaving ties unresolved.",
            LEDGER_PARAM,
        ),
        _tool(
            "identify_tied_events",
            "flag_ledger_collisions",
            "Flag events sharing a minute, including the cutoff.",
            "Find same-minute batches without deciding which event took priority.",
            LEDGER_PARAM,
            CUT_PARAM,
        ),
        _tool(
            "replay_hold_ledger",
            "bound_virtual_releases",
            "Replay named holds and bound releases under the stated tie policy.",
            "Simulate arrivals, releases and cutoff; report possible outcomes only.",
            ("holds", "initial_places"),
            LEDGER_PARAM,
            CUT_PARAM,
            ("order", "tie_policy"),
        ),
        _tool(
            "read_closing_tally",
            "inspect_release_count",
            "Transcribe an independent closing count, preserving blanks.",
            "Read the recorded total without reconciling it.",
            TALLY_PARAM,
        ),
        _tool(
            "audit_release_tally",
            "check_reachable_count",
            "Compare an observed total to the replay’s attainable counts.",
            "Identify a match, a possible but unproven total, or a contradiction.",
            ("totals", "possible_counts"),
            ("reported", "observed_count"),
        ),
    ),
    (
        Task(
            "read_only",
            (
                (
                    _ask(
                        LEDGER,
                        "No cutoff has been confirmed. Read the ledger back and don’t release anything.",
                        "What events are actually written down? Do not decide whether a place opened up.",
                        "List the recorded rows by minute without treating that order as proof for ties.",
                    ),
                    Call("read_arrival_rows", ledger="{ledger}"),
                    Assistant(
                        (
                            "{result.rows} recorded rows: {result.entries}. Within a minute the order is not established. No places released.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "timing_review",
            (
                (
                    _ask(
                        LEDGER + CUT,
                        "Which minutes have multiple events, counting cutoff? Leave their order undecided.",
                        "Flag any same-minute conflicts for review without replaying the seating.",
                        "Show the tied batches, including the automatic release if it shares a minute.",
                    ),
                    Call("identify_tied_events", ledger="{ledger}", cutoff="{cutoff}"),
                    Assistant(
                        (
                            "Same-minute batches: {result.ties}. This does not establish ordering or release places.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "replay",
            (
                (
                    _ask(
                        LEDGER + CUT + RULE,
                        "Replay this on paper. Give the release bounds and which names are definitely or possibly released.",
                        "How many named places could have opened up? Show lower and upper totals and separate definite from uncertain releases.",
                        "Give the possible closing counts and each place’s status under the documented ordering; don’t seat or release anyone.",
                    ),
                    REPLAY,
                    Assistant(
                        (
                            "Release bounds (min/max): {replay.bounds}; attainable totals: {replay.totals}. Released for sure: {replay.always}; order-dependent: {replay.maybe}; claimed for sure: {replay.claimed}. No actual releases.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "recorded_count",
            (
                (
                    _ask(
                        TALLY,
                        "What does the closing tally say? Don’t reconstruct it.",
                        "Report the tally as recorded, not what the ledger might imply.",
                        "Read the observed count only, with blanks left as blanks.",
                    ),
                    READ,
                    Assistant(("Closing tally: {record.reported} ({record.note}).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    _ask(
                        LEDGER + CUT + RULE + TALLY,
                        "Reconcile the independent closing tally with all orders allowed by the ledger.",
                        "Check whether the recorded release count is established, merely possible, or inconsistent.",
                        "Replay the holds and audit the closing count without applying any changes.",
                    ),
                    REPLAY,
                    READ,
                    Call(
                        "audit_release_tally",
                        save_as="audit",
                        totals="{replay.totals}",
                        reported="{record.reported}",
                    ),
                    Assistant(
                        (
                            "Attainable release counts: {replay.totals}; recorded: {record.reported}. Audit: {audit.finding}. No actual releases.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_arrival_rows": (direct_case, _read_ledger),
    "identify_tied_events": (direct_case, _review_ties),
    "replay_hold_ledger": (direct_case, _replay),
    "read_closing_tally": (direct_case, _read_tally),
    "audit_release_tally": (direct_case, _audit),
}
