"""Count scoped arrivals and attended table visits on their own bases."""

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


def _fixtures():
    rng = Random(73015)
    masks = [mask for mask in range(8) for _ in range(195)]
    rng.shuffle(masks)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(masks) * 4))
    events, gates, tables = {}, {}, {}
    for mask in masks:
        event, door, visits, receipt = (f"{next(refs):06X}" for _ in range(4))
        occurrence, neighbor, *members = (
            f"{n:02X}" for n in rng.sample(range(16, 256), 7)
        )
        a, b, c, d, outsider = members
        first, second = rng.sample(("A", "B", "C", "D", "E"), 2)
        people = rng.sample((a, b, c, d), rng.randrange(2, 5))
        gate = [[occurrence, member] for member in people]
        # Include each kind of noise independently without growing the ledger.
        if rng.randrange(2):
            gate.append([occurrence, rng.choice(people)])
        if rng.randrange(2):
            gate.append([neighbor, outsider])
        rng.shuffle(gate)
        transfer = rng.choice(people)
        other = rng.choice([member for member in people if member != transfer])
        seats = [
            [occurrence, transfer, first, "attended"],
            [occurrence, transfer, second, "attended"],
            [occurrence, other, first, "attended"],
            [occurrence, other, first, "attended"],
            [neighbor, outsider, second, "attended"],
            [occurrence, outsider, second, "reserved"],
        ]
        if rng.choice((True, False)):
            seats.append(
                [
                    occurrence,
                    rng.choice((a, b, c, d)),
                    rng.choice((first, second)),
                    "attended",
                ]
            )
        rng.shuffle(seats)
        notice_occurrence = occurrence if mask & 1 else neighbor
        basis = "unique arrivals" if mask & 2 else "table visits"
        baseline = (
            len({member for run, member in gate if run == notice_occurrence})
            if basis == "unique arrivals"
            else len(
                {
                    (member, table)
                    for run, member, table, status in seats
                    if run == notice_occurrence and status == "attended"
                }
            )
        )
        posted_count = baseline
        if mask & 4:
            posted_count += rng.choice((-1, 1)) if baseline else 1
        notice = {
            "occurrence": notice_occurrence,
            "basis": basis,
            "count": posted_count,
        }
        events[event] = (
            {"occurrence": occurrence, "door": door, "visits": visits},
            notice,
            receipt,
        )
        gates[door], tables[visits] = gate, seats
    return events, gates, tables


_EVENTS, _GATES, _TABLES = _fixtures()


def _scope(event):
    return _EVENTS[event][0]


def _entry(door):
    return {"columns": "occurrence, person", "scans": _GATES[door]}


def _visits(visits):
    return {"columns": "occurrence, person, table, status", "rows": _TABLES[visits]}


def _notice(event):
    return _EVENTS[event][1]


def _unique(scope):
    return len(
        {
            person
            for occurrence, person in _GATES[scope["door"]]
            if occurrence == scope["occurrence"]
        }
    )


def _table_counts(scope):
    pairs = {
        (person, table)
        for occurrence, person, table, status in _TABLES[scope["visits"]]
        if occurrence == scope["occurrence"] and status == "attended"
    }
    return {
        table: sum(visit_table == table for _, visit_table in pairs)
        for table in sorted({table for _, table in pairs})
    }


def _comparison(scope, notice):
    if notice["occurrence"] != scope["occurrence"]:
        return "That bulletin is for a different occurrence"
    if notice["basis"] != "unique arrivals":
        return "That bulletin counts table visits, not unique arrivals"
    return (
        "The posted count matches"
        if notice["count"] == _unique(scope)
        else "The posted count disagrees"
    )


def _correct(event, occurrence, count):
    scope, notice, receipt = _EVENTS[event]
    if (
        occurrence != scope["occurrence"]
        or count != str(_unique(scope))
        or _comparison(scope, notice) != "The posted count disagrees"
    ):
        return {"status": "not updated"}
    return {"status": "updated", "receipt": receipt}


def _cases(rng, count, *, route=None):
    pool = []
    for event, (scope, notice, _) in _EVENTS.items():
        unique = _unique(scope)
        comparison = _comparison(scope, notice)
        decision = "correct" if comparison == "The posted count disagrees" else "leave"
        if route is not None and route != decision:
            continue
        counts = _table_counts(scope)
        pool.append(
            {
                "event": event,
                **scope,
                "unique": unique,
                "participation": sum(counts.values()),
                "per_table": ", ".join(
                    f"{table}: {total}" for table, total in counts.items()
                ),
                "comparison": comparison,
            }
        )
    return rng.sample(pool, count)


EVENT = Parameter(("event", "exchange_event"))
DOOR = Parameter(("door", "scan_ledger"))
VISITS = Parameter(("visits", "table_ledger"))
SCOPE = Call("scope", event="{event}", save_as="scope")
ENTRY = Call("entry", door="{scope.door}", save_as="arrivals")
TABLES = Call("visits", visits="{scope.visits}", save_as="tables")
NOTICE = Call("notice", event="{event}", save_as="posted")
CORRECT = User(
    (
        "Correct {event}'s bulletin only if it's for this occurrence, uses unique arrivals, and disagrees with the deduped door scans. Otherwise leave it alone.",
        "For {event}, replace the bulletin's unique-person count only if it refers to the right occurrence and differs from the distinct check-ins. Don't touch table-visit totals.",
        "Check {event}'s bulletin against distinct door arrivals. Update it only for a wrong unique-arrival count on the same occurrence; otherwise make no change.",
    )
)

SIMULATIONS = {
    "scope": (direct_case, _scope),
    "entry": (direct_case, _entry),
    "visits": (direct_case, _visits),
    "notice": (direct_case, _notice),
    "correct": (direct_case, _correct),
}

SCHEMA = Schema(
    id="language_exchange_attendance_count_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "scope",
            ("read_exchange_occurrence", "get_attendance_sources"),
            (
                "Read the exact occurrence ID and references for both attendance ledgers.",
                "Resolve an event to its occurrence, door scans and table logs.",
            ),
            (EVENT,),
        ),
        Tool(
            "entry",
            ("read_door_checkins", "get_arrival_scans"),
            (
                "Read arrival scans, including repeats and adjacent occurrences.",
                "Get raw occurrence and person IDs from a door ledger.",
            ),
            (DOOR,),
        ),
        Tool(
            "visits",
            ("read_table_visit_log", "get_table_presence_rows"),
            (
                "Read table attendance and reservation rows, including transfers.",
                "Get raw person, table, status and occurrence for each row.",
            ),
            (VISITS,),
        ),
        Tool(
            "notice",
            ("read_attendance_bulletin", "get_posted_count_basis"),
            (
                "Read the posted occurrence, count, and count basis.",
                "Inspect the independent published headcount record.",
            ),
            (EVENT,),
        ),
        Tool(
            "correct",
            ("update_unique_arrival_bulletin", "replace_published_headcount"),
            (
                "Correct only a discrepant same-occurrence unique-arrival count.",
                "Replace the posted unique count for the specified occurrence.",
            ),
            (
                EVENT,
                Parameter(("occurrence", "run_id")),
                Parameter(("count", "unique_total")),
            ),
        ),
    ),
    tasks=(
        Task(
            "correct_unique_bulletin",
            (
                (
                    CORRECT,
                    NOTICE,
                    SCOPE,
                    ENTRY,
                    Call(
                        "correct",
                        event="{event}",
                        occurrence="{scope.occurrence}",
                        count="{unique}",
                    ),
                    Assistant(
                        (
                            "Corrected unique arrivals from {posted.count} to {unique} for occurrence {scope.occurrence}. Receipt {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="correct"),
        ),
        Task(
            "leave_bulletin_alone",
            (
                (
                    CORRECT,
                    NOTICE,
                    SCOPE,
                    ENTRY,
                    Assistant(
                        (
                            "No change. {comparison}. Occurrence {scope.occurrence} has {unique} unique arrivals.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="leave"),
        ),
        Task(
            "preview_both_bases",
            (
                (
                    User(
                        (
                            "For {event}, show unique door arrivals and table participation separately. Count a person once per table attended, including both tables after a transfer; ignore reservations and other occurrences.",
                            "Give me {event}'s distinct check-in count and its attended person/table counts, separately. Deduplicate rescans and same-table repeats; keep both attended tables for transfers. Scope to this occurrence.",
                            "Read-only totals for {event}: dedup door arrivals by person, and participation by person and attended table. Keep transfer visits to distinct tables, not reservations or rows from other occurrences.",
                        )
                    ),
                    SCOPE,
                    ENTRY,
                    TABLES,
                    Assistant(
                        (
                            "Occurrence {scope.occurrence}: {unique} unique arrivals; {participation} attended person/table pairs ({per_table}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_one_table_ledger",
            (
                (
                    User(
                        (
                            "In table ledger {visits}, count distinct attended person/table pairs for occurrence {occurrence}. Don't use gate scans.",
                            "Get participation by table for occurrence {occurrence} from {visits}, excluding reservations and repeat rows for the same person and table.",
                            "Use {visits} to count attended visits in {occurrence}: dedup at each table, but retain separate tables for a transfer.",
                        )
                    ),
                    Call("visits", visits="{visits}"),
                    Assistant(
                        (
                            "Occurrence {occurrence}: {participation} person/table pairs ({per_table}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_one_door_ledger",
            (
                (
                    User(
                        (
                            "How many different people scanned in for occurrence {occurrence} on door ledger {door}? No table count.",
                            "Use door ledger {door} to count distinct arrivals for {occurrence} only; ignore repeats and other occurrences.",
                            "Give me the deduped arrivals in {door} for occurrence {occurrence}. Don't read the bulletin.",
                        )
                    ),
                    Call("entry", door="{door}"),
                    Assistant(
                        ("Occurrence {occurrence} had {unique} unique arrivals.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_published_basis",
            (
                (
                    User(
                        (
                            "Verify whether {event}'s published number agrees with the unique arrivals from its door scans. If it's for a different occurrence or basis, say so. Don't correct it.",
                            "Is the bulletin for {event} comparable to, and consistent with, the count of distinct check-ins? Read-only.",
                            "Against the real unique arrivals for {event}, check the bulletin's occurrence, basis and number. Don't update it.",
                        )
                    ),
                    NOTICE,
                    SCOPE,
                    ENTRY,
                    Assistant(
                        (
                            "{comparison}. Bulletin: {posted.count} {posted.basis} for {posted.occurrence}; door: {unique} unique arrivals for {scope.occurrence}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
