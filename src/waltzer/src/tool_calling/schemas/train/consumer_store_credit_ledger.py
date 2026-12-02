import re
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


# All day numbers are in the same statement month. A credit expires before
# any postings on its specified expiration day.
EVENT = re.compile(r"([AB])([+~-])(\d+)@(\d+)(?:/(\d+))?")


def _project(postings, day):
    day = int(day)
    observed = []
    for event in postings.split():
        lot, op, cents, posted, expiry = EVENT.fullmatch(event).groups()
        if int(posted) <= day:
            observed.append(
                (int(posted), lot, op, int(cents), int(expiry) if expiry else None)
            )
    lots = {}
    for posted, lot, op, cents, expiry in sorted(observed, key=lambda event: event[0]):
        if op == "+":
            lots[lot] = (expiry, cents)
        else:
            deadline, available = lots[lot]
            if deadline is None or posted < deadline:
                lots[lot] = (
                    deadline,
                    available - cents if op == "-" else available + cents,
                )
    return [
        (deadline, remaining)
        for deadline, remaining in lots.values()
        if remaining > 0 and (deadline is None or day < deadline)
    ]


def _balance(postings, day):
    return {"cents": sum(remaining for _, remaining in _project(postings, day))}


def _expiry(postings, day):
    expiring = [
        (deadline, remaining)
        for deadline, remaining in _project(postings, day)
        if deadline is not None
    ]
    as_of = f"As of the close of day {day}"
    if not expiring:
        return {"next": f"{as_of}, no available credit has an upcoming expiry"}
    first = min(deadline for deadline, _ in expiring)
    cents = sum(remaining for deadline, remaining in expiring if deadline == first)
    return {
        "next": f"{as_of}, {cents}¢ remains on credit expiring at the start of day {first}"
    }


def _fixtures():
    rng = Random(541837)
    rows = {}
    for i, ref in enumerate(rng.sample(range(10000, 99999), 800)):
        a, b = rng.randrange(300, 1500), rng.randrange(200, 900)
        spend = rng.randrange(100, a + 1)
        expiry = rng.randrange(10, 15)
        reversal = expiry + rng.choice((-2, -1, 0, 1, 2))
        other = rng.choice((expiry, expiry + 5, expiry + 8, None))
        cutoff_days = (3, 7, reversal, expiry)
        if other is not None:
            cutoff_days += (other - 1, other)
        cutoff = rng.choice(cutoff_days)
        # An independently archived close can lag posting or expiry by a day.
        delay = rng.choice((0, 0, 0, 1))
        archived_a = a if cutoff < expiry + delay else 0
        if archived_a and 6 <= cutoff < reversal + delay:
            archived_a -= spend
        archived_b = (
            b if cutoff >= 4 and (other is None or cutoff < other + delay) else 0
        )
        snapshot = archived_a + archived_b
        postings = None
        if i % 4:
            b_deadline = f"/{other}" if other is not None else ""
            postings = (
                f"A+{a}@2/{expiry} A-{spend}@6 A~{spend}@{reversal} B+{b}@4{b_deadline}"
            )
        rows[str(ref)] = (postings, cutoff, snapshot)
    return rows


JOURNALS = _fixtures()


def _read(statement):
    entries, _, _ = JOURNALS[statement]
    return (
        {"postings": entries}
        if entries is not None
        else {"issue": "opening credit entries missing"}
    )


def _snapshot(statement, day):
    _, cutoff, snapshot = JOURNALS[statement]
    return (
        {"cents": snapshot}
        if int(day) == cutoff
        else {"issue": "no snapshot on that day"}
    )


def _verify(projected, snapshot):
    delta = int(projected) - int(snapshot)
    return {"match": "agrees with" if not delta else "differs from", "delta": delta}


def _cases(complete=None):
    rows = tuple(
        (ref, day, entries)
        for ref, (entries, day, _) in JOURNALS.items()
        if complete is None or (entries is not None) == complete
    )

    def cases(rng, count):
        for ref, day, entries in rng.sample(rows, count):
            case = {"statement": ref, "day": str(day)}
            if entries is not None:
                case["postings"] = entries
            yield case

    return cases


STATEMENT = Parameter(("statement", "ledger_ref"))
DAY = Parameter(("day", "as_of_day"))
POSTINGS = Parameter(("postings", "lot_events"))
AS_OF = User(
    (
        "How much was available at the end of day {day} on statement {statement}? Skip the calculation if entries are missing.",
        "For statement {statement}, calculate usable credit through day {day} only from a complete journal.",
        "Use statement {statement} to find the closing balance on day {day}. Tell me if the journal is incomplete.",
    )
)
READ = Call("journal", save_as="journal", statement="{statement}")
SCHEMA = Schema(
    id="consumer_store_credit_ledger",
    offer_all_tools=True,
    tools=(
        Tool(
            "journal",
            ("read_credit_journal", "statement_postings"),
            (
                "Read credit-lot postings or identify missing journal entries.",
                "Get the statement's transaction history, not its balance.",
            ),
            (STATEMENT,),
        ),
        Tool(
            "balance",
            ("project_credit_balance", "ledger_close_math"),
            (
                "Balance at close: lot +/-/~ cents @day[/expiry] are issue, spend, reversal; expiry precedes same-day postings.",
                "Replay lot credits, debits and reversals through day; drop credit before postings on its expiry day.",
            ),
            (POSTINGS, DAY),
        ),
        Tool(
            "expiry",
            ("find_next_credit_expiry", "first_lot_deadline"),
            (
                "Find the earliest expiry among available lots and the balance on those lots at the given close.",
                "Find the next expiry and the as-of balance of credit with that deadline; expiry precedes same-day postings.",
            ),
            (POSTINGS, DAY),
        ),
        Tool(
            "snapshot",
            ("read_saved_credit_balance", "point_in_time_export"),
            (
                "Read the closing balance saved in a separate statement export.",
                "Fetch archived cents for one day without replaying transactions.",
            ),
            (STATEMENT, DAY),
        ),
        Tool(
            "verify",
            ("compare_credit_balances", "reconcile_ledger_snapshot"),
            (
                "Compare projected cents to exported cents; report projected minus export.",
                "Check agreement between replayed and saved balances.",
            ),
            (
                Parameter(("projected", "computed_cents")),
                Parameter(("snapshot", "archived_cents")),
            ),
        ),
    ),
    tasks=(
        Task(
            "balance_from_journal",
            (
                (
                    AS_OF,
                    READ,
                    Call("balance", postings="{journal.postings}", day="{day}"),
                    Assistant(
                        ("At close on day {day}, {result.cents}¢ was available.",)
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "incomplete_journal",
            (
                (
                    AS_OF,
                    READ,
                    Assistant(
                        (
                            "I can't compute the day {day} balance: {journal.issue}.",
                            "The journal is incomplete ({journal.issue}); I haven't inferred a balance.",
                        )
                    ),
                ),
            ),
            _cases(False),
        ),
        Task(
            "manual_replay",
            (
                (
                    User(
                        (
                            "End of day {day}, what is the balance for {postings}? Expire lots before same-day reversals.",
                            "Replay {postings} through day {day}. Expiry takes effect at the start of its day.",
                            "Given these lot postings, {postings}, what can I spend after day {day} closes?",
                        )
                    ),
                    Call("balance", postings="{postings}", day="{day}"),
                    Assistant(
                        (
                            "The replay leaves {result.cents}¢ spendable at the close of day {day}.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "next_expiry",
            (
                (
                    User(
                        (
                            "For {postings}, what unspent credit is next to expire as of the close of day {day}?",
                            "Using {postings}, give the earliest remaining deadline and the cents at risk after day {day}.",
                            "At day {day} close, when does the next lot expire and how much is left on it? Postings: {postings}.",
                        )
                    ),
                    Call("expiry", postings="{postings}", day="{day}"),
                    Assistant(("{result.next}.",)),
                ),
            ),
            _cases(True),
        ),
        Task(
            "archived_close",
            (
                (
                    User(
                        (
                            "Read the exported day {day} close for {statement}; don't replay the journal.",
                            "What's the saved snapshot for statement {statement}, day {day}?",
                            "For day {day} of {statement}, give the stored balance, not a recalculation.",
                        )
                    ),
                    Call("snapshot", statement="{statement}", day="{day}"),
                    Assistant(("The saved close for day {day} is {result.cents}¢.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "audit_close",
            (
                (
                    User(
                        (
                            "Does export {statement}, day {day}, agree with a replay of my postings: {postings}?",
                            "Reconcile the archived balance on {statement}, day {day}, against these entries: {postings}.",
                            "Check the saved day {day} close on {statement} using my journal extract {postings}.",
                        )
                    ),
                    Call(
                        "snapshot",
                        save_as="saved",
                        statement="{statement}",
                        day="{day}",
                    ),
                    Call(
                        "balance", save_as="replay", postings="{postings}", day="{day}"
                    ),
                    Call(
                        "verify", projected="{replay.cents}", snapshot="{saved.cents}"
                    ),
                    Assistant(
                        (
                            "Replay ({replay.cents}¢) {result.match} export ({saved.cents}¢); replay minus export is {result.delta}¢.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
    ),
)
SIMULATIONS = {
    "journal": (direct_case, _read),
    "balance": (direct_case, _balance),
    "expiry": (direct_case, _expiry),
    "snapshot": (direct_case, _snapshot),
    "verify": (direct_case, _verify),
}
