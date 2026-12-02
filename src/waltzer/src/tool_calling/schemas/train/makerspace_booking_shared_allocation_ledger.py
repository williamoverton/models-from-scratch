"""Reconcile hours in fictional shared allocation records."""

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

OUTCOMES = ("posted", "lag", "draft", "revision", "original", "unchanged")
RULE = "Drop the released span, replace the moved span, and count overlapping whole hours once. Ends are exclusive."


def _hours(kept, moved):
    return len(set(range(*kept)).union(range(*moved)))


def _fixtures():
    rng = Random(20951)
    size = 192 * len(OUTCOMES)
    ids = iter(rng.sample(range(0x10000), size))
    receipts = iter(rng.sample(range(0x10000), size))
    rows, pools = {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(192):
            key = f"A{next(ids):04X}"
            start = rng.randrange(7, 13)
            kept = (start, start + rng.randrange(2, 5))
            begin = start + rng.randrange(1, 6)
            moved = (begin, begin + rng.randrange(1, 5))
            previous = begin + rng.choice((-2, -1, 1, 2))
            old = (previous, previous + rng.randrange(1, 5))
            released = (kept[1] + 2, kept[1] + rng.randrange(3, 6))
            revision = rng.randrange(2, 14)
            total = _hours(kept, moved)
            posted = (
                total
                if outcome == "unchanged"
                else total + rng.choice((-2, -1, 1, 2, 3))
            )
            wrong_line = (
                rng.choice(("release", "move from")) if outcome == "original" else None
            )
            # The separate statement can still reflect the previous posting.
            overlap = max(0, min(kept[1], moved[1]) - max(kept[0], moved[0]))
            statement_hours = (
                posted
                if outcome not in ("posted", "unchanged")
                else (kept[1] - kept[0] + moved[1] - moved[0] - overlap)
            )
            rows[key] = {
                "ledger": {
                    "revision": revision,
                    "kept": kept,
                    "release line": released,
                    "move line": old,
                    "hours": posted,
                },
                "journal": {
                    "base revision": revision - (outcome == "revision"),
                    "signoff": "draft" if outcome == "draft" else "signed",
                    "release": (released[0], released[1] + 1)
                    if wrong_line == "release"
                    else released,
                    "move from": (old[0], old[1] + 1)
                    if wrong_line == "move from"
                    else old,
                    "move to": moved,
                },
                "statement": statement_hours,
                "receipt": f"{next(receipts):04X}",
            }
            pools[outcome].append(key)
    return rows, pools


ROWS, POOLS = _fixtures()


def _ledger(allocation):
    return ROWS[allocation]["ledger"]


def _journal(allocation):
    return ROWS[allocation]["journal"]


def _policy(allocation):
    return {"rule": RULE, "basis": "one shared allocation per hour"}


def _statement(allocation):
    return {"hours": ROWS[allocation]["statement"]}


def _post(allocation, hours):
    ledger, journal = _ledger(allocation), _journal(allocation)
    if (
        journal["signoff"] != "signed"
        or journal["base revision"] != ledger["revision"]
        or (journal["release"], journal["move from"])
        != (ledger["release line"], ledger["move line"])
    ):
        return {"status": "unsupported"}
    total = _hours(ledger["kept"], journal["move to"])
    if hours != str(total) or total == ledger["hours"]:
        return {"status": "not posted"}
    return {"receipt": ROWS[allocation]["receipt"]}


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for allocation in rng.sample(pool, count):
        ledger, journal = _ledger(allocation), _journal(allocation)
        yield {
            "allocation": allocation,
            "correct": _hours(ledger["kept"], journal["move to"]),
            "mismatch": "release"
            if journal["release"] != ledger["release line"]
            else "move-from",
        }


REQUEST = User(
    (
        "Reconcile {allocation}: post changed shared hours only from a signed journal on the same revision with matching original spans. Check the statement after posting.",
        "Fix the hour total for {allocation} only if the signed release and move match the ledger revision and original spans. Verify any posting against the statement.",
        "For {allocation}, use the signed, revision-matched journal only if both old spans match. Update a wrong hour total and confirm any update on the statement.",
    )
)
READ_LEDGER = Call("ledger", allocation="{allocation}", save_as="ledger")
READ_JOURNAL = Call("journal", allocation="{allocation}", save_as="journal")
READ_STATEMENT = Call("statement", allocation="{allocation}", save_as="statement")
FINDINGS = {
    "posted": "Posted {correct} hours ({posting.receipt}); the statement independently shows {statement.hours}.",
    "lag": "Posted {correct} hours ({posting.receipt}), but the statement shows {statement.hours}. The new total isn't verified.",
    "draft": "No posting: the journal is still a draft.",
    "revision": "No posting: the journal starts from revision {journal.base revision}, not ledger revision {ledger.revision}.",
    "original": "No posting: the journal's {mismatch} span doesn't match its original ledger line.",
    "unchanged": "The retained and replacement spans cover {correct} distinct hours, which already matches the ledger. Nothing posted.",
}


def _reconcile(outcome):
    steps = (REQUEST, READ_LEDGER, READ_JOURNAL)
    if outcome in ("posted", "lag"):
        steps += (
            Call(
                "post", allocation="{allocation}", hours="{correct}", save_as="posting"
            ),
            READ_STATEMENT,
        )
    return Task(
        outcome,
        ((*steps, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


ALLOCATION = Parameter(("allocation", "shared_ref"))
SCHEMA = Schema(
    "makerspace_booking_shared_allocation_ledger",
    (
        Tool(
            "ledger",
            ("read_shared_ledger", "allocation_balance"),
            (
                "Read posted hours, revision and original spans.",
                "Show the shared hour ledger and its source lines.",
            ),
            (ALLOCATION,),
        ),
        Tool(
            "journal",
            ("read_allocation_journal", "get_hour_changes"),
            (
                f"Read release and move evidence. {RULE}",
                "Read journal approval and base revision. Remove released spans; replace moved spans; count the union of half-open hourly spans.",
            ),
            (ALLOCATION,),
        ),
        Tool(
            "post",
            ("post_shared_hours", "record_hour_total"),
            (
                "Record a corrected shared-hour total.",
                "Post an evidenced change to allocation hours.",
            ),
            (ALLOCATION, Parameter(("hours", "hour_total"))),
        ),
        Tool(
            "statement",
            ("read_hour_statement", "get_statement_balance"),
            (
                "Read the independently exported shared hours.",
                "Show the statement's recorded allocation total.",
            ),
            (ALLOCATION,),
        ),
        Tool(
            "policy",
            ("read_shared_hour_rule", "allocation_counting_rule"),
            (
                "Read shared-span accounting policy.",
                "Look up the rule for overlapping allocation spans.",
            ),
            (ALLOCATION,),
        ),
    ),
    (
        *(_reconcile(outcome) for outcome in OUTCOMES),
        _lookup(
            "ledger",
            (
                "How many hours are posted in the ledger for {allocation}?",
                "What total is on {allocation}'s ledger, before any corrections?",
                "Read the ledger balance for {allocation} without changing it.",
            ),
            READ_LEDGER,
            "The ledger shows {ledger.hours} hours at revision {ledger.revision}.",
        ),
        _lookup(
            "journal",
            (
                "Was the journal for {allocation} signed?",
                "Check whether the hour changes for {allocation} have journal signoff.",
                "Is the {allocation} change journal signed or still a draft?",
            ),
            READ_JOURNAL,
            "The journal is {journal.signoff}.",
        ),
        _lookup(
            "statement",
            (
                "What hour total does the statement show for {allocation}?",
                "Just pull the exported statement balance for {allocation}.",
                "Read {allocation}'s independent hour statement, not the ledger.",
            ),
            READ_STATEMENT,
            "The statement shows {statement.hours} hours.",
        ),
        _lookup(
            "policy",
            (
                "What's the overlap counting rule for {allocation}?",
                "Tell me how shared spans are counted for {allocation}. Don't post anything.",
                "Which counting rule applies to the hours in {allocation}?",
            ),
            Call("policy", allocation="{allocation}"),
            "{result.rule}",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "ledger": (direct_case, _ledger),
    "journal": (direct_case, _journal),
    "post": (direct_case, _post),
    "statement": (direct_case, _statement),
    "policy": (direct_case, _policy),
}
