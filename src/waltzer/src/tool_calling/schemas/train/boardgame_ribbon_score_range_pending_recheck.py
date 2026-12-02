"""Classify ribbon eligibility while two judge readings are still live."""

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
    rng = Random(490401)
    rows = {}
    for ref in rng.sample(range(1000, 9999), 320):
        low = rng.randint(61, 84)
        high = low + rng.randint(1, 8)
        cutoff = rng.randint(64, 88)
        readings = (low, high) if rng.randrange(2) else (high, low)
        rows[f"F{ref}"] = (
            *readings,
            cutoff,
            rng.choice((low, high, high + 1, low - 1)),
        )
    return rows


ROWS = _fixtures()


def _readings(folio):
    a, b, _, _ = ROWS[folio]
    return {"table": a, "desk": b, "status": "recheck pending"}


def _rule(folio):
    return {"minimum": ROWS[folio][2], "boundary": "inclusive"}


def _notice(folio):
    return {"quoted": ROWS[folio][3], "status": "provisional"}


def _classify(table, desk, minimum):
    a, b = sorted((int(table), int(desk)))
    cutoff = int(minimum)
    if a >= cutoff:
        finding = "Both live readings qualify."
    elif b < cutoff:
        finding = "Neither live reading qualifies."
    else:
        finding = (
            "Only the higher reading qualifies; eligibility depends on the recheck."
        )
    return {"finding": finding}


def _audit(table, desk, quoted):
    if int(quoted) in (int(table), int(desk)):
        finding = "The notice quotes one live reading; it is not a final score."
    else:
        finding = "The notice quotes neither live reading; flag the discrepancy without picking a score."
    return {"finding": finding}


def _cases(rng, count):
    for folio in rng.sample(list(ROWS), count):
        yield {"folio": folio}


def _supplied(rng, count):
    for case in _cases(rng, count):
        table = rng.randint(61, 90)
        desk = table + rng.choice((-5, -3, -1, 1, 3, 5))
        yield dict(case, table=table, desk=desk, minimum=rng.randint(64, 88))


F = Parameter(("folio", "entry_ref"))
A = Parameter(("table", "floor_total"))
B = Parameter(("desk", "desk_total"))
M = Parameter(("minimum", "qualifying_floor"))
Q = Parameter(("quoted", "notice_total"))
READ = Call("readings", folio="{folio}", save_as="tally")
RULE = Call("rule", folio="{folio}", save_as="rule")
NOTICE = Call("notice", folio="{folio}", save_as="notice")
FINDING = Assistant(("{result.finding}",))

SCHEMA = Schema(
    id="boardgame_ribbon_score_range_pending_recheck",
    tools=(
        Tool(
            "readings",
            ("read_judge_pair", "lookup_live_readings"),
            ("Read unresolved totals.", "Get the two live judge readings."),
            (F,),
        ),
        Tool(
            "rule",
            ("read_ribbon_floor", "get_award_cutoff"),
            (
                "Read the inclusive ribbon minimum.",
                "Look up the qualifying score floor.",
            ),
            (F,),
        ),
        Tool(
            "notice",
            ("read_provisional_notice", "find_notice_total"),
            (
                "Get the provisional posted total.",
                "Read the score quoted in the notice.",
            ),
            (F,),
        ),
        Tool(
            "classify",
            ("classify_live_scores", "check_both_for_ribbon"),
            (
                "Test both readings at an inclusive minimum.",
                "Classify all, none or some as qualifying.",
            ),
            (A, B, M),
        ),
        Tool(
            "audit",
            ("audit_notice_quote", "compare_notice_to_readings"),
            (
                "Check a notice against both live readings.",
                "Flag a notice score absent from both readings.",
            ),
            (A, B, Q),
        ),
    ),
    tasks=(
        Task(
            "live_readings",
            (
                (
                    User(
                        (
                            "For {folio}, list the scores still under review. Don't lock one in.",
                            "What did the table and desk each record for {folio}? Leave the recheck open.",
                            "Show both live totals for {folio}; I haven't settled the dispute.",
                        )
                    ),
                    READ,
                    Assistant(
                        ("Table: {tally.table}; desk: {tally.desk}. Recheck pending.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "minimum",
            (
                (
                    User(
                        (
                            "What score is enough for a ribbon in {folio}? Include whether equality counts.",
                            "Look up the ribbon cutoff for the {folio} folio; I only need the rule.",
                            "For {folio}, give me the published minimum, not a judge total.",
                        )
                    ),
                    RULE,
                    Assistant(("The minimum is {rule.minimum}, inclusive.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "effect_of_recheck",
            (
                (
                    User(
                        (
                            "Could the pending recheck on {folio} change whether it qualifies? Use both readings and the rule.",
                            "For {folio}, tell me whether both, neither or only one reading clears its cutoff.",
                            "Check {folio}'s live scores against its ribbon minimum without settling the dispute.",
                        )
                    ),
                    READ,
                    RULE,
                    Call(
                        "classify",
                        table="{tally.table}",
                        desk="{tally.desk}",
                        minimum="{rule.minimum}",
                    ),
                    FINDING,
                ),
            ),
            _cases,
        ),
        Task(
            "notice_audit",
            (
                (
                    User(
                        (
                            "Is the score quoted in {folio}'s provisional notice supported by either judge reading?",
                            "Compare {folio}'s notice with the two live totals. Don't treat agreement as certification.",
                            "Read the posted figure for {folio}, then flag it if neither judge recorded it.",
                        )
                    ),
                    NOTICE,
                    READ,
                    Call(
                        "audit",
                        table="{tally.table}",
                        desk="{tally.desk}",
                        quoted="{notice.quoted}",
                    ),
                    FINDING,
                ),
            ),
            _cases,
        ),
        Task(
            "apply_supplied_rule",
            (
                (
                    User(
                        (
                            "For {folio} I'm using an inclusive {minimum} floor and live readings {table} (table), {desk} (desk). Classify both.",
                            "Table {table}, desk {desk}, minimum {minimum} including ties for {folio}. Would both, neither or only one qualify?",
                            "Use my figures for {folio}, not the filed ones: table {table}, desk {desk}, cutoff {minimum} inclusive. Is it conditional?",
                        )
                    ),
                    Call(
                        "classify", table="{table}", desk="{desk}", minimum="{minimum}"
                    ),
                    FINDING,
                ),
            ),
            _supplied,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("readings", _readings),
        ("rule", _rule),
        ("notice", _notice),
        ("classify", _classify),
        ("audit", _audit),
    )
}
