"""Reconcile unclassified insert groups with witnessed intake and a partial recount."""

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

TYPES = ("maps", "riddles", "sketches", "notes", "puzzles")


def _lots():
    rng = Random(388921)
    ids = iter(rng.sample(range(10000, 99999), 2400))
    for _ in range(800):
        lot, recount, scan = (str(next(ids)) for _ in range(3))
        a, b = rng.sample(TYPES, 2)
        seen_a, seen_b = rng.randint(1, 9), rng.randint(1, 9)
        only_a, only_b = rng.randint(1, 5), rng.randint(1, 5)
        mode = rng.choice(
            ("bounded", "split", "fixed", "sum_conflict", "split_conflict")
        )
        left, right = (
            (0, 0) if mode == "fixed" else (rng.randint(1, 5), rng.randint(1, 5))
        )
        rest = only_a + only_b + left + right
        total = seen_a + seen_b + rest
        witness_a = witness_b = "?"
        if mode in ("split", "split_conflict"):
            # The original witnessed split can disagree with the later independently tagged groups.
            share = rng.randint(0, left + right) if mode == "split" else -1
            witness_a = seen_a + only_a + share
            witness_b = total - witness_a
        groups = f"A{only_a} B{only_b}" + (f" ?{left} ?{right}" if left else "")
        if mode == "sum_conflict":
            total += rng.choice((-2, -1, 1, 2))
        yield (
            lot,
            (
                f"{a}/{b}",
                f"{total}/{witness_a}/{witness_b}",
                recount,
                f"{seen_a}/{seen_b}",
                scan,
                groups,
            ),
        )


LOTS = dict(_lots())
RECOUNTS = {row[2]: (row[3], row[4]) for row in LOTS.values()}
SCANS = {row[4]: row[5] for row in LOTS.values()}


def _intake(lot):
    types, witness, recount, *_ = LOTS[lot]
    return {"types_A_B": types, "total_A_B": witness, "recount": recount}


def _recount(recount):
    seen, scan = RECOUNTS[recount]
    return {"seen_A_B": seen, "scan": scan}


def _groups(scan):
    return {
        "groups": SCANS[scan],
        "legend": "A/B fixes an entire group; ? allows either type per piece.",
    }


def _assess(witness, seen, groups):
    total, a, b = witness.split("/")
    seen_a, seen_b = map(int, seen.split("/"))
    observed = {"A": 0, "B": 0, "?": 0}
    for group in groups.split():
        observed[group[0]] += int(group[1:])
    remainder = int(total) - seen_a - seen_b
    if remainder != sum(observed.values()):
        return {
            "state": "conflict",
            "finding": f"Intake minus identified implies {remainder}; groups contain {sum(observed.values())}",
        }
    # Each ? piece is independently eligible for either type, so every integer in this interval is feasible.
    lower, upper = observed["A"], remainder - observed["B"]
    pins = {
        pin
        for pin in (
            int(a) - seen_a if a != "?" else None,
            remainder - (int(b) - seen_b) if b != "?" else None,
        )
        if pin is not None
    }
    if pins:
        pin = min(pins)
        if len(pins) != 1 or not lower <= pin <= upper:
            return {
                "state": "conflict",
                "finding": "Witnessed split cannot fit the identified pieces and group tags",
            }
        lower = upper = pin
    if lower == upper:
        return {"state": "exact", "amounts_A_B": f"{lower}/{remainder - lower}"}
    return {
        "state": "bounded",
        "A": f"{lower}–{upper}",
        "B": f"{remainder - upper}–{remainder - lower}",
        "total": remainder,
    }


def _post(lot, amounts):
    _, witness, _, seen, _, groups = LOTS[lot]
    result = _assess(witness, seen, groups)
    if result.get("amounts_A_B") != amounts:
        return {"entry": "No exact balance posted"}
    return {"entry": "Exact balance posted"}


def _cases(rng, count, state=None):
    refs = [
        lot
        for lot, (_, witness, _, seen, _, groups) in LOTS.items()
        if state is None or _assess(witness, seen, groups)["state"] == state
    ]
    for lot in rng.choices(refs, k=count):
        _, witness, recount, seen, scan, groups = LOTS[lot]
        yield {
            "lot": lot,
            "recount": recount,
            "scan": scan,
            "witness": witness,
            "seen": seen,
            "groups": groups,
        }


POST = User(
    (
        "Reconcile the unclassified inserts in lot {lot}. Post the by-type remainder only if it is exact; otherwise tell me what the evidence supports.",
        "For {lot}, account for the unresolved groups. Save a balance only if both type counts are known exactly.",
        "Check the remaining counts for lot {lot}: file a by-type balance if certain, report bounds or inconsistent evidence otherwise.",
    )
)
INTAKE = Call("intake", save_as="start", lot="{lot}")
RECOUNT = Call("recount", save_as="count", recount="{start.recount}")
GROUPS = Call("groups", save_as="unresolved", scan="{count.scan}")
ASSESS = Call(
    "assess",
    save_as="balance",
    witness="{start.total_A_B}",
    seen="{count.seen_A_B}",
    groups="{unresolved.groups}",
)
LOT = Parameter(("lot", "lot_ref"))

SCHEMA = Schema(
    id="penpal_insert_partial_recount_remainder_bounds",
    offer_all_tools=True,
    tools=(
        Tool(
            "intake",
            ("read_witnessed_intake", "get_original_insert_totals"),
            (
                "Read intake totals (total/A/B, ? if unknown) and the linked recount.",
                "Get the witnessed total, any by-type split, and the recount reference.",
            ),
            (LOT,),
        ),
        Tool(
            "recount",
            ("read_partial_recount", "get_classified_insert_counts"),
            (
                "Read classified A/B counts and the unresolved scan reference.",
                "Get pieces identified so far and the linked group scan.",
            ),
            (Parameter(("recount", "recount_ref")),),
        ),
        Tool(
            "groups",
            ("read_unresolved_groups", "scan_unclassified_notes"),
            (
                "Read group sizes; ? allows either type per piece.",
                "Get group sizes; ? groups can mix types.",
            ),
            (Parameter(("scan", "scan_ref")),),
        ),
        Tool(
            "assess",
            ("bound_insert_remainder", "reconcile_recount_evidence"),
            (
                "Find exact counts, bounds or conflict from total/A/B, seen A/B, and observed groups.",
                "Reconcile intake and partial counts with the observed group tags and sizes.",
            ),
            (
                Parameter(("witness", "intake_total_split")),
                Parameter(("seen", "identified_split")),
                Parameter(("groups", "tagged_groups")),
            ),
        ),
        Tool(
            "post",
            ("post_exact_remainder", "record_insert_balance"),
            (
                "Post the exact A/B remainder for a lot when supported.",
                "Record a reconciled by-type balance; exact counts only.",
            ),
            (LOT, Parameter(("amounts", "remainder_A_B"))),
        ),
    ),
    tasks=(
        Task(
            "post_exact",
            (
                (
                    POST,
                    INTAKE,
                    RECOUNT,
                    GROUPS,
                    ASSESS,
                    Call("post", lot="{lot}", amounts="{balance.amounts_A_B}"),
                    Assistant(
                        (
                            "{result.entry}. {start.types_A_B}: {balance.amounts_A_B} remain.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "exact"),
        ),
        Task(
            "report_bounds",
            (
                (
                    POST,
                    INTAKE,
                    RECOUNT,
                    GROUPS,
                    ASSESS,
                    Assistant(
                        (
                            "A/B = {start.types_A_B}. A can be {balance.A}, B {balance.B}, with {balance.total} combined. I did not post a balance.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "bounded"),
        ),
        Task(
            "report_contradiction",
            (
                (
                    POST,
                    INTAKE,
                    RECOUNT,
                    GROUPS,
                    ASSESS,
                    Assistant(("{balance.finding}. No balance posted.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "conflict"),
        ),
        Task(
            "read_witnessed_intake",
            (
                (
                    User(
                        (
                            "What was actually witnessed at intake for lot {lot}?",
                            "Give me the original witnessed totals for {lot}, not a recount estimate.",
                            "Look up lot {lot}'s witnessed intake and tell me whether it includes a type split.",
                        )
                    ),
                    Call("intake", lot="{lot}"),
                    Assistant(
                        (
                            "A/B = {result.types_A_B}. Total/A/B: {result.total_A_B}; '?' means not witnessed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_identified_counts",
            (
                (
                    User(
                        (
                            "What has been identified so far on recount {recount}?",
                            "Give me only the sorted counts, from recount sheet {recount}.",
                            "How many A and B pieces are already classified per {recount}?",
                        )
                    ),
                    Call("recount", recount="{recount}"),
                    Assistant(("Identified A/B: {result.seen_A_B}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_unresolved_scan",
            (
                (
                    User(
                        (
                            "Give me the sizes and tags of unresolved groups on scan {scan}.",
                            "What group counts did scan {scan} record?",
                            "Read the unsorted group observations from {scan}, without filing a balance.",
                        )
                    ),
                    Call("groups", scan="{scan}"),
                    Assistant(("Observed groups: {result.groups}. {result.legend}",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "recount": (direct_case, _recount),
    "groups": (direct_case, _groups),
    "assess": (direct_case, _assess),
    "post": (direct_case, _post),
}
