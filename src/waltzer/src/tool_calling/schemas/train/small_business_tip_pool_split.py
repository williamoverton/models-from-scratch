"""Allocate integer cents by weight without posting payroll."""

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


def _weight_text(entries):
    return ",".join(f"{staff}:{weight}" for staff, weight in entries)


def _records():
    rng = Random(5383)
    for tag in rng.sample(range(10000, 99000), 112):
        base = rng.randint(1575, 29750)
        ledger = base + rng.choice((0, 0, 0, -1, 1))
        counted = base + rng.choice((0, 0, 0, -5, 5)) if rng.randrange(4) else None
        staff = rng.sample(tuple("BCDFGHJKMNRSTW"), 3)
        weights = rng.choice(((1, 1, 1), (2, 1, 1), (3, 5, 2), (4, 2, 3), (3, 3, 2)))
        entries = list(zip(staff, weights, strict=True))
        if rng.randrange(4) == 0:
            index = rng.randrange(len(entries))
            entries[index] = (entries[index][0], "?")
        yield f"TP{tag}", (ledger, tuple(entries), counted)


_RECORDS = dict(_records())


def _ledger(pool):
    return {"cents": _RECORDS[pool][0]}


def _weights(pool):
    return {"entries": _weight_text(_RECORDS[pool][1])}


def _count(pool):
    counted = _RECORDS[pool][2]
    return {"cents": counted if counted is not None else "unfiled"}


def _split(cents, weights):
    entries = [entry.split(":") for entry in weights.split(",")]
    total_weight = sum(int(weight) for _, weight in entries)
    ranked = []
    remaining = int(cents)
    for staff, weight in entries:
        share, remainder = divmod(int(cents) * int(weight), total_weight)
        remaining -= share
        ranked.append((-remainder, staff, share))
    split = sorted(
        (staff, share + (index < remaining))
        for index, (_, staff, share) in enumerate(sorted(ranked))
    )
    return {"cents_by_staff": _weight_text(split)}


def _stage(pool, cents_by_staff):
    ledger, weights, counted = _RECORDS[pool]
    if counted != ledger or any(weight == "?" for _, weight in weights):
        return {"status": "not drafted"}
    if cents_by_staff != _split(str(ledger), _weight_text(weights))["cents_by_staff"]:
        return {"status": "not drafted"}
    return {"status": "drafted", "ref": f"{pool}-draft"}


def _branch(row):
    ledger, weights, counted = row
    if any(weight == "?" for _, weight in weights):
        return "missing_weight"
    if counted is None:
        return "unfiled_count"
    return "balanced" if counted == ledger else "count_conflict"


def _cases(rng, count, *, branch=None):
    pools = [
        pool
        for pool, row in _RECORDS.items()
        if branch is None or _branch(row) == branch
    ]
    for _ in range(count):
        pool = rng.choice(pools)
        staff = [staff for staff, _ in _RECORDS[pool][1]]
        weights = rng.choice(((1, 1, 1), (2, 1, 1), (4, 3, 5)))
        yield {
            "pool": pool,
            "cents": str(rng.randint(1001, 18000)),
            "weights": _weight_text(zip(staff, weights, strict=True)),
        }


POOL = Parameter(("pool", "pool_ref"))
LEDGER = Call("ledger", pool="{pool}", save_as="ledger")
WEIGHTS = Call("weights", pool="{pool}", save_as="crew")
COUNT = Call("count", pool="{pool}", save_as="counted")
REVIEW = User(
    (
        "Draft the weighted split for {pool} only with complete weights and a matching count. Give leftover cents by largest remainder, ties by ascending staff code. No payroll.",
        "Check the count, ledger and weights for {pool} before staging a worksheet. Use largest remainders with alphabetical staff-code ties. Provisional only if incomplete.",
        "For {pool}, prepare a local split draft if cash count matches the ledger and all weights are filed. Award extra cents by largest remainder, ties to lower staff codes.",
    )
)


def _review_trace(branch):
    if branch == "missing_weight":
        return (
            REVIEW,
            WEIGHTS,
            Assistant(
                (
                    "Weights {crew.entries} are incomplete (? means missing). The pool is provisional; please supply the missing weight before I calculate or draft a split.",
                )
            ),
        )
    evidence = (REVIEW, WEIGHTS, LEDGER, COUNT)
    if branch == "count_conflict":
        return (
            *evidence,
            Assistant(
                (
                    "Ledger: {ledger.cents} cents; independent count: {counted.cents} cents. Please reconcile them. I didn't draft a split.",
                )
            ),
        )
    calculate = Call(
        "split", cents="{ledger.cents}", weights="{crew.entries}", save_as="split"
    )
    if branch == "unfiled_count":
        return (
            *evidence,
            calculate,
            Assistant(
                (
                    "Provisional split in cents: {split.cents_by_staff}. The count is unfiled, so I didn't draft or post it.",
                )
            ),
        )
    return (
        *evidence,
        calculate,
        Call("stage", pool="{pool}", cents_by_staff="{split.cents_by_staff}"),
        Assistant(
            (
                "The count matches. Draft {result.ref}: {split.cents_by_staff} in cents. No payroll was posted.",
            )
        ),
    )


SIMULATIONS = {
    "ledger": (direct_case, _ledger),
    "weights": (direct_case, _weights),
    "count": (direct_case, _count),
    "split": (direct_case, _split),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="small_business_tip_pool_split",
    offer_all_tools=True,
    tools=(
        Tool(
            "ledger",
            ("read_tip_ledger", "booked_tip_total"),
            (
                "Read the pool's ledger cents.",
                "Get booked cents, not the cash recount.",
            ),
            (POOL,),
        ),
        Tool(
            "weights",
            ("read_pool_weights", "shift_weight_sheet"),
            (
                "Read staff:weight entries; ? is missing.",
                "Get individual staff weights and any gaps.",
            ),
            (POOL,),
        ),
        Tool(
            "count",
            ("read_closeout_count", "cash_recount"),
            (
                "Read the independent count in cents.",
                "Get recount cents or unfiled status.",
            ),
            (POOL,),
        ),
        Tool(
            "split",
            ("allocate_tip_cents", "weighted_cent_split"),
            (
                "Split cents by staff:weight; largest remainders, ties by ascending staff code.",
                "Compute weighted integer cents, largest remainder first, staff-code A–Z ties.",
            ),
            (
                Parameter(("cents", "pool_cents")),
                Parameter(("weights", "staff_weights")),
            ),
        ),
        Tool(
            "stage",
            ("draft_tip_worksheet", "stage_split_sheet"),
            (
                "Stage local staff:cents draft, never payroll.",
                "Save verified cents to the pool worksheet draft only.",
            ),
            (
                POOL,
                Parameter(("cents_by_staff", "allocation_cents")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review_trace(branch),), partial(_cases, branch=branch))
            for branch in (
                "balanced",
                "count_conflict",
                "unfiled_count",
                "missing_weight",
            )
        ),
        Task(
            "booked_cents",
            (
                (
                    User(
                        (
                            "What's the ledger amount in cents for {pool}?",
                            "Read the booked tip total on {pool}, not the till recount.",
                            "For {pool}, how many cents were entered in the tip ledger?",
                        )
                    ),
                    LEDGER,
                    Assistant(("The ledger for {pool} shows {ledger.cents} cents.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_weights",
            (
                (
                    User(
                        (
                            "Read the staff weights on {pool}, including blanks.",
                            "What does the shift weight sheet say for {pool}?",
                            "For {pool}, pull each person's recorded weight; don't calculate payouts.",
                        )
                    ),
                    WEIGHTS,
                    Assistant(("Recorded weights: {crew.entries} (? means missing).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_closeout",
            (
                (
                    User(
                        (
                            "What's the independent cash count for {pool}?",
                            "Read {pool}'s closeout recount in cents, not the ledger.",
                            "Check whether the recount is filed for {pool} and show its amount if so.",
                        )
                    ),
                    COUNT,
                    Assistant(("Independent count (cents): {counted.cents}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "calculate_what_if",
            (
                (
                    User(
                        (
                            "For {pool}, calculate a what-if split of {cents} cents with weights {weights}. Largest remainder, ties by ascending staff code. Don't save it.",
                            "What would each person get from {cents} cents for {pool} with {weights}? Use largest remainder and break ties alphabetically by code.",
                            "Split {cents} cents hypothetically for {pool}, staff weights {weights}. Award extra cents by remainder, then lowest staff code first.",
                        )
                    ),
                    Call("split", cents="{cents}", weights="{weights}"),
                    Assistant(
                        (
                            "What-if split in cents: {result.cents_by_staff}. Nothing was drafted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
