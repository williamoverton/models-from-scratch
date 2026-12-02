"""Keep usable sheets and spoilage reservations separate across eligible lots."""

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


_STOCK = ("silk-170", "uncoated-160", "matte-250", "kraft-220", "gloss-200")


def _eligible(stock, rows):
    """Select released lots of the specified stock in issue order."""
    return [
        (lot, free)
        for lot, material, state, free in rows
        if material == stock and state == "ready"
    ]


def _allocation(usable, spoil, eligible):
    """Fill usable sheets first, then spoilage, debiting each lot only once."""
    plan = []
    for lot, free in eligible:
        good = min(usable, free)
        waste = min(spoil, free - good)
        if good or waste:
            plan.append((lot, good, waste))
        usable -= good
        spoil -= waste
    return plan if not usable and not spoil else []


def _route(stock, usable, spoil, rows):
    """Distinguish a warehouse shortage from finishing ineligibility."""
    total = sum(row[3] for row in rows)
    eligible = _eligible(stock, rows)
    eligible_count = sum(count for _, count in eligible)
    if total < usable + spoil:
        return "short_total"
    if eligible_count < usable:
        return "short_eligible_usable"
    if eligible_count < usable + spoil:
        return "short_eligible_allowance"
    return (
        "reserve_multiple_lots"
        if len(_allocation(usable, spoil, eligible)) > 1
        else "reserve_one_lot"
    )


_BRANCHES = (
    "short_total",
    "short_eligible_usable",
    "short_eligible_allowance",
    "reserve_multiple_lots",
    "reserve_one_lot",
)


def _records():
    """Stratify independently drawn job requirements and warehouse observations."""
    rng = Random(39371)
    groups = {(route, matches): 100 for route in _BRANCHES for matches in (False, True)}
    while any(groups.values()):
        stock = rng.choice(_STOCK)
        usable, spoil = 25 * rng.randrange(10, 47), 5 * rng.randrange(5, 36)
        lots = rng.sample(range(0x10000, 0x100000), 3)
        alternate = tuple(material for material in _STOCK if material != stock)
        rows = tuple(
            (
                f"{lot:05X}",
                rng.choice((stock, stock, stock, *alternate)),
                rng.choice(("ready", "ready", "ready", "hold")),
                5 * rng.randrange(16, 113),
            )
            for lot in lots
        )
        route = _route(stock, usable, spoil, rows)
        if not any(groups[route, matches] for matches in (False, True)):
            continue
        booking = (25 * rng.randrange(10, 47), 5 * rng.randrange(5, 36))
        # The booking ledger records its own quantities, possibly for an older demand.
        booked_usable = rng.choice((usable, booking[0]))
        booked_spoil = rng.choice((spoil, booking[1]))
        booked = (booked_usable, booked_spoil)
        group = (route, booked == (usable, spoil))
        if groups[group]:
            groups[group] -= 1
            yield stock, usable, spoil, rows, booked, route


_rng_ids = Random(60814)
_JOBS = {
    f"{job:05X}": row
    for job, row in zip(
        _rng_ids.sample(range(0x10000, 0x100000), 200 * len(_BRANCHES)),
        _records(),
        strict=True,
    )
}


def _demand(job):
    """Read required stock and the two finishing quantities."""
    stock, usable, spoil, *_ = _JOBS[job]
    return {"stock": stock, "usable": usable, "spoilage": spoil}


def _inventory(job):
    """Read free counts and eligibility evidence, in issue order."""
    return {
        "lots": "; ".join(
            f"{lot} {stock} {state} {count}"
            for lot, stock, state, count in _JOBS[job][3]
        )
    }


def _encode(plan):
    """Render an issue-order manifest with two explicit counts per lot."""
    return "; ".join(f"{lot}:{good}+{waste}" for lot, good, waste in plan)


def _reserve(job, allocations):
    """Accept the atomic reservation only for an exact full allocation."""
    stock, usable, spoil, rows, *_ = _JOBS[job]
    expected = _allocation(usable, spoil, _eligible(stock, rows))
    return {
        "status": "reserved"
        if expected and allocations == _encode(expected)
        else "refused"
    }


def _booking(job):
    """Read separately recorded quantities on an existing booking."""
    good, waste = _JOBS[job][4]
    return {"usable": good, "spoilage": waste}


def _cases(rng, count, *, branch=None, booking_matches=None):
    """Sample distinct observed jobs without replacement."""
    eligible_jobs = []
    for job, (stock, usable, spoil, rows, booking, route) in _JOBS.items():
        if branch is not None and route != branch:
            continue
        matches = booking == (usable, spoil)
        if booking_matches is not None and matches != booking_matches:
            continue
        eligible = _eligible(stock, rows)
        eligible_jobs.append(
            {
                "job": job,
                "need": usable + spoil,
                "total": sum(row[3] for row in rows),
                "eligible_count": sum(free for _, free in eligible),
                "allocation": _encode(_allocation(usable, spoil, eligible)),
                "comparison": "match" if matches else "do not match",
            }
        )
    return rng.sample(eligible_jobs, count)


JOB = Parameter(("job", "finish_ticket"))
DEMAND = Call("demand", job="{job}", save_as="need_sheet")
INVENTORY = Call("inventory", job="{job}", save_as="stockroom")
BOOKING = Call("booking", job="{job}", save_as="booked")
RESERVE = User(
    (
        "Reserve sheets for {job} if the full usable count and spoilage allowance fit. Use ready lots of the ticketed stock in issue order, filling usable first. Keep the two counts separate and don't reserve a partial.",
        "For {job}, book both sheet counts or nothing. Take usable sheets first, then spoilage, in issue order from ready lots of the required stock. Record the allowance separately.",
        "Can {job} get a full finishing reservation? If so, reserve from ready matching lots in issue order, charging usable sheets before the separate spoilage count. No partial bookings.",
    )
)


def _reserve_trace(branch):
    """Compare the demand and physical availability before changing reservations."""
    steps = (RESERVE, DEMAND, INVENTORY)
    if branch == "short_total":
        return (
            *steps,
            Assistant(
                (
                    "Nothing reserved. Only {total} free sheets across all lots, short of the {need} needed including spoilage.",
                )
            ),
        )
    if branch == "short_eligible_usable":
        return (
            *steps,
            Assistant(
                (
                    "Nothing reserved. There are {total} free sheets, but only {eligible_count} are ready {need_sheet.stock}; that's short of even the {need_sheet.usable} usable sheets.",
                )
            ),
        )
    if branch == "short_eligible_allowance":
        return (
            *steps,
            Assistant(
                (
                    "Nothing reserved. The {eligible_count} ready {need_sheet.stock} sheets cover {need_sheet.usable} usable but not the full {need_sheet.spoilage} spoilage allowance. All lots together have {total} free.",
                )
            ),
        )
    return (
        *steps,
        Call("reserve", job="{job}", allocations="{allocation}"),
        Assistant(
            (
                "Reserved {need_sheet.usable} usable plus {need_sheet.spoilage} for spoilage. By lot (usable+spoilage): {allocation}.",
            )
        ),
    )


def _compare_trace():
    """Check both booked quantities against the separately maintained job ticket."""
    return (
        User(
            (
                "Do the counts already booked for {job} match the latest usable and spoilage requirements? Just check.",
                "Compare the existing booking for {job} with today's ticket quantities. Don't change either.",
                "Check both reserved sheet counts on {job} against the finishing ticket. Report any difference without touching the booking.",
            )
        ),
        BOOKING,
        DEMAND,
        Assistant(
            (
                "The counts {comparison}: booked {booked.usable} usable and {booked.spoilage} spoilage; ticket calls for {need_sheet.usable} usable and {need_sheet.spoilage} spoilage.",
            )
        ),
    )


SIMULATIONS = {
    "demand": (direct_case, _demand),
    "inventory": (direct_case, _inventory),
    "booking": (direct_case, _booking),
    "reserve": (direct_case, _reserve),
}

SCHEMA = Schema(
    id="print_finish_quantity_spoilage_reservation",
    offer_all_tools=True,
    tools=(
        Tool(
            "demand",
            ("read_finish_demand", "job_sheet_targets"),
            (
                "Read required stock, usable sheets and spoilage allowance.",
                "Read the ticket's separate usable and spoilage requirements.",
            ),
            (JOB,),
        ),
        Tool(
            "inventory",
            ("read_free_press_lots", "list_stockroom_balances"),
            (
                "List lot, stock, hold state and free sheets in issue order.",
                "Get free lot balances with material and readiness, oldest first.",
            ),
            (JOB,),
        ),
        Tool(
            "booking",
            ("read_sheet_booking", "reserved_finish_counts"),
            (
                "Read separately booked usable and spoilage sheet counts.",
                "Get the quantities already booked on this job.",
            ),
            (JOB,),
        ),
        Tool(
            "reserve",
            ("reserve_finishing_sheets", "book_lot_sheets"),
            (
                "Reserve atomically: lot:usable+spoilage entries separated by semicolons.",
                "Book all lot:usable+spoilage entries in issue order, semicolon-separated.",
            ),
            (JOB, Parameter(("allocations", "lot_manifest"))),
        ),
        Tool(
            "release",
            ("release_sheet_booking", "cancel_finish_reservation"),
            (
                "Return a job's booked sheets to available stock.",
                "Cancel an existing sheet reservation.",
            ),
            (JOB,),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_reserve_trace(branch),), partial(_cases, branch=branch))
            for branch in _BRANCHES
        ),
        Task(
            "read_sheet_demand",
            (
                (
                    User(
                        (
                            "How many usable and spoilage sheets does the ticket for {job} specify?",
                            "Read the required stock and sheet counts for {job}, not what was booked.",
                            "What's the finishing sheet demand for {job}? Don't reserve anything.",
                        )
                    ),
                    DEMAND,
                    Assistant(
                        (
                            "{need_sheet.stock}: {need_sheet.usable} usable sheets, {need_sheet.spoilage} for spoilage.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_free_lots",
            (
                (
                    User(
                        (
                            "Show me the stockroom's free sheet balances by lot for {job}.",
                            "For {job}, list the available press lots, their stock, and any holds. Don't book them.",
                            "Read the lot inventory for {job}, even lots on hold; no reservations.",
                        )
                    ),
                    INVENTORY,
                    Assistant(
                        (
                            "Lots in issue order (lot, stock, state, free sheets): {stockroom.lots}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            Task(name, (_compare_trace(),), partial(_cases, booking_matches=matches))
            for name, matches in (
                ("verify_booking_matches", True),
                ("verify_booking_differs", False),
            )
        ),
    ),
)
