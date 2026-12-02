"""Keep a tailor's requested reduction separate from the fitting measurement."""

from decimal import Decimal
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


def _decimal(value):
    return format(value.normalize(), "f")


def _convert(amount, unit, copies):
    factor = {"in": Decimal("25.4"), "mm": Decimal(1)}[unit]
    return {"total_mm": _decimal(Decimal(amount) * factor * int(copies))}


def _records():
    rng = Random(6471)
    tags = rng.sample(range(10000, 99000), 112)
    drafts = rng.sample(range(100000, 999999), len(tags))
    for tag, draft in zip(tags, drafts, strict=True):
        scope = rng.choice(("per seam", "total"))
        unit = rng.choice(("in", "mm"))
        nominal = rng.choice(
            ("0.125", "0.25", "0.375", "0.5")
            if unit == "in"
            else ("4", "6.5", "8", "12")
        )
        seams = rng.choice(("2", "3", "4"))
        # Two records can depart from the same nominal fitting target independently.
        target = _convert(nominal, unit, seams if scope == "per seam" else "1")[
            "total_mm"
        ]
        pinned = _decimal(
            Decimal(target)
            + rng.choice((Decimal(0), Decimal(0), Decimal(2), Decimal(-1)))
        )
        increment = "0.125" if unit == "in" else "0.5"
        amount = _decimal(
            Decimal(nominal) + Decimal(rng.choice(("0", "0", "0", increment)))
        )
        if rng.randrange(4) == 0:
            seams = "unknown"
        yield (
            f"T{tag}",
            {"qty": amount, "unit": unit, "scope": scope, "draft": f"D{draft}"},
            {
                "seams": seams,
                "pinned_mm": pinned,
            },
            rng.choice(("basted", "pinned", "not yet marked")),
        )


_RECORDS = {
    job: (order, fitting, marking) for job, order, fitting, marking in _records()
}
_DRAFTS = {order["draft"]: job for job, (order, _, _) in _RECORDS.items()}


def _order(job):
    return _RECORDS[job][0]


def _fit(job):
    return _RECORDS[job][1]


def _marking(job):
    return {"state": _RECORDS[job][2]}


def _stage(draft, total_mm):
    job = _DRAFTS[draft]
    order, fit = _order(job), _fit(job)
    copies = fit["seams"] if order["scope"] == "per seam" else "1"
    if (
        copies == "unknown"
        or total_mm != fit["pinned_mm"]
        or total_mm != _convert(order["qty"], order["unit"], copies)["total_mm"]
    ):
        return {"status": "not drafted"}
    return {"status": "drafted", "ref": draft}


def _branch(order, fit):
    copies = fit["seams"] if order["scope"] == "per seam" else "1"
    if copies == "unknown":
        return "unknown"
    if _convert(order["qty"], order["unit"], copies)["total_mm"] != fit["pinned_mm"]:
        return "conflict-per" if order["scope"] == "per seam" else "conflict-total"
    return order["scope"]


def _cases(rng, count, *, branch=None):
    jobs = [
        job
        for job, (order, fit, _) in _RECORDS.items()
        if branch is None or _branch(order, fit) == branch
    ]
    for _ in range(count):
        job = rng.choice(jobs)
        order = _order(job)
        yield {
            "job": job,
            "qty": order["qty"],
            "unit": order["unit"],
            "copies": str(rng.randint(2, 5)),
        }


JOB = Parameter(("job", "ticket"))
ORDER = Call("order", job="{job}", save_as="order")
FIT = Call("fit", job="{job}", save_as="fit")
DRAFT = User(
    (
        "Draft the total reduction in mm for {job} if the fitting card agrees with the order. Don't cut anything.",
        "For {job}, put the combined reduction in the draft only if the pins match the requested amount; no cutting.",
        "Compare {job}'s work order and fitting before drafting the overall mm reduction. Leave it alone if they don't match.",
    )
)


def _draft_trace(branch):
    if branch == "unknown":
        return (
            DRAFT,
            ORDER,
            FIT,
            Assistant(
                (
                    "The order is per seam but the fitting card has no seam count. How many seams are being altered? I haven't drafted anything.",
                )
            ),
        )
    copies = "{fit.seams}" if branch in ("per seam", "conflict-per") else "1"
    calc = Call(
        "convert",
        amount="{order.qty}",
        unit="{order.unit}",
        copies=copies,
        save_as="calc",
    )
    if branch.startswith("conflict"):
        return (
            DRAFT,
            ORDER,
            FIT,
            calc,
            Assistant(
                (
                    "The order totals {calc.total_mm} mm but the pins show {fit.pinned_mm} mm. I left the draft unchanged; which should we use?",
                )
            ),
        )
    return (
        DRAFT,
        ORDER,
        FIT,
        calc,
        Call("stage", draft="{order.draft}", total_mm="{calc.total_mm}"),
        Assistant(
            (
                "Draft {result.ref}: {calc.total_mm} mm total, matching the fitting. Nothing was cut.",
            )
        ),
    )


SIMULATIONS = {
    "order": (direct_case, _order),
    "fit": (direct_case, _fit),
    "marking": (direct_case, _marking),
    "convert": (direct_case, _convert),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="tailor_alteration_measurement_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "order",
            ("read_order", "alteration_ticket"),
            (
                "Read requested amount and scope.",
                "Get the work-order measurement and draft reference.",
            ),
            (JOB,),
        ),
        Tool(
            "fit",
            ("look_up_fitting", "pin_card"),
            (
                "Read seam count and pinned total.",
                "Get the fitter's seam count and measured total.",
            ),
            (JOB,),
        ),
        Tool(
            "marking",
            ("read_marking", "cloth_status"),
            (
                "Read cloth marking progress.",
                "Check whether the cloth is marked or basted.",
            ),
            (JOB,),
        ),
        Tool(
            "convert",
            ("sum_mm", "measurement_total"),
            (
                "Convert in or mm times copies to exact mm.",
                "Get exact total mm for identical measurements.",
            ),
            (
                Parameter(("amount", "size")),
                Parameter(("unit", "source_unit")),
                Parameter(("copies", "multiplier")),
            ),
        ),
        Tool(
            "stage",
            ("draft_reduction", "stage_measurement"),
            (
                "Stage total mm against a draft ref; no cutting.",
                "Put a verified total in the local draft only.",
            ),
            (
                Parameter(("draft", "draft_ref")),
                Parameter(("total_mm", "overall_mm")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(
                f"draft_{branch.replace(' ', '_')}",
                (_draft_trace(branch),),
                partial(_cases, branch=branch),
            )
            for branch in (
                "total",
                "per seam",
                "unknown",
                "conflict-total",
                "conflict-per",
            )
        ),
        Task(
            "requested_scope",
            (
                (
                    User(
                        (
                            "What's written on {job}: reduction per seam or across the garment?",
                            "Read the requested reduction and its scope on {job}.",
                            "On order {job}, what amount did they ask for, and is that the total?",
                        )
                    ),
                    ORDER,
                    Assistant(
                        (
                            "The order specifies {order.qty} {order.unit}, {order.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "fitting_observation",
            (
                (
                    User(
                        (
                            "What do the fitter's pins and seam count show on {job}?",
                            "Check {job}'s fitting card for seam count and combined pinned reduction.",
                            "Tell me the measured total and recorded seam count for {job} from the fitting, not the order.",
                        )
                    ),
                    FIT,
                    Assistant(
                        (
                            "Pinned total: {fit.pinned_mm} mm; recorded seam count: {fit.seams}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_conversion",
            (
                (
                    User(
                        (
                            "For {job}, suppose we removed {qty} {unit} on each of {copies} seams. What's the exact total mm?",
                            "Calculate a what-if for {job}: {copies} reductions of {qty} {unit} each, in mm. Don't save it.",
                            "As an estimate for {job}, convert {qty} {unit} on each of {copies} seams to combined mm without rounding.",
                        )
                    ),
                    Call("convert", amount="{qty}", unit="{unit}", copies="{copies}"),
                    Assistant(("That is {result.total_mm} mm total.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cloth_progress",
            (
                (
                    User(
                        (
                            "Is the cloth for {job} pinned, basted or not yet marked?",
                            "Can you check {job}'s cloth-marking status?",
                            "I just need the marking progress on {job}, not the reduction measurements.",
                        )
                    ),
                    Call("marking", job="{job}"),
                    Assistant(("The cloth is {result.state}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
