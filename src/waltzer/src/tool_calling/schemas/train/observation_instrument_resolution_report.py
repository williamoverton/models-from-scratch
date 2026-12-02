"""Combine like physical readings at stated resolution, not inferred uncertainty."""

from decimal import Decimal, ROUND_HALF_UP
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


SCALE_MM = {"mm": Decimal(1), "cm": Decimal(10)}
TARGET = ("thickness", "coupon under test", "unloaded")


def _rounded(value, step):
    return (value / step).quantize(Decimal(1), rounding=ROUND_HALF_UP) * step


def _build_trials():
    rng = Random(77419)
    trials, bench = {}, {}
    for key, code in zip(
        rng.sample(range(100, 1000), 240), rng.sample(range(1000, 10000), 240)
    ):
        length = Decimal(rng.randrange(1500, 4200)) / 100
        coarse = rng.choice((Decimal("0.1"), Decimal("0.5"), Decimal("1")))
        fine = Decimal("0.1")
        a = _rounded(length + fine * rng.randint(-1, 1), fine)
        b = _rounded(length + coarse * rng.randint(-1, 1), coarse) / 10
        basis = rng.choice(
            (
                TARGET,
                ("width", TARGET[1], TARGET[2]),
                (TARGET[0], "spare coupon", TARGET[2]),
                (TARGET[0], TARGET[1], "clamped"),
            )
        )
        spread = (-1, 1) if basis == TARGET else (-6, 8)
        c = _rounded(length + fine * rng.randint(*spread), fine)
        ref = f"B{code}"
        trials[f"I{key}"] = (
            (
                ("A", a, "mm", fine, *TARGET),
                ("B", b, "cm", coarse / 10, *TARGET),
                ("C", c, "mm", fine, *basis),
            ),
            ref,
        )
        bench[ref] = length + Decimal(rng.choice((0, 0, -85, 125))) / 100
    return trials, bench


TRIALS, BENCH = _build_trials()


def _read(trial):
    return {
        "readings": "; ".join(
            f"{name} {value} {unit}" for name, value, unit, *_ in TRIALS[trial][0]
        )
    }


def _steps(trial):
    return {
        "steps": "; ".join(
            f"{name} {step} {unit}" for name, _, unit, step, *_ in TRIALS[trial][0]
        )
    }


def _compatibility(trial):
    rows, _ = TRIALS[trial]
    *_, quantity, specimen, condition = rows[-1]
    include_c = (quantity, specimen, condition) == TARGET
    return {
        "eligible": "A, B, C" if include_c else "A, B",
        "c_basis": f"{quantity}, {specimen}, {condition}",
    }


def _report(trial):
    rows, ref = TRIALS[trial]
    compatible = [
        (name, value * SCALE_MM[unit], step * SCALE_MM[unit])
        for name, value, unit, step, *basis in rows
        if tuple(basis) == TARGET
    ]
    increment = max(step for _, _, step in compatible).normalize()
    mean = sum(value for _, value, _ in compatible) / len(compatible)
    return {
        "mean_mm": str(_rounded(mean, increment)),
        "step_mm": str(increment),
        "used": ", ".join(name for name, _, _ in compatible),
        "bench_ref": ref,
    }


def _bench(ref, step):
    return {
        "basis": "same unloaded coupon thickness",
        "display_mm": str(_rounded(BENCH[ref], Decimal(step))),
    }


def _agrees(trial):
    report = _report(trial)
    return (
        report["mean_mm"]
        == _bench(report["bench_ref"], report["step_mm"])["display_mm"]
    )


def _cases(rng, count, agrees=None):
    choices = tuple(
        trial for trial in TRIALS if agrees is None or _agrees(trial) == agrees
    )
    for _ in range(count):
        yield {"trial": rng.choice(choices)}


TRIAL = Parameter(("trial", "observation_set"))
REPORT = Call("report", trial="{trial}", save_as="group")
COMPARE = (
    User(
        (
            "For {trial}, compare the compatible thickness mean to the independent bench measurement at the report increment.",
            "Does {trial}'s unloaded thickness rollup agree with the bench reading at the rollup's own resolution? Compare both.",
            "Check whether the rounded combined thickness for {trial} is backed up by the separate bench measurement at the same increment.",
        )
    ),
    REPORT,
    Call("bench", ref="{group.bench_ref}", step="{group.step_mm}", save_as="check"),
)

SCHEMA = Schema(
    id="observation_instrument_resolution_report",
    tools=(
        Tool(
            "read",
            ("original_instrument_values", "read_observations"),
            (
                "Read displayed values and native units.",
                "Get uncombined readings as recorded.",
            ),
            (TRIAL,),
        ),
        Tool(
            "steps",
            ("instrument_recorded_steps", "reading_resolution_specs"),
            (
                "Read native instrument increments, not uncertainties.",
                "Look up resolution steps and units by instrument.",
            ),
            (TRIAL,),
        ),
        Tool(
            "compatibility",
            ("audit_reading_basis", "thickness_pool_eligibility"),
            (
                "Read matching specimen, quantity and load conditions.",
                "Identify readings eligible for unloaded thickness.",
            ),
            (TRIAL,),
        ),
        Tool(
            "report",
            ("compatible_thickness_mean", "rounded_thickness_report"),
            (
                "Average compatible thickness readings at the coarsest step; return bench ref.",
                "Convert matching readings to mm and report the rounded mean and bench ref.",
            ),
            (TRIAL,),
        ),
        Tool(
            "bench",
            ("bench_thickness_at_step", "read_rounded_bench_value"),
            (
                "Round independent reference by ref to supplied mm step.",
                "Read independent bench thickness at the requested mm increment.",
            ),
            (
                Parameter(("ref", "bench_key")),
                Parameter(("step", "display_increment_mm")),
            ),
        ),
    ),
    tasks=(
        Task(
            "native_values",
            (
                (
                    User(
                        (
                            "Read the raw displays for {trial}, keeping each instrument's native units.",
                            "Show me the uncombined values for {trial}, not an overall mean.",
                            "What did each instrument actually display in {trial}? No conversions.",
                        )
                    ),
                    Call("read", trial="{trial}"),
                    Assistant(("Original readings: {result.readings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "native_resolution",
            (
                (
                    User(
                        (
                            "List instrument resolution steps for {trial}; I don't have uncertainty data.",
                            "What are the display increments and units for {trial}? Don't estimate error bars.",
                            "I want the specified smallest displayed steps for {trial}, not a precision model.",
                        )
                    ),
                    Call("steps", trial="{trial}"),
                    Assistant(
                        (
                            "Recorded increments: {result.steps}. These are resolution steps, not uncertainty estimates.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_eligibility",
            (
                (
                    User(
                        (
                            "Before changing the report for {trial}, check which readings measure the same unloaded thickness. Don't edit it.",
                            "Can these readings in {trial} be pooled for unloaded thickness? Audit the measurement conditions only.",
                            "Someone wants to add C in {trial}. Check whether it's comparable before we consider changing the report.",
                        )
                    ),
                    Call("compatibility", trial="{trial}"),
                    Assistant(
                        (
                            "Eligible: {result.eligible}. C records {result.c_basis}. No report change made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rounded_mean",
            (
                (
                    User(
                        (
                            "Give the compatible unloaded-thickness mean for {trial} in mm and state its reporting step.",
                            "Combine only comparable thickness readings in {trial}, at the coarsest justified resolution.",
                            "For {trial}, what is the rounded mean thickness of the compatible readings? No error bars.",
                        )
                    ),
                    REPORT,
                    Assistant(
                        (
                            "Using {group.used}, the mean thickness is {group.mean_mm} mm at a {group.step_mm} mm reporting step. No uncertainty estimate is implied.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bench_agrees",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "Both give {group.mean_mm} mm at the {group.step_mm} mm step. That is agreement at the reporting resolution, not an accuracy estimate.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "bench_differs",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "At a {group.step_mm} mm step the combined mean is {group.mean_mm} mm and the independent bench reading is {check.display_mm} mm. They don't agree.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read": (direct_case, _read),
    "steps": (direct_case, _steps),
    "compatibility": (direct_case, _compatibility),
    "report": (direct_case, _report),
    "bench": (direct_case, _bench),
}
