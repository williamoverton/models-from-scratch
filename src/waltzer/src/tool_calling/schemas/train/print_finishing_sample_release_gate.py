"""Record finishing signoff only against the governing batch spec and physical sample."""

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


_READINGS = ("trim error", "fold error", "pull strength")
_UNITS = ("mm", "mm", "N")
_BRANCHES = (
    "passes_bench",
    "trim_out",
    "fold_out",
    "attachment_weak",
    "multiple_defects",
    "identity_mismatch",
)


def _failures(limits, readings):
    """Return indexes of checks that failed their applicable limits."""
    trim, fold, pull = readings
    return tuple(
        i
        for i, failed in enumerate(
            (abs(trim) > limits[0], abs(fold) > limits[1], pull < limits[2])
        )
        if failed
    )


def _route(identity_matches, failed):
    """Separate mismatched evidence from measured defects on the right batch."""
    if not identity_matches:
        return "identity_mismatch"
    if len(failed) > 1:
        return "multiple_defects"
    if failed:
        return ("trim_out", "fold_out", "attachment_weak")[failed[0]]
    return "passes_bench"


def _records():
    """Build independent tolerance and bench records with blind identifiers."""
    rng = Random(24707)
    quota = dict.fromkeys(_BRANCHES, 200)
    ids = iter(Random(73905).sample(range(0x10000, 0x100000), 5 * sum(quota.values())))
    while any(quota.values()):
        limits = (rng.randrange(1, 4), rng.randrange(1, 5), rng.randrange(9, 19))
        readings = (rng.randrange(-4, 5), rng.randrange(-5, 6), rng.randrange(7, 26))
        wrong_batch = not rng.randrange(9)
        wrong_spec = not rng.randrange(7)
        route = _route(not (wrong_batch or wrong_spec), _failures(limits, readings))
        if not quota[route]:
            continue
        quota[route] -= 1
        batch, sample, spec, other_batch, other_spec = (
            f"{next(ids):05X}" for _ in range(5)
        )
        bench = (
            other_batch if wrong_batch else batch,
            other_spec if wrong_spec else spec,
            readings,
        )
        production = rng.choice(
            (
                "awaiting dispatch authorization",
                "released by production",
                "on production hold",
            )
        )
        yield batch, (sample, spec, limits, bench, production)


_BATCHES = dict(_records())
_SAMPLES = {sample: bench for sample, _, _, bench, _ in _BATCHES.values()}


def _bench(sample):
    """Read the recorded identities and measured values of the actual sample."""
    batch, spec, (trim, fold, pull) = _SAMPLES[sample]
    return {
        "batch": batch,
        "spec": spec,
        "trim_mm": trim,
        "fold_mm": fold,
        "pull_n": pull,
    }


def _spec(batch):
    """Read the applicable spec and its three independent limits."""
    _, spec, (trim, fold, pull), _, _ = _BATCHES[batch]
    return {
        "spec": spec,
        "trim_abs_max_mm": trim,
        "fold_abs_max_mm": fold,
        "pull_min_n": pull,
    }


def _production(batch):
    """Look up the production desk's separate decision."""
    return {"status": _BATCHES[batch][4]}


def _signoff(batch, sample, spec):
    """Confirm a finishing entry only for matching, passing bench data."""
    _, active, limits, _, _ = _BATCHES[batch]
    inspected_batch, inspected_spec, readings = _SAMPLES[sample]
    if (
        (inspected_batch, inspected_spec) != (batch, spec)
        or spec != active
        or _failures(limits, readings)
    ):
        return {"status": "refused"}
    return {"status": "finishing signed off"}


def _cases(rng, count, *, branch=None):
    """Sample distinct batches from the requested evidence branch."""
    eligible = []
    for batch, (
        sample,
        spec,
        limits,
        (bench_batch, bench_spec, readings),
        _,
    ) in _BATCHES.items():
        failed = _failures(limits, readings)
        route = _route((bench_batch, bench_spec) == (batch, spec), failed)
        if branch is None or route == branch:
            details = "; ".join(
                f"{_READINGS[i]} {readings[i]} {_UNITS[i]} ({'minimum' if i == 2 else 'max absolute error'} {limits[i]} {_UNITS[i]})"
                for i in failed
            )
            eligible.append({"batch": batch, "sample": sample, "failures": details})
    return rng.sample(eligible, count)


BATCH = Parameter(("batch", "finishing_lot"))
SAMPLE = Parameter(("sample", "bench_sample"))
SPEC = Parameter(("spec", "spec_ref"))
BENCH = Call("bench", sample="{sample}", save_as="bench")
LIMITS = Call("spec", batch="{batch}", save_as="limits")
GATE = User(
    (
        "Check bench sample {sample} against the current finishing spec for batch {batch}. If it belongs to that exact batch and spec and all checks pass, log finishing signoff only.",
        "Can you sign off finishing batch {batch} using sample {sample}? Do it only if the bench record matches the batch and active spec and meets every limit. No production release.",
        "For {batch}, compare the measured trim, fold and attachment pull on {sample} with the batch spec. Record finishing approval only for an exact match that passes all three; leave production alone.",
    )
)


def _gate_trace(branch):
    """Follow the same evidence path before choosing whether to write."""
    steps = (GATE, BENCH, LIMITS)
    if branch == "identity_mismatch":
        return (
            *steps,
            Assistant(
                (
                    "No signoff. Sample {sample} was tested for batch {bench.batch}, spec {bench.spec}; the requested pair is {batch}, {limits.spec}.",
                )
            ),
        )
    if branch == "passes_bench":
        return (
            *steps,
            Call(
                "signoff",
                batch="{bench.batch}",
                sample="{sample}",
                spec="{limits.spec}",
            ),
            Assistant(
                (
                    "Batch {batch} passed trim, fold and pull on sample {sample} against {limits.spec}. Finishing is signed off; production release did not change.",
                )
            ),
        )
    return (
        *steps,
        Assistant(
            (
                "I left finishing unsigned for {batch}. Sample {sample} failed: {failures}.",
            )
        ),
    )


SIMULATIONS = {
    "bench": (direct_case, _bench),
    "spec": (direct_case, _spec),
    "production": (direct_case, _production),
    "signoff": (direct_case, _signoff),
}

SCHEMA = Schema(
    id="print_finishing_sample_release_gate",
    offer_all_tools=True,
    tools=(
        Tool(
            "bench",
            ("read_bench_sample", "sample_measurements"),
            (
                "Read physical measurements and tested batch/spec.",
                "Get trim, fold and pull readings for a sample.",
            ),
            (SAMPLE,),
        ),
        Tool(
            "spec",
            ("read_finishing_spec", "batch_tolerances"),
            (
                "Get the governing spec and limits for a finishing batch.",
                "Read batch trim, fold and pull tolerances.",
            ),
            (BATCH,),
        ),
        Tool(
            "production",
            ("read_production_release", "production_status"),
            (
                "Read production release, not finishing approval.",
                "Check the production desk's release status.",
            ),
            (BATCH,),
        ),
        Tool(
            "signoff",
            ("record_finishing_signoff", "approve_finishing_sample"),
            (
                "Record finishing-only approval for a batch, sample and spec.",
                "Sign off passing finishing work without releasing production.",
            ),
            (BATCH, SAMPLE, SPEC),
        ),
        Tool(
            "release",
            ("release_to_production", "authorize_production_release"),
            (
                "Set production release for a batch.",
                "Authorize the production run, not the finishing sample.",
            ),
            (BATCH,),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_gate_trace(branch),), partial(_cases, branch=branch))
            for branch in _BRANCHES
        ),
        Task(
            "read_observations",
            (
                (
                    User(
                        (
                            "What did the bench actually measure on sample {sample}?",
                            "Pull the physical trim, fold and attachment readings for {sample}.",
                            "I need the recorded sample measurements for {sample}, not the targets.",
                        )
                    ),
                    BENCH,
                    Assistant(
                        (
                            "Sample {sample} was tested for {bench.batch} / {bench.spec}: trim {bench.trim_mm} mm, fold {bench.fold_mm} mm, attachment pull {bench.pull_n} N.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_spec_limits",
            (
                (
                    User(
                        (
                            "What are the finishing tolerances on batch {batch}?",
                            "Find the current finishing spec for {batch} and give me its limits.",
                            "I need the required trim, fold and pull limits for {batch}, not measurements.",
                        )
                    ),
                    LIMITS,
                    Assistant(
                        (
                            "{limits.spec}: absolute trim error up to {limits.trim_abs_max_mm} mm, absolute fold error up to {limits.fold_abs_max_mm} mm, and pull at least {limits.pull_min_n} N.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_release_state",
            (
                (
                    User(
                        (
                            "Has batch {batch} been released by production? Don't change anything.",
                            "Check the production desk's release status for {batch}, not the sample signoff.",
                            "Where does {batch} stand for production release? I only need the status.",
                        )
                    ),
                    Call("production", batch="{batch}"),
                    Assistant(("Production status for {batch}: {result.status}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
