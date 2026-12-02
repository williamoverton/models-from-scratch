"""Compute spine-width intervals in integer micrometres against inclusive tolerances."""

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
    rng = Random(420709)
    jobs, calipers, proofs = {}, {}, {}
    caliper_ids = iter(rng.sample(range(10000, 99999), 768))
    proof_ids = iter(rng.sample(range(10000, 99999), 768))
    for number in rng.sample(range(10000, 99999), 768):
        caliper, proof = f"K{next(caliper_ids)}", f"B{next(proof_ids)}"
        leaves = rng.randrange(48, 161, 4)
        thickness, error = rng.randint(75, 140), rng.randint(1, 6)
        lining, swell = rng.randrange(100, 301, 25), rng.randrange(0, 501, 25)
        mid = leaves * thickness + lining + swell
        radius = leaves * error
        low, high = mid - radius, mid + radius
        margin = rng.randint(20, 250)
        tolerance = rng.choice(
            (
                (low, high),
                (low - margin, high + margin),
                (low + margin // 4, high),
                (high + margin, high + 2 * margin),
                (low - 2 * margin, low - margin),
                (high, high + margin),
                (low - margin, low),
                (low, high + margin),
            )
        )
        stock = f"{thickness}±{error}"
        aids = f"{lining}+{swell}"
        window = f"{tolerance[0]}..{tolerance[1]}"
        absent = rng.randrange(12)
        if absent == 0:
            stock = f"{thickness}±?"
        elif absent == 1:
            aids = f"{lining}+?"
        elif absent == 2:
            window = "?"
        elif absent == 3:
            leaves = "?"
        jobs[f"S{number}"] = (str(leaves), aids, window, caliper, proof)
        calipers[caliper] = stock
        offset = rng.choice(
            (
                -radius - margin,
                -radius,
                -radius // 2,
                0,
                radius // 2,
                radius,
                radius + margin,
            )
        )
        proofs[proof] = str(mid + offset) if rng.randrange(12) else "?"
    return jobs, calipers, proofs


JOBS, CALIPERS, PROOFS = _fixtures()


def _job(job):
    leaves, allowances, tolerance, caliper, proof = JOBS[job]
    return {
        "leaves": leaves,
        "allowances": allowances,
        "tolerance": tolerance,
        "caliper": caliper,
        "proof": proof,
    }


def _caliper(caliper):
    return {"per_leaf": CALIPERS[caliper]}


def _interval(leaves, per_leaf, allowances, tolerance):
    thickness, _, error = per_leaf.partition("±")
    missing = [
        name
        for name, value in (
            ("leaf count", leaves),
            ("per-leaf thickness", thickness),
            ("allowance evidence", allowances),
        )
        if "?" in value
    ]
    if missing:
        return {
            "nominal": "?",
            "finding": f"No nominal interval or tolerance classification: missing {' and '.join(missing)}.",
        }
    midpoint = int(leaves) * int(thickness) + sum(map(int, allowances.split("+")))
    if error == "?":
        finding = f"Midpoint {midpoint} µm; interval endpoints unresolved without caliper uncertainty."
        if tolerance != "?":
            minimum, maximum = map(int, tolerance.split(".."))
            if not minimum <= midpoint <= maximum:
                finding += (
                    " The midpoint is outside tolerance, so full fit is ruled out."
                )
                return {"nominal": "?", "finding": finding}
        finding += " Full fit cannot be determined."
        return {"nominal": "?", "finding": finding}
    radius = int(leaves) * int(error)
    low, high = midpoint - radius, midpoint + radius
    nominal = f"{low}..{high}"
    if tolerance == "?":
        relation = "Tolerance relation unresolved: the tolerance is missing."
    else:
        minimum, maximum = map(int, tolerance.split(".."))
        if minimum <= low <= high <= maximum:
            if (low, high) == (minimum, maximum):
                relation = "Fully in tolerance; both inclusive limits are met exactly."
            elif low == minimum or high == maximum:
                relation = (
                    "Fully in tolerance, with one endpoint on an inclusive limit."
                )
            else:
                relation = "Fully inside tolerance."
        elif high < minimum or low > maximum:
            relation = f"Entirely {'below' if high < minimum else 'above'} tolerance."
        elif high == minimum or low == maximum:
            relation = (
                "Touches tolerance at one inclusive limit only; not fully in tolerance."
            )
        else:
            relation = "Partly overlaps tolerance; not fully in tolerance."
    return {"nominal": nominal, "finding": f"Nominal {nominal} µm. {relation}"}


def _proof(proof):
    return {"measured": PROOFS[proof]}


def _verify(nominal, measured):
    if nominal == "?" or measured == "?":
        absent = "nominal interval" if nominal == "?" else "proof width"
        if nominal == measured == "?":
            absent = "nominal interval and proof width"
        return {"finding": f"Cannot compare: missing {absent}."}
    low, high = map(int, nominal.split(".."))
    measured = int(measured)
    if low <= measured <= high:
        relation = "on the boundary of" if measured in (low, high) else "within"
    else:
        relation = "below" if measured < low else "above"
    return {
        "finding": f"The independently measured {measured} µm is {relation} nominal {nominal} µm."
    }


def _cases(rng, count):
    for job in rng.sample(tuple(JOBS), count):
        leaves, allowances, tolerance, caliper, proof = JOBS[job]
        yield {
            "job": job,
            "leaves": leaves,
            "allowances": allowances,
            "tolerance": tolerance,
            "caliper": caliper,
            "proof": proof,
            "per_leaf": CALIPERS[caliper],
        }


def _task(id, prompts, *steps):
    return Task(id, ((User(prompts), *steps),), _cases)


JOB = Parameter(("job", "cover_spec"))
CALIPER = Parameter(("caliper", "stock_card"))
WIDTH = Call(
    "interval",
    leaves="{spec.leaves}",
    per_leaf="{stock.per_leaf}",
    allowances="{spec.allowances}",
    tolerance="{spec.tolerance}",
    save_as="width",
)
SPEC = Call("job", job="{job}", save_as="spec")
STOCK = Call("caliper", caliper="{spec.caliper}", save_as="stock")
SCHEMA = Schema(
    "bookbinding_cover_spine_width_tolerance",
    (
        Tool(
            "job",
            ("read_spine_spec", "cover_job_width_data"),
            (
                "Get leaf count, allowances, tolerance and linked records.",
                "Read spine inputs and the referenced caliper and proof cards.",
            ),
            (JOB,),
        ),
        Tool(
            "caliper",
            ("read_leaf_caliper", "stock_thickness_card"),
            (
                "Get thickness ± uncertainty per leaf in µm.",
                "Read the measured per-leaf caliper and its uncertainty.",
            ),
            (CALIPER,),
        ),
        Tool(
            "interval",
            ("compute_spine_interval", "spine_tolerance_relation"),
            (
                "Compute inclusive fit in µm: leaves × (caliper±error) + lining+swell; tolerance low..high, ? unknown.",
                "Classify the full spine interval vs inclusive bounds. Use µm, per-leaf value±error, lining+swell, low..high or ?.",
            ),
            (
                Parameter(("leaves", "leaf_count")),
                Parameter(("per_leaf", "caliper_with_error")),
                Parameter(("allowances", "lining_plus_swell")),
                Parameter(("tolerance", "inclusive_window")),
            ),
        ),
        Tool(
            "proof",
            ("read_bound_spine", "proof_spine_measurement"),
            (
                "Read independently measured bound-proof spine width in µm.",
                "Fetch the observed proof width, not the design width.",
            ),
            (Parameter(("proof", "sample_card")),),
        ),
        Tool(
            "verify",
            ("check_proof_against_nominal", "spine_measurement_check"),
            (
                "Compare an observed width with the computed nominal interval, in µm.",
                "Check whether the measured proof lies inside the nominal interval.",
            ),
            (
                Parameter(("nominal", "estimated_interval")),
                Parameter(("measured", "observed_width")),
            ),
        ),
    ),
    (
        _task(
            "classify_job",
            (
                "For cover job {job}, compute the nominal spine interval and classify its relation to the job's inclusive tolerance.",
                "Will the full expected spine width of {job} fall within tolerance? Use the caliper uncertainty, leaf count and allowances.",
                "Work out the width range for {job} and compare it with the inclusive spec limits; keep missing evidence unresolved.",
            ),
            SPEC,
            STOCK,
            WIDTH,
            Assistant(("{width.finding}",)),
        ),
        _task(
            "verify_bound_proof",
            (
                "For {job}, does the actual proof spine width agree with the computed nominal interval? Use the separate measurement.",
                "Independently check {job}'s bound proof against its calculated width range, not just against tolerance.",
                "Compare the linked proof width for {job} with its nominal interval. Say if it falls outside or can't be checked.",
            ),
            SPEC,
            STOCK,
            WIDTH,
            Call("proof", proof="{spec.proof}", save_as="seen"),
            Call("verify", nominal="{width.nominal}", measured="{seen.measured}"),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "show_spec",
            (
                "Show cover {job}'s leaf count, allowances and tolerance only; don't estimate a width yet.",
                "What spine inputs are written on {job}'s spec? Leave any gaps as recorded; no fit assessment.",
                "Read the job sheet for {job}: leaves, lining+swell and the permitted width range. I'm not approving a cover.",
            ),
            SPEC,
            Assistant(
                (
                    "Leaves: {spec.leaves}; lining+swell: {spec.allowances} µm; tolerance: {spec.tolerance} µm. '?' is missing; no fit assessed.",
                )
            ),
        ),
        _task(
            "show_caliper",
            (
                "What per-leaf thickness and uncertainty are recorded on {caliper}? I don't have a leaf count.",
                "Read the leaf caliper on stock card {caliper}; no spine estimate.",
                "Give me the stock thickness with its measurement uncertainty for {caliper}, in µm per leaf.",
            ),
            Call("caliper", caliper="{caliper}"),
            Assistant(("Recorded per leaf: {result.per_leaf} µm; '?' means missing.",)),
        ),
        _task(
            "calculate_from_supplied",
            (
                "Compute the spine interval and tolerance relation: {leaves} leaves, {per_leaf} µm/leaf, lining+swell {allowances} µm, bounds {tolerance} µm.",
                "In µm use inclusive tolerance {tolerance}, caliper {per_leaf}, {leaves} leaves and lining+swell {allowances}; calculate fit.",
                "Find nominal width and classify it: leaf count {leaves}; per-leaf caliper {per_leaf}; allowances {allowances}; inclusive limits {tolerance}. Width data in µm.",
            ),
            Call(
                "interval",
                leaves="{leaves}",
                per_leaf="{per_leaf}",
                allowances="{allowances}",
                tolerance="{tolerance}",
            ),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "read_observation",
            (
                "Read the observed spine width on proof {proof}. No approval; I don't have its spec here.",
                "What's the bench measurement on proof card {proof}? Just the measurement; not a tolerance judgment.",
                "Give me the recorded bound spine width for {proof}, without guessing from the design.",
            ),
            Call("proof", proof="{proof}"),
            Assistant(
                (
                    "Proof width: {result.measured} µm ('?' means not recorded). No fit assessment.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("job", _job),
        ("caliper", _caliper),
        ("interval", _interval),
        ("proof", _proof),
        ("verify", _verify),
    )
}
