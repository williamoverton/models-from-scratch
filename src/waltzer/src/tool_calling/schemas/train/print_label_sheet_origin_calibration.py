"""Distinguish a uniform label registration correction from sheet distortion."""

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


_TOLERANCE = 0.15  # mm, both for offset consistency and proof acceptance
_CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))


def _records():
    rng = Random(7481)
    tickets, scans, proofs = {}, {}, {}
    for job, scan, proof in zip(
        *(rng.sample(range(1000, 9999), 240) for _ in range(3))
    ):
        ticket, scan, proof = f"J{job}", f"S{scan}", f"P{proof}"
        sample = rng.choice(("uniform", "uniform", "pitch", "skew", "both", "sparse"))
        dx, dy = (rng.choice((-1, 1)) * rng.randint(3, 18) / 10 for _ in range(2))
        px, py = rng.choice((0, -0.6, 0.6)), rng.choice((-0.5, 0.7))
        shear = rng.choice((-0.7, 0.5))
        width, height = rng.choice((75, 85, 95)), rng.choice((105, 120, 135))
        corners = (
            _CORNERS if sample != "sparse" else rng.sample(_CORNERS, rng.randint(1, 3))
        )
        positions = []
        gain_x = rng.choice((1, 1, 1, 0.5))
        applied = (-dx, -dy) if rng.random() < 0.8 else (dx, -dy)
        proof_errors = []
        for col, row in corners:
            x, y = 8 + col * width, 12 + row * height
            err_x = dx + (col * px if sample in ("pitch", "both") else 0)
            err_y = dy + (row * py if sample in ("pitch", "both") else 0)
            err_x += row * shear if sample in ("skew", "both") else 0
            positions.append(
                (
                    (x, y),
                    (
                        round(x + err_x + rng.choice((-0.02, 0, 0.02)), 2),
                        round(y + err_y + rng.choice((-0.02, 0, 0.02)), 2),
                    ),
                )
            )
            # Record the second run from the latent error, not the first scan readings.
            proof_errors.append(
                (
                    round(
                        err_x + gain_x * applied[0] + rng.choice((-0.03, 0, 0.03)), 2
                    ),
                    round(err_y + applied[1] + rng.choice((-0.04, 0, 0.04)), 2),
                )
            )
        tickets[ticket] = scan, proof
        scans[scan] = positions
        proofs[proof] = applied, proof_errors
    return tickets, scans, proofs


_TICKETS, _SCANS, _PROOFS = _records()


def _fmt(pair):
    return f"({pair[0]:+.1f}, {pair[1]:+.1f})"


def _lookup(job):
    scan, proof = _TICKETS[job]
    return {"scan": scan, "proof": proof}


def _measurements(scan):
    return "; ".join(f"{target} → {measured}" for target, measured in _SCANS[scan])


def _alignment(scan):
    points = _SCANS[scan]
    if len(points) != 4:
        return "not enough observations: need all four corners", None
    err = {(x, y): (round(mx - x, 2), round(my - y, 2)) for (x, y), (mx, my) in points}
    pitch = skew = False
    for (x1, y1), (ex, ey) in err.items():
        for (x2, y2), (fx, fy) in err.items():
            if y1 == y2 and x1 < x2:
                pitch |= abs(ex - fx) > _TOLERANCE
                skew |= abs(ey - fy) > _TOLERANCE
            if x1 == x2 and y1 < y2:
                pitch |= abs(ey - fy) > _TOLERANCE
                skew |= abs(ex - fx) > _TOLERANCE
    if pitch or skew:
        return " and ".join(
            name for flag, name in ((pitch, "pitch drift"), (skew, "skew")) if flag
        ), None
    offset = tuple(
        round(-sum(pair[axis] for pair in err.values()) / len(err), 1)
        for axis in range(2)
    )
    return "uniform offset", offset


def _diagnosis(scan):
    finding, _ = _alignment(scan)
    return finding


def _preview(scan):
    finding, adjustment = _alignment(scan)
    return (
        f"add {_fmt(adjustment)} mm to the print origin (x right, y down)"
        if adjustment is not None
        else f"no uniform correction: {finding}"
    )


def _compare(scan, proof):
    if (scan, proof) not in _TICKETS.values():
        return "proof belongs to a different scan"
    finding, expected = _alignment(scan)
    if expected is None:
        return f"no correction to verify: {finding}"
    applied, errors = _PROOFS[proof]
    worst = max(abs(delta) for pair in errors for delta in pair)
    verdict = (
        "confirms"
        if applied == expected and worst <= _TOLERANCE
        else "does not confirm"
    )
    return f"{verdict} {_fmt(expected)} mm; proof used {_fmt(applied)} mm; max residual {worst:.2f} mm (limit 0.15)"


def _cases(rng, count, *, verify=False):
    for index, job in enumerate(rng.sample(tuple(_TICKETS), count)):
        scan, proof = _TICKETS[job]
        if verify and index < count // 5:
            proof = rng.choice(tuple(other for other in _PROOFS if other != proof))
        yield {"job": job, "scan": scan, "proof": proof}


J = Parameter(("job", "ticket"))
S = Parameter(("scan", "registration_scan"))
P = Parameter(("proof", "test_sheet"))
SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("lookup", _lookup),
        ("measure", _measurements),
        ("diagnose", _diagnosis),
        ("preview", _preview),
        ("compare", _compare),
    )
}

SCHEMA = Schema(
    id="print_label_sheet_origin_calibration",
    offer_all_tools=True,
    tools=(
        Tool(
            "lookup",
            ("job_calibration_refs", "find_registration_files"),
            (
                "Find scan and proof IDs for a job.",
                "Read the job's calibration references.",
            ),
            (J,),
        ),
        Tool(
            "measure",
            ("read_corner_origins", "list_registration_points"),
            (
                "Read planned and measured origins in mm.",
                "List target and observed corner coordinates.",
            ),
            (S,),
        ),
        Tool(
            "diagnose",
            ("classify_registration", "diagnose_sheet_alignment"),
            (
                "Classify translation, pitch drift, skew or sparse data.",
                "Identify the alignment fault without proposing a shift.",
            ),
            (S,),
        ),
        Tool(
            "preview",
            ("preview_origin_shift", "calculate_registration_offset"),
            (
                "Preview a signed uniform origin correction if defensible.",
                "Compute a translation preview without changing printer settings.",
            ),
            (S,),
        ),
        Tool(
            "compare",
            ("check_independent_proof", "compare_calibration_run"),
            (
                "Check a proof's applied shift and residuals against the scan.",
                "Compare a separately measured proof with the scan's correction.",
            ),
            (S, P),
        ),
    ),
    tasks=(
        Task(
            "job_preview",
            (
                (
                    User(
                        (
                            "Preview an origin correction for {job}, if the corner readings support one. Don't apply it.",
                            "How should I move the print origin for {job}? Only give me a preview.",
                            "Use the scan on {job} to work out the signed shift, or tell me why there isn't one.",
                        )
                    ),
                    Call("lookup", job="{job}", save_as="refs"),
                    Call("preview", scan="{refs.scan}"),
                    Assistant(("Preview only: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_coordinates",
            (
                (
                    User(
                        (
                            "List the target and measured origin pairs for scan {scan}.",
                            "What corner coordinates were planned and measured on {scan}?",
                            "Show the raw positions on {scan}; no shift calculation.",
                        )
                    ),
                    Call("measure", scan="{scan}"),
                    Assistant(("Target → measured (mm): {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "diagnose_only",
            (
                (
                    User(
                        (
                            "Classify the alignment on {scan}; I don't need correction values.",
                            "What kind of registration problem does {scan} show?",
                            "Does {scan} show translation, pitch drift, skew, or too little data to classify?",
                        )
                    ),
                    Call("diagnose", scan="{scan}"),
                    Assistant(("Finding: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_proof",
            (
                (
                    User(
                        (
                            "Does test sheet {proof} actually validate the correction from scan {scan}?",
                            "Independently check {proof} against {scan}. Did the right shift leave acceptable residuals?",
                            "Compare the separate proof {proof} with the scan {scan}; don't change any settings.",
                        )
                    ),
                    Call("compare", scan="{scan}", proof="{proof}"),
                    Assistant(("Proof check: {result}.",)),
                ),
            ),
            partial(_cases, verify=True),
        ),
        Task(
            "lookup_only",
            (
                (
                    User(
                        (
                            "Which scan and proof are filed under {job}?",
                            "Give me both calibration record IDs for {job}, not an adjustment.",
                            "Find the registration scan and test sheet references on {job}.",
                        )
                    ),
                    Call("lookup", job="{job}"),
                    Assistant(("Scan: {result.scan}. Proof: {result.proof}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
