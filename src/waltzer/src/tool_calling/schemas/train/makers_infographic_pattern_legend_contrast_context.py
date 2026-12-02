"""Check pattern separability in independent mark-size and legend-size proofs."""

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
    rng = Random(24039)
    jobs, proofs = {}, {}
    for first, second in (
        ("Wood", "Metal"),
        ("Open", "Booked"),
        ("North", "South"),
        ("Paid", "Free"),
    ):
        for mark_state in ("distinct", "collision", "missing"):
            for legend_state in ("distinct", "collision", "missing"):
                for _ in range(6):
                    job, mark, legend = (
                        f"{rng.getrandbits(48):012x}" for _ in range(3)
                    )
                    intended = rng.sample(
                        ("dots", "stripes", "crosshatch", "grid", "waves"), 2
                    )
                    jobs[job] = (
                        first,
                        second,
                        mark,
                        legend,
                        tuple(intended),
                        rng.choice(
                            (
                                "matte white",
                                "cream uncoated",
                                "recycled gray",
                                "smooth white",
                            )
                        ),
                    )
                    for ref, state, sizes in (
                        (mark, mark_state, (3, 4, 5)),
                        (legend, legend_state, (6, 7, 8)),
                    ):
                        if state == "missing":
                            proofs[ref] = (None, None)
                            continue
                        observed = (
                            intended
                            if state == "distinct"
                            else [rng.choice((*intended, "solid gray"))] * 2
                        )
                        readings = dict(zip((first, second), observed))
                        proofs[ref] = (rng.choice(sizes), readings)
    return jobs, proofs


JOBS, PROOFS = _fixtures()


def _index(job):
    _, _, mark, legend, _, _ = JOBS[job]
    return {"mark": mark, "legend": legend}


def _proof(proof):
    size, readings = PROOFS[proof]
    if readings is None:
        return {"observation": "no monochrome proof filed"}
    labels = "; ".join(
        f"{label} reads as {pattern}" for label, pattern in readings.items()
    )
    return {"observation": f"{size} mm: {labels}"}


def _patterns(job):
    first, second, _, _, (left, right), _ = JOBS[job]
    return {"assignment": f"{first}: {left}; {second}: {right}"}


def _stock(job):
    return {"stock": JOBS[job][-1]}


def _assessment(first, second, mark, legend):
    findings = []
    for label, ref in (("Mark size", mark), ("Legend size", legend)):
        _, readings = PROOFS[ref]
        if readings is None:
            findings.append(f"{label}: no proof, so separability is unknown.")
        elif readings[first] == readings[second]:
            findings.append(
                f"{label}: {first} and {second} collide; both read as {readings[first]}."
            )
        else:
            findings.append(
                f"{label}: the two patterns are distinguishable in the proof."
            )
    return " ".join(findings)


def _cases(rng, count):
    for job in rng.sample(tuple(JOBS), count):
        first, second, mark, legend, _, _ = JOBS[job]
        yield {
            "job": job,
            "mark": mark,
            "legend": legend,
            "finding": _assessment(first, second, mark, legend),
        }


def _lookup(tool, parameter, field, prompts, reply):
    trace = (
        User(prompts),
        Call(tool, **{parameter: "{" + field + "}"}),
        Assistant((reply,)),
    )
    return Task(tool, (trace,), _cases)


AUDIT = User(
    (
        "For job {job}, can the patterns be told apart in monochrome at both sizes? Check the proofs, not just the plan.",
        "Audit the marks and legend in job {job} for grayscale collisions. Report missing evidence separately.",
        "Read both black-and-white proofs for {job}. Where do the fills remain distinct, and where can we not say?",
    )
)

JOB = Parameter(("job", "artwork_ref"))
PROOF = Parameter(("proof", "proof_ref"))

SCHEMA = Schema(
    "makers_infographic_pattern_legend_contrast_context",
    (
        Tool(
            "index",
            ("monochrome_proof_index", "proof_links"),
            (
                "Get mark and legend proof references for an artwork job.",
                "Find the two monochrome proof records.",
            ),
            (JOB,),
        ),
        Tool(
            "marks",
            ("read_mark_proof", "mark_size_observation"),
            (
                "Read monochrome observations at printed mark size.",
                "Get the mark-size proof reading.",
            ),
            (PROOF,),
        ),
        Tool(
            "legend",
            ("read_legend_proof", "swatch_size_observation"),
            (
                "Read monochrome observations at legend swatch size.",
                "Get the legend-size proof reading.",
            ),
            (PROOF,),
        ),
        Tool(
            "patterns",
            ("intended_fills", "pattern_spec"),
            (
                "Get the planned category-to-pattern mapping, not proof results.",
                "Read design fill assignments for a job.",
            ),
            (JOB,),
        ),
        Tool(
            "stock",
            ("proof_stock", "print_substrate"),
            (
                "Read the paper stock listed for this proof job.",
                "Get the declared print substrate.",
            ),
            (JOB,),
        ),
    ),
    (
        Task(
            "audit",
            (
                (
                    AUDIT,
                    Call("index", job="{job}", save_as="index"),
                    Call("marks", proof="{index.mark}", save_as="marks"),
                    Call("legend", proof="{index.legend}"),
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "marks",
            "proof",
            "mark",
            (
                "Read mark-size proof {mark} as observed.",
                "What did they actually see at mark size in proof {mark}?",
                "Pull just the monochrome mark proof {mark}.",
            ),
            "Mark proof: {result.observation}.",
        ),
        _lookup(
            "legend",
            "proof",
            "legend",
            (
                "Read the swatch-size proof {legend}, not the artwork marks.",
                "What patterns did the legend reviewer see in {legend}?",
                "Show only the grayscale legend proof {legend}.",
            ),
            "Legend proof: {result.observation}.",
        ),
        _lookup(
            "patterns",
            "job",
            "job",
            (
                "What fills did the designer assign for {job}, before proofing?",
                "Look up the intended mapping from categories to patterns in {job}.",
                "Which category got which planned pattern on job {job}?",
            ),
            "{result.assignment}.",
        ),
        _lookup(
            "stock",
            "job",
            "job",
            (
                "I'm thinking about changing the stock for {job}; what paper is specified now?",
                "Which paper does the proof ticket for {job} specify? Don't change it.",
                "Read the existing substrate on job {job}, not the ink patterns.",
            ),
            "Stock: {result.stock}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "marks": (direct_case, _proof),
    "legend": (direct_case, _proof),
    "patterns": (direct_case, _patterns),
    "stock": (direct_case, _stock),
}
