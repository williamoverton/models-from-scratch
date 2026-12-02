"""Bound a fictional bookmark coupon's eligibility with incomplete evidence."""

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


PREDICATES = ("visit", "read", "listen", "review")


def _records():
    rng = Random(13719)
    for ref in rng.sample(range(10000, 99000), 432):
        weights = tuple(rng.randint(1, 3) for _ in PREDICATES)
        target = rng.randint(2, sum(weights))
        evidence = tuple(rng.choice(("yes", "no", "unknown")) for _ in PREDICATES)
        snapshot = f"S{rng.randrange(10000, 99000)}"
        # The import mirror is a separate observation; omission and conflicting values are possible.
        mirror = tuple(
            rng.choice(("yes", "no", "unknown")) if rng.randrange(5) == 0 else state
            for state in evidence
        )
        yield str(ref), (weights, target, evidence, mirror, snapshot)


RECORDS = dict(_records())


def observations(file):
    _, _, evidence, _, _ = RECORDS[file]
    return dict(zip(PREDICATES, evidence))


def bounds(file):
    weights, target, evidence, _, snapshot = RECORDS[file]
    low = sum(weight for weight, state in zip(weights, evidence) if state == "yes")
    high = sum(weight for weight, state in zip(weights, evidence) if state != "no")
    status = (
        "guaranteed"
        if low >= target
        else "impossible"
        if high < target
        else "possible only"
    )
    return {
        "low": low,
        "high": high,
        "target": target,
        "status": status,
        "snapshot": snapshot,
    }


def frontier(file):
    weights, _, evidence, _, _ = RECORDS[file]
    limits = bounds(file)
    low, high, target = limits["low"], limits["high"], limits["target"]
    candidates = [
        (name, weight)
        for name, weight, state in zip(PREDICATES, weights, evidence)
        if state == "unknown"
    ]
    undecided = low < target <= high
    return {
        "confirm_yes": ", ".join(
            name for name, w in candidates if undecided and low + w >= target
        )
        or "none",
        "confirm_no": ", ".join(
            name for name, w in candidates if undecided and high - w < target
        )
        or "none",
        "status": limits["status"],
    }


def draft(file, snapshot):
    limits = bounds(file)
    if limits["status"] != "guaranteed" or limits["snapshot"] != snapshot:
        return {"status": "refused: no matching guaranteed snapshot"}
    return {"status": "drafted", "draft": f"B{file}"}


def compare(file):
    _, _, evidence, mirror, _ = RECORDS[file]
    changes = [
        f"{name}: {source} vs {imported}"
        for name, source, imported in zip(PREDICATES, evidence, mirror)
        if source != imported
    ]
    return {"finding": "; ".join(changes) if changes else "all four observations agree"}


def cases(rng, count, *, status=None):
    refs = [ref for ref in RECORDS if status is None or bounds(ref)["status"] == status]
    for ref in rng.choices(refs, k=count):
        yield {"file": ref}


FILE = Parameter(("file", "bookmark_case"))
BOUNDS = Call("bounds", file="{file}")
FRONTIER = Call("frontier", file="{file}", save_as="next_check")
SUBMIT = User(
    (
        "Draft the bookmark coupon for {file} only if it's guaranteed. If still possible, show what one check could settle it.",
        "On {file}, draft only when confirmed points suffice. If undecided, tell me which single checks could settle eligibility.",
        "If {file} already qualifies for sure, draft its coupon. If it might qualify, show any decisive single observations instead.",
    )
)
NEXT = "A yes could guarantee it: {next_check.confirm_yes}. A no could rule it out: {next_check.confirm_no}."

SCHEMA = Schema(
    id="library_bookmark_coupon_partial_evidence_frontier",
    tools=(
        Tool(
            "observations",
            ("bookmark_observations", "read_coupon_evidence"),
            (
                "Read yes/no/unknown for each predicate.",
                "List the observed bookmark evidence, without scoring it.",
            ),
            (FILE,),
        ),
        Tool(
            "bounds",
            ("coupon_point_bounds", "bookmark_eligibility_range"),
            (
                "Return confirmed points, possible maximum and threshold.",
                "Score lower and upper eligibility bounds.",
            ),
            (FILE,),
        ),
        Tool(
            "frontier",
            ("coupon_decisive_checks", "bookmark_next_evidence"),
            (
                "Find missing predicates that could settle eligibility alone.",
                "Find unknowns whose yes guarantees or no rules out a coupon.",
            ),
            (FILE,),
        ),
        Tool(
            "draft",
            ("draft_bookmark_coupon", "stage_bookmark_reward"),
            (
                "Draft from a matching snapshot whose lower bound qualifies.",
                "Stage a guaranteed reward from its scoring snapshot; issue nothing.",
            ),
            (FILE, Parameter(("snapshot", "score_receipt"))),
        ),
        Tool(
            "compare",
            ("compare_evidence_mirror", "audit_bookmark_import"),
            (
                "Compare the intake evidence with its import mirror.",
                "Find predicate differences between source and mirror.",
            ),
            (FILE,),
        ),
    ),
    tasks=(
        Task(
            "observations",
            (
                (
                    User(
                        (
                            "Show which bookmark predicates are observed or missing on {file}, not the points.",
                            "Open the evidence checklist for {file} before scoring it.",
                            "On {file}, list the yes, no and unknown observations as recorded.",
                        )
                    ),
                    Call("observations", file="{file}"),
                    Assistant(
                        (
                            "Visit: {result.visit}; read: {result.read}; listen: {result.listen}; review: {result.review}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "range",
            (
                (
                    User(
                        (
                            "For {file}, give the confirmed and maximum possible coupon points and the threshold.",
                            "Does {file} qualify for sure or only potentially? Give both point bounds and the cutoff.",
                            "Score the best and worst eligibility totals for {file} without filling gaps. Include the target.",
                        )
                    ),
                    BOUNDS,
                    Assistant(
                        (
                            "{result.low} confirmed, up to {result.high}; need {result.target}. Eligibility: {result.status}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "single_check",
            (
                (
                    User(
                        (
                            "Which one missing check could decide eligibility on {file}? Show yes and no cases.",
                            "For {file}, identify unknowns that individually guarantee it on yes or rule it out on no.",
                            "What one observation, if any, would settle {file}? Separate helpful yes and decisive no.",
                        )
                    ),
                    FRONTIER,
                    Assistant(("Eligibility: {next_check.status}. " + NEXT,)),
                ),
            ),
            cases,
        ),
        Task(
            "conditional_draft",
            (
                (
                    SUBMIT,
                    BOUNDS,
                    Call(
                        "draft",
                        file="{file}",
                        snapshot="{result.snapshot}",
                        save_as="staged",
                    ),
                    Assistant(
                        (
                            "Drafted {staged.draft}: {result.low} confirmed points meet the {result.target}-point threshold. Nothing issued.",
                        )
                    ),
                ),
            ),
            partial(cases, status="guaranteed"),
        ),
        Task(
            "conditional_check",
            (
                (
                    SUBMIT,
                    BOUNDS,
                    FRONTIER,
                    Assistant(
                        (
                            "No draft: {result.low} confirmed, up to {result.high}, need {result.target}. "
                            + NEXT,
                        )
                    ),
                ),
            ),
            partial(cases, status="possible only"),
        ),
        Task(
            "conditional_shortfall",
            (
                (
                    SUBMIT,
                    BOUNDS,
                    Assistant(
                        (
                            "No draft: even with every unknown confirmed, {result.high} points is below {result.target}.",
                        )
                    ),
                ),
            ),
            partial(cases, status="impossible"),
        ),
        Task(
            "intake_audit",
            (
                (
                    User(
                        (
                            "Compare intake and import mirror for {file}; report any predicate differences.",
                            "Did the bookmark import preserve the {file} checklist exactly?",
                            "Audit the source and mirror for {file}, treating missing observations as their own state.",
                        )
                    ),
                    Call("compare", file="{file}"),
                    Assistant(("Intake vs mirror: {result.finding}.",)),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "observations": (direct_case, observations),
    "bounds": (direct_case, bounds),
    "frontier": (direct_case, frontier),
    "draft": (direct_case, draft),
    "compare": (direct_case, compare),
}
