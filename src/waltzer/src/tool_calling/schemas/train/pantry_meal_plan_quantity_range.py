"""Distinguish guaranteed pantry fit, guaranteed shortage, and overlapping ranges."""

from functools import partial
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)

OUTCOMES = ("fit", "short", "overlap", "disputed")
ITEMS = ("lentils", "rice", "beans", "barley", "peas", "oats", "corn", "millet")


def _classify(items, bands, requirements):
    shortages, uncertain = [], []
    for item, (have_low, have_high), (need_low, need_high) in zip(
        items, bands, requirements
    ):
        if have_high < need_low:
            shortages.append(f"{item} short by at least {need_low - have_high}")
        elif have_low < need_high:
            uncertain.append(
                f"{item} (stock {have_low}–{have_high}; need {need_low}–{need_high})"
            )
    if shortages:
        return "definite shortage", "; ".join(shortages)
    if uncertain:
        return "unknown", "; ".join(uncertain)
    return "definite fit", "minimum stock covers maximum needs"


def _fixtures():
    rng = Random(112709)
    keys = iter(rng.sample(range(0x100000, 0xFFFFFF), 5 * 224 * len(OUTCOMES)))
    plans, permits, ledger = {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(224):
            plan, revision, previous, permit, receipt = (
                f"{next(keys):06x}" for _ in range(5)
            )
            items = rng.sample(ITEMS, 2)
            requirements = [
                (lo, lo + rng.randint(0, 8)) for lo in rng.sample(range(5, 33), 2)
            ]
            tests = (
                ["short", rng.choice(("fit", "short", "overlap"))]
                if outcome == "short"
                else ["overlap", rng.choice(("fit", "overlap"))]
                if outcome == "overlap"
                else ["fit", "fit"]
            )
            rng.shuffle(tests)
            bands = []
            for test, (need_low, need_high) in zip(tests, requirements):
                if test == "short":
                    high = need_low - rng.randint(1, min(6, need_low))
                    low = max(0, high - rng.randint(0, 8))
                elif test == "overlap":
                    low = need_high - rng.randint(1, 5)
                    high = max(low, need_low) + rng.randint(0, 8)
                else:
                    low = need_high + rng.randint(0, 6)
                    high = low + rng.randint(0, 8)
                bands.append((low, high))
            plans[plan] = revision, items, requirements, bands, permit
            if outcome in {"fit", "disputed"}:
                permits[permit] = receipt, revision
                ledger[receipt] = previous if outcome == "disputed" else revision
            pools[outcome].append(
                dict(
                    plan=plan,
                    revision=revision,
                    receipt=receipt,
                    comparison="does not match" if outcome == "disputed" else "matches",
                )
            )
    return plans, permits, ledger, pools


PLANS, PERMITS, LEDGER, POOLS = _fixtures()


def _display(items, bands):
    return ", ".join(f"{item} {low}–{high}" for item, (low, high) in zip(items, bands))


def _requirements(plan):
    revision, items, needs, _, _ = PLANS[plan]
    return {"revision": revision, "needs": _display(items, needs)}


def _stock(plan):
    _, items, _, bands, _ = PLANS[plan]
    return {"ranges": _display(items, bands)}


def _preview(plan, revision):
    current, items, needs, bands, permit = PLANS[plan]
    if revision != current:
        raise InvalidCombination("Revision is not the plan's active draft")
    status, evidence = _classify(items, bands, needs)
    result = {"status": status, "evidence": evidence}
    if status == "definite fit":
        result["approval"] = permit
    return result


def _save(approval):
    if approval not in PERMITS:
        raise InvalidCombination("Preview did not guarantee enough stock")
    receipt, revision = PERMITS[approval]
    return {"receipt": receipt, "reported": revision}


def _readback(receipt):
    return {"recorded": LEDGER[receipt]}


def _cases(rng, count, *, outcome):
    return rng.sample(POOLS[outcome], count)


SAVE = User(
    (
        "File the current draft on {plan} only if the quantity ranges guarantee a fit. Check the ledger after saving. Ask for clarification only if the ranges leave it open.",
        "Check the active draft of {plan}. Save and verify it if it's definitely covered, leave it alone if definitely short, and ask me to resolve uncertainty.",
        "For plan {plan}, save the current revision and compare the ledger only on a guaranteed fit. If the bounds don't decide, ask what to confirm.",
    )
)
PREVIEW = User(
    (
        "For draft {revision} on {plan}, classify the quantity ranges only. No saving; ask me to clarify only if fit is unknown.",
        "Preview {revision} of {plan}: definite fit, definite shortage, or unclear? Don't file it. Ask for more quantities only if unclear.",
        "Check {plan} revision {revision} against stock bounds. No changes; if the ranges can't settle it, ask what needs confirming.",
    )
)
RESULT = "{fit.status}: {fit.evidence}."
QUESTION = " Can you confirm the stock or required quantities for those items so I can resolve the overlap?"


def _authorized(outcome):
    trace = (
        SAVE,
        Call("requirements", plan="{plan}", save_as="draft"),
        Call("preview", plan="{plan}", revision="{draft.revision}", save_as="fit"),
    )
    if outcome in {"fit", "disputed"}:
        trace += (
            Call("save", approval="{fit.approval}", save_as="saved"),
            Call("readback", receipt="{saved.receipt}", save_as="entry"),
            Assistant(
                (
                    RESULT
                    + " Save {saved.receipt} reported revision {saved.reported}. The ledger shows {entry.recorded}; it {comparison} the save report.",
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    RESULT
                    + " Nothing saved."
                    + (QUESTION if outcome == "overlap" else ""),
                )
            ),
        )
    return Task(f"conditional_{outcome}", (trace,), partial(_cases, outcome=outcome))


def _preview_task(outcome):
    return Task(
        f"preview_{outcome}",
        (
            (
                PREVIEW,
                Call("preview", plan="{plan}", revision="{revision}", save_as="fit"),
                Assistant(
                    (
                        RESULT
                        + " Nothing saved."
                        + (QUESTION if outcome == "overlap" else ""),
                    )
                ),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


PLAN = Parameter(("plan", "pantry_plan"))
SCHEMA = Schema(
    "pantry_meal_plan_quantity_range",
    (
        Tool(
            "requirements",
            ("read_draft_needs", "get_plan_revision"),
            (
                "Read the active revision and its need ranges",
                "Look up the current draft and quantity bounds",
            ),
            (PLAN,),
        ),
        Tool(
            "stock",
            ("read_quantity_ranges", "get_stock_bounds"),
            (
                "Read lower and upper stock estimates",
                "List the plan's available quantity ranges",
            ),
            (PLAN,),
        ),
        Tool(
            "preview",
            ("preview_range_fit", "compare_pantry_bounds"),
            (
                "Classify a revision using stock and need bounds; return approval on guaranteed fit",
                "Preview definite fit, shortage or overlap without saving",
            ),
            (PLAN, Parameter(("revision", "draft_key"))),
        ),
        Tool(
            "save",
            ("save_guaranteed_plan", "file_range_approved_draft"),
            (
                "File a draft by its guaranteed-fit approval",
                "Save only from a definite-fit preview reference",
            ),
            (Parameter(("approval", "fit_reference")),),
        ),
        Tool(
            "readback",
            ("read_plan_ledger", "lookup_filed_revision"),
            (
                "Read the recorded revision for a save receipt",
                "Look up what the ledger actually recorded",
            ),
            (Parameter(("receipt", "ledger_key")),),
        ),
    ),
    (
        *(_authorized(outcome) for outcome in OUTCOMES),
        *(_preview_task(outcome) for outcome in ("fit", "short", "overlap")),
        Task(
            "stock_only",
            (
                (
                    User(
                        (
                            "What are the lower and upper stock counts on {plan}?",
                            "Read the available quantity intervals for {plan}; don't assess a draft.",
                            "Give me the pantry stock bounds for {plan}.",
                        )
                    ),
                    Call("stock", plan="{plan}"),
                    Assistant(("Available ranges: {result.ranges}.",)),
                ),
            ),
            partial(_cases, outcome="overlap"),
        ),
        Task(
            "needs_only",
            (
                (
                    User(
                        (
                            "Show me the current draft and its needs on {plan} before I decide whether to file it.",
                            "Read the proposed quantity ranges and draft ID for {plan}; no filing.",
                            "What does the active draft on {plan} call for? Just report its requirement bounds.",
                        )
                    ),
                    Call("requirements", plan="{plan}"),
                    Assistant(("Draft {result.revision} needs {result.needs}.",)),
                ),
            ),
            partial(_cases, outcome="short"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "requirements": (direct_case, _requirements),
    "stock": (direct_case, _stock),
    "preview": (direct_case, _preview),
    "save": (direct_case, _save),
    "readback": (direct_case, _readback),
}
