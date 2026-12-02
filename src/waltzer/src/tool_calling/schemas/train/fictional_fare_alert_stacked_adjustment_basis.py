"""Reconstruct stacked adjustments in a fictional, read-only fare archive."""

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


def _charge(row, start, rebate):
    def rounded(numerator):
        whole, remainder = divmod(numerator, 100)
        return whole + (row["round"] == "half-up" and remainder >= 50)

    fixed, pct = row["fixed"], row["pct"]
    if row["order"] == "fixed first":
        total = rounded((start + fixed) * (100 + pct))
    else:
        total = rounded(start * (100 + pct)) + fixed
    return total - (row["rebate"] if rebate else 0)


def _archive():
    rng = Random(370161)
    notices, receipts = {}, {}
    pairs = zip(rng.sample(range(1000, 9999), 480), rng.sample(range(1000, 9999), 480))
    for alert_no, receipt_no in pairs:
        alert, receipt = f"F{alert_no}", f"R{receipt_no}"
        start, receipt_rebate = rng.randint(200, 710), rng.choice((True, False))
        row = {
            "fixed": rng.choice((20, 35, 45, 60, 75)),
            "pct": rng.choice((-18, -12, 9, 15, 25)),
            "rebate": rng.choice((10, 15, 25, 30)),
            "order": rng.choice(("fixed first", "percent first")),
            "round": rng.choice(("half-up", "down")),
            "receipt": receipt,
            "period": f"2041-{rng.randrange(1, 13):02d}",
        }
        notices[alert] = row
        # A separately transcribed receipt can contain a different printed total.
        recorded = _charge(row, start, receipt_rebate) + rng.choice((0, 0, 0, -2, 1, 3))
        receipts[receipt] = {
            "start": start,
            "rebate": "yes" if receipt_rebate else "no",
            "printed": recorded,
        }
    return notices, receipts


NOTICES, RECEIPTS = _archive()


def _basis(alert):
    row = NOTICES[alert]
    return {"steps": _steps(row), "receipt": row["receipt"]}


def _steps(row):
    rounding = (
        "to nearest cent (halves up)"
        if row["round"] == "half-up"
        else "down to a whole cent"
    )
    fixed, rate = (
        f"add {row['fixed']}c",
        f"change by {row['pct']:+d}% and round {rounding}",
    )
    ordered = (fixed, rate) if row["order"] == "fixed first" else (rate, fixed)
    return (
        f"{'; '.join(ordered)}; then subtract {row['rebate']}c only if rebate applies"
    )


def _calculate(alert, start, rebate):
    row = NOTICES[alert]
    choices = ("no", "yes") if rebate == "unknown" else (rebate,)
    return {
        "steps": _steps(row),
        "totals": "; ".join(
            f"rebate {choice}: {_charge(row, int(start), choice == 'yes')}c"
            for choice in choices
        ),
    }


def _receipt(receipt):
    return RECEIPTS[receipt]


def _rounding(alert):
    mode = NOTICES[alert]["round"]
    rule = (
        "nearest cent, exact halves up"
        if mode == "half-up"
        else "floor to a whole cent"
    )
    return {"rule": f"{rule} immediately after the percentage step"}


def _period(alert):
    return {"month": NOTICES[alert]["period"], "scope": "fictional archive only"}


def _cases(rng, count):
    for alert in rng.sample(tuple(NOTICES), count):
        row = NOTICES[alert]
        receipt = RECEIPTS[row["receipt"]]
        modeled = _charge(row, receipt["start"], receipt["rebate"] == "yes")
        yield {
            "alert": alert,
            "receipt_id": row["receipt"],
            "start": str(rng.randint(180, 790)),
            "rebate": rng.choice(("yes", "no", "unknown", "unknown")),
            "modeled": modeled,
            "comparison": "matches"
            if receipt["printed"] == modeled
            else "differs from",
        }


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


ALERT = Parameter(("alert", "notice"))
RECEIPT = Parameter(("receipt", "stub"))
SCHEMA = Schema(
    "fictional_fare_alert_stacked_adjustment_basis",
    (
        Tool(
            "basis",
            ("read_stack", "pricing_order"),
            (
                "Read ordered archived fare rules and linked receipt.",
                "Find adjustment sequence and receipt reference.",
            ),
            (ALERT,),
        ),
        Tool(
            "calculate",
            ("model_fare", "apply_adjustments"),
            (
                "Calculate archived cents for rebate yes/no/unknown.",
                "Apply notice to starting cents; unknown rebate yields both branches.",
            ),
            (
                ALERT,
                Parameter(("start", "base_cents")),
                Parameter(("rebate", "rebate_status")),
            ),
        ),
        Tool(
            "receipt",
            ("read_fare_stub", "archived_receipt"),
            (
                "Read independent printed example by receipt ID.",
                "Retrieve a receipt's start, rebate flag and charged cents.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "rounding",
            ("round_rule", "cent_precision"),
            (
                "Read cent rounding method and timing.",
                "Find the archived rule for fractional cents.",
            ),
            (ALERT,),
        ),
        Tool(
            "period",
            ("archive_month", "notice_period"),
            (
                "Read month covered by fictional notice.",
                "Look up the archived coverage month, not live fares.",
            ),
            (ALERT,),
        ),
    ),
    (
        Task(
            "audit_receipt",
            (
                (
                    User(
                        (
                            "For fictional alert {alert}, read its rules and linked receipt. Does its printed total check out?",
                            "Audit {alert}: follow its linked fare stub and compare the printed charge with the rules.",
                            "Check the math on {alert}'s linked receipt, with the adjustments in their stated order.",
                        )
                    ),
                    Call("basis", save_as="basis", alert="{alert}"),
                    Call("receipt", save_as="receipt", receipt="{basis.receipt}"),
                    Assistant(
                        (
                            "From {receipt.start}c (rebate {receipt.rebate}): {basis.steps}. "
                            "The modeled {modeled}c {comparison} the printed {receipt.printed}c.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "calculate",
            (
                "Model fictional alert {alert} for {start} cents; rebate status: {rebate}.",
                "Starting fare {start}c, rebate {rebate}. What would {alert} charge in the archive model?",
                "Apply the archived stack from {alert} to {start}c. The rebate flag is {rebate}.",
            ),
            "{result.steps}. Modeled totals: {result.totals}.",
            alert="{alert}",
            start="{start}",
            rebate="{rebate}",
        ),
        _lookup(
            "receipt",
            (
                "Transcribe fictional receipt {receipt_id}; don't recompute it.",
                "What start, rebate flag and total are printed on {receipt_id}?",
                "Read the archived values from fare stub {receipt_id} as written.",
            ),
            "{result.start}c starting fare, rebate {result.rebate}, printed total {result.printed}c.",
            receipt="{receipt_id}",
        ),
        _lookup(
            "rounding",
            (
                "For {alert}, when and how are fractional cents rounded?",
                "Look up just the rounding instruction in fictional notice {alert}.",
                "What cent rounding convention does archived alert {alert} specify?",
            ),
            "The notice says {result.rule}.",
            alert="{alert}",
        ),
        _lookup(
            "period",
            (
                "Which archive month does {alert} cover? I can't use this as a live fare quote, right?",
                "Date the historical scenario in {alert}; don't plan a journey.",
                "Before I use {alert} in notes, confirm its covered month and whether it's fictional.",
            ),
            "It covers {result.month} in the {result.scope}; it doesn't establish a live fare.",
            alert="{alert}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "basis": (direct_case, _basis),
    "calculate": (direct_case, _calculate),
    "receipt": (direct_case, _receipt),
    "rounding": (direct_case, _rounding),
    "period": (direct_case, _period),
}
