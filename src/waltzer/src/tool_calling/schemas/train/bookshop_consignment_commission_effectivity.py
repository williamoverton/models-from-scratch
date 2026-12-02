"""Preview amended commissions using the signed agreement's selection clock."""

from datetime import date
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


def _records():
    rng = Random(526018)
    refs = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0xFFFFF), 7_200))
    statuses = [False, True] * 600
    rng.shuffle(statuses)
    proposal_days = iter(rng.sample(range(738_000, 740_000), len(statuses)))
    for signed in statuses:
        batch, a, b, agreement, till, pending = (next(refs) for _ in range(6))
        old, new, proposed = rng.sample(range(12, 46), 3)
        effective = rng.randrange(9, 20)
        early = rng.randrange(2, effective)
        other = (
            rng.randrange(effective, 24)
            if rng.randrange(3)
            else rng.randrange(2, effective)
        )
        dates = rng.sample((early, other), 2)
        sold = rng.randrange(max(dates), 29)
        gross = (100 * rng.randrange(9, 68), 100 * rng.randrange(9, 68))
        basis = rng.choice(("intake", "sale"))
        controlling = dates if basis == "intake" else (sold, sold)
        rates = tuple(new if day >= effective else old for day in controlling)
        actual = tuple(amount * percent // 100 for amount, percent in zip(gross, rates))
        till_rates = tuple(rate + rng.choice((0, 0, 0, 1, -1)) for rate in rates)
        pos = tuple(
            amount * percent // 100 for amount, percent in zip(gross, till_rates)
        )
        yield {
            "batch": batch,
            "a": a,
            "b": b,
            "agreement": agreement,
            "till": till,
            "pending": pending,
            "old": old,
            "new": new,
            "proposed": proposed,
            "effective": effective,
            "signed": signed,
            "basis": basis,
            "intake": dates,
            "sold": sold,
            "gross": gross,
            "proposal_date": date.fromordinal(next(proposal_days)).isoformat(),
            "controlling": controlling,
            "rates": rates,
            "actual": actual,
            "pos": pos,
        }


_BATCHES = {row["batch"]: row for row in _records()}
_AGREEMENTS = {row["agreement"]: row for row in _BATCHES.values()}
_TILLS = {row["till"]: row for row in _BATCHES.values()}
_PENDING = {row["pending"]: row for row in _BATCHES.values()}


def _sales(batch):
    row = _BATCHES[batch]
    return {
        "agreement": row["agreement"],
        "till_ref": row["till"],
        "sale_day": row["sold"],
        "a": {
            "line": row["a"],
            "intake": row["intake"][0],
            "gross_cents": row["gross"][0],
        },
        "b": {
            "line": row["b"],
            "intake": row["intake"][1],
            "gross_cents": row["gross"][1],
        },
    }


def _agreement(agreement):
    row = _AGREEMENTS[agreement]
    return {
        "signed_basis": row["basis"] if row["signed"] else None,
        "base_pct": row["old"],
        "amended_pct": row["new"],
        "amended_from_day": row["effective"],
        "pending_ref": row["pending"],
    }


def _proposal(proposal):
    row = _PENDING[proposal]
    return {
        "proposed_pct": row["proposed"],
        "filed": row["proposal_date"],
        "status": "unsigned",
    }


def _till(receipt):
    amounts = _TILLS[receipt]["pos"]
    return {"a_cents": amounts[0], "b_cents": amounts[1]}


def _preview(batch, rate_a, rate_b):
    row = _BATCHES[batch]
    if not row["signed"] or (rate_a, rate_b) != tuple(map(str, row["rates"])):
        return {"status": "unsupported rates"}
    return {
        "a_cents": row["gross"][0] * int(rate_a) // 100,
        "b_cents": row["gross"][1] * int(rate_b) // 100,
    }


def _cases(rng, count, *, signed=None):
    eligible = [
        row for row in _BATCHES.values() if signed is None or row["signed"] == signed
    ]
    for row in rng.sample(eligible, count):
        a_day, b_day = row["controlling"]
        a_rate, b_rate = row["rates"]
        disagreements = [
            row[line]
            for line, expected, charged in zip(("a", "b"), row["actual"], row["pos"])
            if expected != charged
        ]
        comparison = (
            f"Till differs on {', '.join(disagreements)}."
            if disagreements
            else "Till agrees on both lines."
        )
        yield {
            "batch": row["batch"],
            "agreement": row["agreement"],
            "proposal": row["pending"],
            "day_a": a_day,
            "day_b": b_day,
            "rate_a": str(a_rate),
            "rate_b": str(b_rate),
            "expected_a": row["actual"][0],
            "expected_b": row["actual"][1],
            "comparison": comparison,
        }


SALES = Call("sales", batch="{batch}", save_as="pair")
TERMS = Call("agreement", agreement="{pair.agreement}", save_as="terms")
PREVIEW = User(
    (
        "Preview shop commissions for both lines on {batch} if a signed date basis controls. Apply the amendment on the correct clock; no posting.",
        "The sales in {batch} closed together. If the agreement settles which dates count, preview each commission using the applicable rate. Don't record anything.",
        "Give a dry-run commission breakdown for {batch}, only if the contract pins the selection date. Explain why the rates match or differ.",
    )
)
AUDIT = User(
    (
        "Check whether the till charged the contract commissions for {batch}. Compare both lines if the signed date basis is available; do not change the till.",
        "Audit {batch}: compare amended agreement amounts to independent till amounts if you can establish the authorized clock.",
        "Do the till commissions for {batch} match the signed terms? Don't assume a date basis and don't post corrections.",
    )
)
NO_BASIS = Assistant(
    (
        "Agreement {pair.agreement} has no signed selection basis. Sale day and intake days aren't interchangeable; I can't establish either line's commission.",
    )
)

SIMULATIONS = {
    "sales": (direct_case, _sales),
    "agreement": (direct_case, _agreement),
    "proposal": (direct_case, _proposal),
    "preview": (direct_case, _preview),
    "till": (direct_case, _till),
}
BATCH = Parameter(("batch", "sale_group"))
AGREEMENT = Parameter(("agreement", "terms_ref"))

SCHEMA = Schema(
    id="bookshop_consignment_commission_effectivity",
    offer_all_tools=True,
    tools=(
        Tool(
            "sales",
            ("read_grouped_sale_lines", "sale_batch_details"),
            (
                "Read paired sales, intake days, gross cents and agreement pointer.",
                "Get the two sale lines with both date anchors.",
            ),
            (BATCH,),
        ),
        Tool(
            "agreement",
            ("read_effective_commission_terms", "commission_agreement"),
            (
                "Read signed date basis and inclusive amendment boundary.",
                "Get governing date clause and base and amended rates.",
            ),
            (AGREEMENT,),
        ),
        Tool(
            "proposal",
            ("read_proposed_rate_change", "commission_proposal_status"),
            (
                "Read the unsigned rate proposal by its reference.",
                "Look up a pending commission revision, not controlling terms.",
            ),
            (Parameter(("proposal", "revision_ref")),),
        ),
        Tool(
            "preview",
            ("preview_batch_commission", "simulate_commission_amounts"),
            (
                "Calculate a no-write preview using two applicable whole-percent rates.",
                "Dry-run commissions for lines a and b without posting.",
            ),
            (
                BATCH,
                Parameter(("rate_a", "first_percentage")),
                Parameter(("rate_b", "second_percentage")),
            ),
        ),
        Tool(
            "till",
            ("read_till_commissions", "till_commission_snapshot"),
            (
                "Read actual commissions separately from agreement terms.",
                "Get the two charged amounts from the till receipt.",
            ),
            (Parameter(("receipt", "till_ref")),),
        ),
    ),
    tasks=(
        Task(
            "preview_signed",
            (
                (
                    PREVIEW,
                    SALES,
                    TERMS,
                    Call(
                        "preview", batch="{batch}", rate_a="{rate_a}", rate_b="{rate_b}"
                    ),
                    Assistant(
                        (
                            "Use {terms.signed_basis} day; amendment starts on {terms.amended_from_day}. {pair.a.line}: day {day_a}, {rate_a}%, {result.a_cents} cents; {pair.b.line}: day {day_b}, {rate_b}%, {result.b_cents} cents. Preview only.",
                        )
                    ),
                ),
            ),
            partial(_cases, signed=True),
        ),
        Task(
            "preview_no_basis",
            ((PREVIEW, SALES, TERMS, NO_BASIS),),
            partial(_cases, signed=False),
        ),
        Task(
            "audit_signed",
            (
                (
                    AUDIT,
                    SALES,
                    TERMS,
                    Call("till", receipt="{pair.till_ref}", save_as="charged"),
                    Assistant(
                        (
                            "On the {terms.signed_basis} clock: {pair.a.line} at {rate_a}% should be {expected_a} cents; {pair.b.line} at {rate_b}% should be {expected_b} cents. Till shows {charged.a_cents}, then {charged.b_cents} cents. {comparison} Nothing changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, signed=True),
        ),
        Task(
            "audit_no_basis",
            ((AUDIT, SALES, TERMS, NO_BASIS),),
            partial(_cases, signed=False),
        ),
        Task(
            "read_sale_dates",
            (
                (
                    User(
                        (
                            "Read the dates recorded on {batch}, without pricing commissions.",
                            "Show sale and intake days for this sale group: {batch}.",
                            "When were the books in {batch} sold and when did each arrive?",
                        )
                    ),
                    SALES,
                    Assistant(
                        (
                            "Both sold on day {pair.sale_day}. Intake: {pair.a.line} on day {pair.a.intake}; {pair.b.line} on day {pair.b.intake}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_amendment",
            (
                (
                    User(
                        (
                            "What's the base rate and amendment for agreement {agreement}, before applying them to sales?",
                            "Read the date clause and rate schedule for {agreement} only.",
                            "Look up governing commission terms for {agreement}. No sale preview.",
                        )
                    ),
                    Call("agreement", agreement="{agreement}"),
                    Assistant(
                        (
                            "Signed basis: {result.signed_basis}. Base {result.base_pct}%; amended {result.amended_pct}% from day {result.amended_from_day}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_proposal",
            (
                (
                    User(
                        (
                            "Read the pending commission proposal {proposal}; don't use it for any sale.",
                            "What's the status and rate on proposed revision {proposal}?",
                            "Look up {proposal} as a proposed term, not an active agreement.",
                        )
                    ),
                    Call("proposal", proposal="{proposal}"),
                    Assistant(
                        (
                            "Proposal {proposal}, filed {result.filed}: {result.proposed_pct}%, {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
