"""Estimate the deposit portion supported by an exact, evidenced accessory return."""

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


LINES = ("rack bag", "helmet", "lock", "light set", "trailer", "basket")
AMOUNTS = (900, 1200, 1500, 1800, 2200, 2500)


def _build():
    rng = Random(19857)
    contracts, allocations, index, scans, intake, assessments = {}, {}, {}, {}, {}, {}
    rentals = [f"R{(i * 4733 + 701) % 10007:04d}" for i in range(1400)]
    for rental in rentals:
        line, other = rng.sample(LINES, 2)
        tag, other_tag = (f"T{n}" for n in rng.sample(range(100, 1000), 2))
        amount, other_amount = rng.sample(AMOUNTS, 2)
        bike_amount = rng.choice((4000, 5000, 6500, 8000))
        contracts[rental] = {
            "total_cents": amount + other_amount + bike_amount,
            "lines": f"{line}, {other}",
        }
        for item, companion, serial, spare, cents in (
            (line, other, tag, other_tag, amount),
            (other, line, other_tag, tag, other_amount),
        ):
            ref = f"{rng.getrandbits(48):012x}"
            proof = f"{rng.getrandbits(48):012x}"
            index[rental, item] = ref
            allocations[ref] = {
                "rental": rental,
                "line": item,
                "tag": serial,
                "cents": cents,
                "ref": ref,
            }
            intake[rental, item] = proof
            scans[proof] = {
                "rental": rng.choice((rental, rental, rental, rng.choice(rentals))),
                "line": rng.choice((item, item, item, companion)),
                "tag": rng.choice((serial, serial, serial, spare)),
                "state": rng.choice(
                    ("accepted", "accepted", "counter check", "not presented")
                ),
                "proof": proof,
            }
            assessments[rental, item] = {
                "cents": rng.choice((0, 0, cents, cents, rng.choice(AMOUNTS)))
            }
    return contracts, allocations, index, scans, intake, assessments


CONTRACTS, ALLOCATIONS, INDEX, SCANS, INTAKE, ASSESSMENTS = _build()


def _contract(rental):
    return CONTRACTS[rental]


def _allocation(rental, line):
    return ALLOCATIONS[INDEX[rental, line]]


def _intake(rental, line):
    return SCANS[INTAKE[rental, line]]


def _assessment(rental, line):
    return ASSESSMENTS[rental, line]


def _estimate(allocation_ref, proof_ref):
    allocation = ALLOCATIONS[allocation_ref]
    scan = SCANS[proof_ref]
    if scan["state"] != "accepted":
        reason = "no accepted handoff"
    elif scan["rental"] != allocation["rental"]:
        reason = "return scan is linked to another rental"
    elif scan["line"] != allocation["line"]:
        reason = "return scan names a different line"
    elif scan["tag"] != allocation["tag"]:
        reason = "returned tag does not match the allocation"
    else:
        return {"cents": allocation["cents"], "reason": "accepted exact return"}
    return {"cents": 0, "reason": reason}


def _cases(rng, count, *, branch):
    pool = []
    for (rental, line), allocation in INDEX.items():
        cents = _estimate(allocation, INTAKE[rental, line])["cents"]
        if branch is None or (cents > 0) == branch:
            agrees = (
                "matches"
                if cents == ASSESSMENTS[rental, line]["cents"]
                else "does not match"
            )
            pool.append({"rental": rental, "line": line, "agrees": agrees})
    yield from rng.sample(pool, count)


def _contract_cases(rng, count):
    for rental in rng.sample(tuple(CONTRACTS), count):
        yield {"rental": rental}


def _task(id, user, calls, reply, *, branch=None):
    cases = _contract_cases if calls == (CONTRACT,) else partial(_cases, branch=branch)
    return Task(id, ((user, *calls, Assistant((reply,))),), cases)


RENTAL = Parameter(("rental", "contract_ref"))
LINE = Parameter(("line", "accessory_line"))
SCOPE = {"rental": "{rental}", "line": "{line}"}
CONTRACT = Call("contract", save_as="terms", rental="{rental}")
ALLOCATION = Call("allocation", save_as="share", **SCOPE)
INTAKE_SCAN = Call("intake", save_as="scan", **SCOPE)
ASSESSMENT = Call("assessment", save_as="prior", **SCOPE)
ESTIMATE = Call(
    "estimate",
    save_as="worksheet",
    allocation_ref="{share.ref}",
    proof_ref="{scan.proof}",
)
FIGURE = User(
    (
        "How many deposit cents are supported by the return of the {line} on {rental}? Verify the exact line; don't move money.",
        "For {rental}, estimate the deposit portion for the {line} backed by intake evidence. Calculation only.",
        "Calculate the deposit amount attributable to a verified {line} return on {rental}. No refund or charge.",
    )
)

SCHEMA = Schema(
    "bicycle_rental_deposit_accessory_line_allocation",
    (
        Tool(
            "contract",
            ("read_rental_deposit_total", "contract_deposit_summary"),
            (
                "Read the combined deposit and listed accessory lines.",
                "Show the rental's deposit before any line assessment.",
            ),
            (RENTAL,),
        ),
        Tool(
            "allocation",
            ("read_accessory_allocation", "lookup_line_deposit"),
            (
                "Read the named line's exact deposit allocation and tag.",
                "Find the contract amount and expected accessory for one line.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "intake",
            ("read_accessory_return_scan", "line_handoff_evidence"),
            (
                "Read independent return evidence associated with a line.",
                "Show the scanned tag, rental, line and handoff state.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "assessment",
            ("read_prior_line_assessment", "deposit_worksheet_archive"),
            (
                "Read the last saved deposit estimate for a line.",
                "Find the historical assessment, not a fresh calculation.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "estimate",
            ("estimate_verified_line_portion", "preview_accessory_deposit_amount"),
            (
                "Calculate cents supported by an allocation and exact return proof.",
                "Preview the line's evidenced deposit portion without moving money.",
            ),
            (
                Parameter(("allocation_ref", "allocation_key")),
                Parameter(("proof_ref", "scan_key")),
            ),
        ),
    ),
    (
        _task(
            "contract_total",
            User(
                (
                    "What is the combined deposit on {rental} before any return checks?",
                    "Give me the deposit total for the whole contract {rental}, not one accessory.",
                    "Read the original deposit and accessory list for rental {rental}.",
                )
            ),
            (CONTRACT,),
            "The combined deposit is {terms.total_cents} cents. Accessory lines: {terms.lines}.",
        ),
        _task(
            "contract_share",
            User(
                (
                    "What did the contract allocate to the {line} on {rental}? Not a refund estimate.",
                    "Read the exact deposit assignment for the {line} line of {rental}.",
                    "Before looking at returns, what amount and tag belong to {rental}'s {line}?",
                )
            ),
            (ALLOCATION,),
            "The contract allocates {share.cents} cents to the {line}, tag {share.tag}.",
        ),
        _task(
            "return_observation",
            User(
                (
                    "What return did intake log against {rental}'s {line}?",
                    "Show the scan evidence for the {line} on {rental}; no deposit calculation.",
                    "Read the observed rental, item and tag on the return scan for {rental}'s {line}.",
                )
            ),
            (INTAKE_SCAN,),
            "Intake shows {scan.state}: {scan.rental}, {scan.line}, tag {scan.tag}.",
        ),
        _task(
            "archived_estimate",
            User(
                (
                    "What was the last saved estimate for the {line} on {rental}?",
                    "Read the old deposit worksheet for {rental}'s {line} without recalculating it.",
                    "Look up the historical assessment of the {line} on {rental}.",
                )
            ),
            (ASSESSMENT,),
            "The archived assessment is {prior.cents} cents.",
        ),
        _task(
            "covered_portion",
            FIGURE,
            (ALLOCATION, INTAKE_SCAN, ESTIMATE),
            "The exact return supports {worksheet.cents} cents. No money moved.",
            branch=True,
        ),
        _task(
            "unsupported_portion",
            FIGURE,
            (ALLOCATION, INTAKE_SCAN, ESTIMATE),
            "Evidence supports {worksheet.cents} cents: {worksheet.reason}. No money moved.",
            branch=False,
        ),
        _task(
            "verify_assessment",
            User(
                (
                    "Does the saved estimate for the {line} on {rental} match a fresh deposit calculation?",
                    "Recompute the return-backed amount for {rental}'s {line} and compare it to the archive.",
                    "Audit the old deposit estimate for the {line} on {rental} against the allocation and return proof.",
                )
            ),
            (ASSESSMENT, ALLOCATION, INTAKE_SCAN, ESTIMATE),
            "The archived {prior.cents} cents {agrees} the fresh estimate of {worksheet.cents} cents ({worksheet.reason}).",
        ),
        _task(
            "no_line_selected",
            User(
                (
                    "I might get part of the deposit back on {rental}, but haven't picked a line. Show the options.",
                    "List the accessory lines on {rental} so I can choose one for a deposit estimate later.",
                    "Before I name a return item, pull the deposit summary for {rental}.",
                )
            ),
            (CONTRACT,),
            "The listed accessory lines are {terms.lines}. No individual estimate was made.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("contract", _contract),
        ("allocation", _allocation),
        ("intake", _intake),
        ("assessment", _assessment),
        ("estimate", _estimate),
    )
}
