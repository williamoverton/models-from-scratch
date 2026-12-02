"""Read fictional warranty terms and scope a transfer checklist without applying."""

from itertools import product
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


PLANS = ("Bracken", "Cedar", "Dune", "Estuary", "Fern", "Granite", "Harbor", "Iris")
MARKETS = ("CA", "GB", "IE", "NZ")
RULES = {
    "resale": ("purchase invoice", "signed bill of sale"),
    "gift": ("purchase invoice", "gift declaration"),
    "inheritance": ("purchase invoice", "estate letter"),
}


def _fixtures():
    rng = Random(36051)
    packets, ledger, receipts = {}, {}, {}
    combinations = list(product(PLANS, MARKETS, RULES, range(3)))
    codes = iter(rng.sample(range(10000, 99999), len(combinations) * 2))
    for plan, market, route, edition in combinations:
        packet = f"W{next(codes)}"
        receipt = str(next(codes))
        limit = rng.choice((12, 18, 24, 30, 36))
        policy = rng.choice((True, True, False, None))
        age = rng.choice((1, max(2, limit - 2), limit, limit + 1, limit + 8, None))
        claimed = tuple(doc for doc in RULES[route] if rng.getrandbits(1))
        extras = rng.sample(
            ("shipping label", "condition photos", "service invoice"), rng.randrange(3)
        )
        docs = (*claimed, *extras)
        # The intake register carries its own observations; a label in the packet proves nothing.
        observed = tuple(doc for doc in RULES[route] if rng.getrandbits(1))
        checked_age = (
            age
            if rng.getrandbits(1)
            else rng.choice((None, limit - 1, limit, limit + 1))
        )
        ledger[packet] = (observed, checked_age)
        packets[packet] = (
            plan,
            market,
            route,
            edition,
            policy,
            limit,
            age,
            docs,
            receipt,
        )
        receipts[receipt] = packet
    return packets, ledger, receipts


PACKETS, LEDGER, RECEIPTS = _fixtures()


def _policy_text(policy, limit):
    if policy is None:
        return "no transfer clause on file"
    if not policy:
        return "this route is excluded"
    return f"this route is allowed through month {limit}"


def _terms(packet, route):
    _, _, applicable, _, policy, limit, _, _, _ = PACKETS[packet]
    if route != applicable:
        return {"clause": "no clause indexed for this route"}
    return {"clause": _policy_text(policy, limit)}


def _inventory(packet):
    *_, age, documents, _ = PACKETS[packet]
    return {
        "listed": ", ".join(documents) or "none",
        "age_months": age if age is not None else "unknown",
    }


def _evidence(packet, document):
    observed, _ = LEDGER[packet]
    return {
        "entry": "verified in intake"
        if document in observed
        else "no verified record in intake"
    }


def _preview(packet, route):
    _, _, applicable, _, policy, limit, age, documents, receipt = PACKETS[packet]
    if route != applicable:
        return {"checklist": "No matching route on file.", "receipt": "not issued"}
    if policy is None:
        return {
            "checklist": "No applicable clause on file; do not infer transferability.",
            "receipt": receipt,
        }
    if not policy or (age is not None and age > limit):
        why = (
            "route excluded"
            if not policy
            else f"recorded age {age} months exceeds {limit}"
        )
        return {
            "checklist": f"{why.capitalize()}; checklist does not establish eligibility.",
            "receipt": receipt,
        }
    needs = [doc for doc in RULES[route] if doc not in documents]
    if age is None:
        needs.append(f"age evidence (maximum {limit} months)")
    summary = (
        f"Still needed: {', '.join(needs)}."
        if needs
        else "Required labels are listed and the recorded age is in range."
    )
    return {"checklist": summary, "receipt": receipt}


def _check(receipt):
    if receipt not in RECEIPTS:
        return {
            "finding": "No scoped checklist receipt; intake comparison not performed."
        }
    packet = RECEIPTS[receipt]
    _, _, route, _, policy, limit, age, docs, _ = PACKETS[packet]
    observed, checked_age = LEDGER[packet]
    findings = []
    for doc in RULES[route]:
        if (doc in docs) != (doc in observed):
            state = (
                "not verified in intake" if doc in docs else "verified in intake only"
            )
            findings.append(f"{doc}: {state}")
    if checked_age != age:
        findings.append(
            f"intake age: {'unknown' if checked_age is None else f'{checked_age} months'}"
        )
    supported = (
        policy is True
        and checked_age is not None
        and checked_age <= limit
        and all(doc in observed for doc in RULES[route])
    )
    state = (
        "Intake supports the documentary prerequisites"
        if supported
        else "Intake does not establish the prerequisites"
    )
    comparison = (
        "; ".join(findings) if findings else "records agree on required labels and age"
    )
    return {"finding": f"{state}; {comparison}. This is not approval."}


def _cases(rng, count):
    for packet in rng.sample(tuple(PACKETS), count):
        plan, market, route, edition, *_ = PACKETS[packet]
        yield {
            "packet": packet,
            "route": route,
            "plan": plan,
            "market": market,
            "edition": str(edition + 1),
            "document": rng.choice(RULES[route]),
        }


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


PACKET = Parameter(("packet", "transfer_file"))
ROUTE = Parameter(("route", "ownership_change"))
PREVIEW = Call("preview", packet="{packet}", route="{route}")

SCHEMA = Schema(
    id="appliance_warranty_transfer_evidence_scope",
    tools=(
        Tool(
            "preview",
            ("preview_transfer_checklist", "scope_transfer_evidence"),
            (
                "Draft a checklist from packet declarations and fictional terms; no application.",
                "Read the clause and listed evidence to preview missing transfer material.",
            ),
            (PACKET, ROUTE),
        ),
        Tool(
            "check",
            ("compare_transfer_intake", "verify_checklist_evidence"),
            (
                "Use a checklist receipt to compare declarations with the independent intake register.",
                "Verify claimed evidence against intake, without submitting or deciding approval.",
            ),
            (Parameter(("receipt", "checklist_token")),),
        ),
        Tool(
            "terms",
            ("read_transfer_clause", "lookup_route_policy"),
            (
                "Read the indexed transfer term for a route in one packet.",
                "Check fictional transferability terms without examining submitted evidence.",
            ),
            (PACKET, ROUTE),
        ),
        Tool(
            "inventory",
            ("list_packet_claims", "read_transfer_inventory"),
            (
                "List the packet's recorded age and attachment labels, not their validity.",
                "Read what the owner says is in the packet without classifying its eligibility.",
            ),
            (PACKET,),
        ),
        Tool(
            "evidence",
            ("read_intake_evidence_entry", "lookup_verified_transfer_document"),
            (
                "Read an intake observation for one named document, without assessing the full checklist.",
                "Find whether intake verified a specific piece of transfer evidence.",
            ),
            (PACKET, Parameter(("document", "evidence_label"))),
        ),
    ),
    tasks=(
        _task(
            "preview",
            (
                "Preview the evidence checklist for {route} in {packet}; don't verify or submit.",
                "For {packet}, scope the {route} paperwork only from the packet and terms.",
                "What would I need for {route} on {packet}? Checklist preview, no intake comparison.",
            ),
            "{result.checklist} Nothing submitted or approved.",
            PREVIEW,
        ),
        _task(
            "verify",
            (
                "For {packet} ({route}), prepare the checklist and cross-check it against intake. Don't apply.",
                "Independently verify the evidence behind the {route} checklist for {packet}. No submission.",
                "Can you scope {packet} for {route} and compare the claimed evidence with the intake record?",
            ),
            "Preview: {result.checklist} {intake.finding}",
            PREVIEW,
            Call("check", save_as="intake", receipt="{result.receipt}"),
        ),
        _task(
            "clause",
            (
                "Read only the {route} transfer clause in {packet} ({plan}, {market}, edition {edition}).",
                "Does the recorded term for {packet} ({plan}/{market} e{edition}) allow {route}? Don't assess documents.",
                "What does {packet}'s {plan} {market} edition {edition} say about {route} transferability?",
            ),
            "Policy wording: {result.clause}. That is not an approval.",
            Call("terms", packet="{packet}", route="{route}"),
        ),
        _task(
            "inventory",
            (
                "List the age and attachment labels in {packet}; don't assess eligibility.",
                "What was declared for {plan}/{market} in {packet}? I only want the packet inventory.",
                "Read what {packet} says it contains, including age, without verifying it.",
            ),
            "Listed attachments: {result.listed}; recorded age in months: {result.age_months}. Unverified.",
            Call("inventory", packet="{packet}"),
        ),
        _task(
            "named_evidence",
            (
                "In {packet}, check only whether intake verified the {document}.",
                "Look up the intake entry for {document} in {packet}; no eligibility review.",
                "Is there a verified intake record for {packet}'s {document}? Don't infer an approval.",
            ),
            "{document}: {result.entry}. No transfer decision made.",
            Call("evidence", packet="{packet}", document="{document}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "preview": (direct_case, _preview),
    "check": (direct_case, _check),
    "terms": (direct_case, _terms),
    "inventory": (direct_case, _inventory),
    "evidence": (direct_case, _evidence),
}
