"""Resolve nonprofit rate eligibility from the designated party's fictional file."""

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

OUTCOMES = ("posted", "lag", "unverified", "period", "missing", "unchanged")
NAMES = (
    "Aster",
    "Birch",
    "Clover",
    "Dune",
    "Elm",
    "Flint",
    "Grove",
    "Hazel",
    "Ibis",
    "Juniper",
    "Kite",
    "Larch",
)
ROLES = ("organizer", "beneficiary")


def _rate(evidence):
    return "nonprofit" if evidence["nonprofit"] else "standard"


def _fixtures():
    rng = Random(68239)
    size = 192 * len(OUTCOMES)
    keys = iter(rng.sample(range(0x10000), size))
    receipts = iter(rng.sample(range(0x10000), size))
    rows, pools = {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(192):
            key = f"N{next(keys):04X}"
            parties = dict(zip(ROLES, rng.sample(NAMES, 2)))
            basis = rng.choice(ROLES)
            quarter = rng.randrange(1, 5)
            period = f"2026-Q{quarter}"
            control = parties[basis]
            evidence = {
                name: {
                    "status": "verified",
                    "period": period,
                    "nonprofit": rng.choice((True, False)),
                }
                for name in parties.values()
            }
            current = _rate(evidence[control])
            old = (
                current
                if outcome == "unchanged"
                else ("standard" if current == "nonprofit" else "nonprofit")
            )
            nonprofit_register = {
                name for name, record in evidence.items() if record["nonprofit"]
            }
            invoice = (
                ("nonprofit" if control in nonprofit_register else "standard")
                if outcome == "posted"
                else old
            )
            if outcome == "missing":
                del evidence[control]
            elif outcome == "period":
                evidence[control]["period"] = f"2026-Q{quarter % 4 + 1}"
            elif outcome == "unverified":
                evidence[control]["status"] = "provisional"
            rows[key] = {
                "booking": {**parties, "basis": basis, "period": period, "rate": old},
                "evidence": evidence,
                "invoice": invoice,
                "receipt": f"{next(receipts):04X}",
            }
            pools[outcome].append(key)
    return rows, pools


ROWS, POOLS = _fixtures()


def _booking(booking):
    return ROWS[booking]["booking"]


def _evidence(booking, party):
    return ROWS[booking]["evidence"].get(party, {"status": "not filed"})


def _basis(booking):
    return {"basis": _booking(booking)["basis"]}


def _invoice(booking):
    return {"rate": ROWS[booking]["invoice"]}


def _post(booking, rate):
    account = _booking(booking)
    evidence = _evidence(booking, account[account["basis"]])
    if evidence["status"] != "verified" or evidence["period"] != account["period"]:
        return {"status": "unsupported"}
    if rate != _rate(evidence) or rate == account["rate"]:
        return {"status": "not posted"}
    return {"receipt": ROWS[booking]["receipt"]}


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for booking in rng.sample(pool, count):
        account = _booking(booking)
        party = account[account["basis"]]
        record = _evidence(booking, party)
        fields = {
            "booking": booking,
            "party": party,
            "lookup": account[rng.choice(ROLES)],
        }
        if "nonprofit" in record:
            fields["new_rate"] = _rate(record)
        yield fields


REQUEST = User(
    (
        "Correct the rate for {booking} if needed. Use only verified, same-period evidence for the designated party. Check the invoice after any change.",
        "Fix {booking}'s rate only if the controlling party has verified evidence for the booking quarter. Confirm any posting in the invoice copy.",
        "For {booking}, use the booking's rate basis, not the other party. Require verified evidence for the same period; update a wrong rate and check the invoice.",
    )
)
BOOKING = Call("booking", booking="{booking}", save_as="account")
INVOICE = Call("invoice", booking="{booking}", save_as="invoice")
FINDINGS = {
    "posted": "Posted {new_rate} for the {account.basis} basis ({posting.receipt}); the invoice shows {invoice.rate}.",
    "lag": "Posted {new_rate} ({posting.receipt}), but the invoice shows {invoice.rate}. The change isn't verified.",
    "unverified": "No change: {party}, the {account.basis}, has only provisional evidence.",
    "period": "No change: {party}'s evidence covers {evidence.period}, not {account.period}.",
    "missing": "No change: no evidence is filed for {party}, the required {account.basis}. The other party can't substitute.",
    "unchanged": "Verified evidence for {party}, the {account.basis}, supports the existing {account.rate} rate. No change.",
}


def _reconcile(outcome):
    steps = (
        REQUEST,
        BOOKING,
        Call("evidence", booking="{booking}", party="{party}", save_as="evidence"),
    )
    if outcome in ("posted", "lag"):
        steps += (
            Call("post", booking="{booking}", rate="{new_rate}", save_as="posting"),
            INVOICE,
        )
    return Task(
        outcome,
        ((*steps, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


BOOKING_REF = Parameter(("booking", "booking_ref"))
SCHEMA = Schema(
    "makerspace_booking_nonprofit_rate_evidence",
    (
        Tool(
            "booking",
            ("read_booking_rate", "get_rate_account"),
            (
                "Read both parties, controlling role, quarter and current rate.",
                "Show booking parties and the account's rate basis and charge class.",
            ),
            (BOOKING_REF,),
        ),
        Tool(
            "evidence",
            ("read_party_rate_file", "get_nonprofit_evidence"),
            (
                "Read a party's filed nonprofit flag, period and verification status.",
                "Look up nonprofit evidence for the named party on a booking.",
            ),
            (BOOKING_REF, Parameter(("party", "party_name"))),
        ),
        Tool(
            "post",
            ("record_rate_class", "post_booking_rate"),
            (
                "Set rate to nonprofit for a verified nonprofit flag, else standard for a verified negative.",
                "Write nonprofit or standard from the controlling party's verified nonprofit status.",
            ),
            (BOOKING_REF, Parameter(("rate", "rate_class"))),
        ),
        Tool(
            "invoice",
            ("read_invoice_rate", "get_charge_copy"),
            (
                "Read rate class from the independent invoice copy.",
                "Show the rate on the exported invoice, not the booking account.",
            ),
            (BOOKING_REF,),
        ),
        Tool(
            "basis",
            ("read_rate_basis", "get_eligibility_role"),
            (
                "Read only the role that controls rate eligibility.",
                "Look up whether organizer or beneficiary determines the rate.",
            ),
            (BOOKING_REF,),
        ),
    ),
    (
        *(_reconcile(outcome) for outcome in OUTCOMES),
        _lookup(
            "booking",
            (
                "What rate is currently on the account for {booking}?",
                "Read {booking}'s posted booking rate and quarter; don't correct it.",
                "What's the booking ledger's rate class for {booking}, not the invoice rate?",
            ),
            BOOKING,
            "The booking shows {account.rate} for {account.period}.",
        ),
        _lookup(
            "evidence",
            (
                "Is {lookup}'s nonprofit documentation verified for {booking}?",
                "Read the filing status for {lookup} on {booking}. Don't apply a rate.",
                "On {booking}, what is the verification status of {lookup}'s evidence?",
            ),
            Call("evidence", booking="{booking}", party="{lookup}"),
            "The evidence status is {result.status}.",
        ),
        _lookup(
            "invoice",
            (
                "What rate does the exported invoice show for {booking}?",
                "Read {booking}'s invoice rate, not the rate account.",
                "Check the charge class in the invoice copy for {booking}, no updates.",
            ),
            INVOICE,
            "The invoice shows {invoice.rate}.",
        ),
        _lookup(
            "basis",
            (
                "For {booking}, whose eligibility counts: organizer or beneficiary?",
                "Read the designated role for the rate on {booking}, not the parties' evidence.",
                "Which role controls {booking}'s rate classification?",
            ),
            Call("basis", booking="{booking}"),
            "The rate basis is the {result.basis}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "booking": (direct_case, _booking),
    "evidence": (direct_case, _evidence),
    "post": (direct_case, _post),
    "invoice": (direct_case, _invoice),
    "basis": (direct_case, _basis),
}
