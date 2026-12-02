from hashlib import blake2s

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


PEOPLE = ("Asha", "Ben", "Cleo", "Diego", "Inez", "Noor", "Pavel", "Rosa")


def _bill(bill):
    charge_seed, credit_seed, paid_seed, payer_seed = blake2s(
        bill.encode(), digest_size=4
    ).digest()
    charge = 65 + charge_seed % 151
    credit = 5 + credit_seed % 19
    paid = 20 + paid_seed % 51
    balance = charge - credit - paid
    return {
        "charge": charge,
        "vendor_credit": credit,
        "partial_payment": paid,
        "due": max(balance, 0),
        "overpayment_credit": max(-balance, 0),
        "posted_payer": PEOPLE[payer_seed % len(PEOPLE)],
        "payment_ref": f"P-{int(bill[2:]) * 7 + 31}",
    }


def _receipt(payment):
    bill = f"B-{(int(payment[2:]) - 31) // 7}"
    ledger = _bill(bill)
    amount_seed, delta_seed, match_seed, payer_seed = blake2s(
        payment.encode(), digest_size=4
    ).digest()
    amount = ledger["partial_payment"]
    if amount_seed % 4 == 0:
        amount += 1 + delta_seed % 5
    payer = ledger["posted_payer"]
    if match_seed % 3 != 0:
        payer = PEOPLE[
            (PEOPLE.index(payer) + 1 + payer_seed % (len(PEOPLE) - 1)) % len(PEOPLE)
        ]
    return {"bill": bill, "amount": amount, "settled_payer": payer}


def _credit(bill):
    reasons = ("duplicate fee", "service outage", "rate correction")
    reason = reasons[blake2s(bill.encode(), digest_size=1).digest()[0] % len(reasons)]
    return f"Vendor memo: ${_bill(bill)['vendor_credit']} for {reason}; not a household payment."


def _compare(bill, payment):
    ledger = _bill(bill)
    bank = _receipt(payment)
    if bank["bill"] != bill or ledger["payment_ref"] != payment:
        return "This is not the receipt linked to the ledger entry."
    if bank["amount"] != ledger["partial_payment"]:
        return f"Ledger: {ledger['posted_payer']} (${ledger['partial_payment']}); bank: {bank['settled_payer']} (${bank['amount']}). The amounts differ."
    return f"Ledger: {ledger['posted_payer']}; settled receipt: {bank['settled_payer']}; amount: ${bank['amount']}."


def _correct(bill, payment, payer):
    ledger = _bill(bill)
    bank = _receipt(payment)
    if (
        bank["bill"] != bill
        or ledger["payment_ref"] != payment
        or bank["amount"] != ledger["partial_payment"]
        or bank["settled_payer"] != payer
    ):
        return "Correction refused: receipt and ledger evidence do not match."
    if payer == ledger["posted_payer"]:
        return "No correction needed."
    return (
        f"Moved the ${bank['amount']} payment to {payer}. "
        f"Balance unchanged: ${ledger['due']} due, ${ledger['overpayment_credit']} overpayment credit."
    )


def _reconciliation(bill, payment):
    ledger = _bill(bill)
    bank = _receipt(payment)
    if ledger["partial_payment"] != bank["amount"]:
        return "amount_mismatch"
    if ledger["posted_payer"] == bank["settled_payer"]:
        return "payer_matches"
    return "correct_payer"


def _sample(rng, count, outcome=None):
    for _ in range(count):
        while True:
            number = rng.randrange(1200, 9800)
            bill, payment = f"B-{number}", f"P-{number * 7 + 31}"
            if outcome is None or _reconciliation(bill, payment) == outcome:
                yield {"bill": bill, "payment": payment}
                break


def _cases(rng, count):
    return _sample(rng, count)


def _different_payer(rng, count):
    return _sample(rng, count, "correct_payer")


def _same_payer(rng, count):
    return _sample(rng, count, "payer_matches")


def _different_amount(rng, count):
    return _sample(rng, count, "amount_mismatch")


BILL = Parameter(("bill", "bill_ref"))
PAYMENT = Parameter(("payment", "receipt_ref"))
REPAIR = User(
    (
        "For {bill}, fix the partial payment's payer only if the settled receipt matches the amount and shows someone else.",
        "Reconcile who paid {bill}. If the receipt is for the same amount but disagrees on who paid, correct the payer only.",
        "Check {bill}'s partial payment against the linked bank receipt. Update the payer if the amounts agree and the names differ.",
    )
)
READ_BILL = Call("bill", save_as="ledger", bill="{bill}")
READ_RECEIPT = Call("receipt", save_as="bank", payment="{ledger.payment_ref}")

SCHEMA = Schema(
    id="household_shared_bill_correction",
    offer_all_tools=True,
    tools=(
        Tool(
            "bill",
            ("read_shared_bill", "get_household_ledger"),
            (
                "Show charge, vendor credit, payment, amount due and overpayment credit.",
                "Read a bill's ledger and linked partial payment.",
            ),
            (BILL,),
        ),
        Tool(
            "credit",
            ("read_credit_memo", "lookup_vendor_adjustment"),
            (
                "Read the vendor's reason and amount for a bill credit.",
                "Find the vendor credit memo, not the household payment.",
            ),
            (BILL,),
        ),
        Tool(
            "receipt",
            ("read_settled_receipt", "lookup_bank_payment"),
            (
                "Read a settled receipt's payer, bill and amount.",
                "Look up who actually paid on a bank receipt.",
            ),
            (PAYMENT,),
        ),
        Tool(
            "compare",
            ("audit_posted_payment", "compare_bill_to_receipt"),
            (
                "Compare a ledger entry with a specified receipt without editing either.",
                "Report payment evidence from ledger and bank side by side.",
            ),
            (BILL, PAYMENT),
        ),
        Tool(
            "correct",
            ("correct_payment_payer", "reassign_posted_payment"),
            (
                "Update only the payer on a bill using a matching settled receipt.",
                "Post a payer correction supported by a bank receipt; leave totals alone.",
            ),
            (BILL, PAYMENT, Parameter(("payer", "settled_by"))),
        ),
    ),
    tasks=(
        Task(
            "view_balance",
            (
                (
                    User(
                        (
                            "What's left on {bill} after the credit and partial payment?",
                            "Read me the charge, credit, partial payment and outstanding balance for {bill}.",
                            "How much of {bill} is still unpaid? Break out the two reductions.",
                        )
                    ),
                    READ_BILL,
                    Assistant(
                        (
                            "${ledger.charge} charge, ${ledger.vendor_credit} vendor credit, and ${ledger.partial_payment} paid. "
                            "${ledger.due} still due; ${ledger.overpayment_credit} in overpayment credit.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "credit_source",
            (
                (
                    User(
                        (
                            "Why did the vendor credit {bill}? I'm not asking about who paid.",
                            "Find the credit memo for {bill}; I want the reason and amount.",
                            "What is the vendor adjustment on {bill} for? Pull the memo.",
                        )
                    ),
                    Call("credit", bill="{bill}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "bank_source",
            (
                (
                    User(
                        (
                            "Who actually paid on the settled receipt {payment}?",
                            "Look up {payment} at the bank and tell me the payer and amount.",
                            "Read the bank receipt {payment}, not the payer from the household ledger.",
                        )
                    ),
                    Call("receipt", payment="{payment}"),
                    Assistant(
                        (
                            "{result.settled_payer} paid ${result.amount} toward {result.bill}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_sources",
            (
                (
                    User(
                        (
                            "Compare {bill} with settled receipt {payment}. Do not correct anything.",
                            "Audit the payer of {bill} against {payment}; I just want both names.",
                            "What do the ledger for {bill} and bank receipt {payment} say, side by side? No edits.",
                        )
                    ),
                    Call("compare", bill="{bill}", payment="{payment}"),
                    Assistant(("{result} Nothing changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_a",
            (
                (
                    REPAIR,
                    READ_BILL,
                    READ_RECEIPT,
                    Call(
                        "correct",
                        bill="{bill}",
                        payment="{ledger.payment_ref}",
                        payer="{bank.settled_payer}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _different_payer,
        ),
        Task(
            "reconcile_b",
            (
                (
                    REPAIR,
                    READ_BILL,
                    READ_RECEIPT,
                    Assistant(
                        (
                            "The ledger and receipt both name {bank.settled_payer} for the ${bank.amount} payment. No edit needed.",
                        )
                    ),
                ),
            ),
            _same_payer,
        ),
        Task(
            "reconcile_c",
            (
                (
                    REPAIR,
                    READ_BILL,
                    READ_RECEIPT,
                    Assistant(
                        (
                            "The ledger shows ${ledger.partial_payment}; the receipt is for ${bank.amount}. I left the payer unchanged because the amounts don't match.",
                        )
                    ),
                ),
            ),
            _different_amount,
        ),
        Task(
            "scope_check",
            (
                (
                    User(
                        (
                            "Can you fix {bill}? I can't tell whether it's the credit or the payment that's wrong.",
                            "Something's off with {bill}. I'm not sure which line should change.",
                            "Could you sort out {bill}? I haven't worked out whether it's the payer, credit or amount.",
                        )
                    ),
                    READ_BILL,
                    Assistant(
                        (
                            "{bill} shows a ${ledger.vendor_credit} credit and a ${ledger.partial_payment} payment by {ledger.posted_payer}. Which entry is wrong, and what should it say? Nothing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "bill": (direct_case, _bill),
    "credit": (direct_case, _credit),
    "receipt": (direct_case, _receipt),
    "compare": (direct_case, _compare),
    "correct": (direct_case, _correct),
}
