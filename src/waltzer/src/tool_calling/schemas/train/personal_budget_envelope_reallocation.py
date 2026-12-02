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


_PAIRS = (
    ("home", "travel"),
    ("transport", "gifts"),
    ("groceries", "school"),
    ("utilities", "repairs"),
)


def balances(plan):
    rng = Random(f"balances:{plan}")
    source, destination = rng.choice(_PAIRS)
    return {
        "source": source,
        "destination": destination,
        "balance": str(rng.randrange(70, 401)),
        "dest_balance": str(rng.randrange(0, 161)),
    }


def commitments(plan):
    rng = Random(f"commitments:{plan}")
    first, second, settled = (rng.randrange(15, 90) for _ in range(3))
    pending = [f"C1:{first}"] if rng.randrange(5) else []
    if pending and rng.randrange(2):
        pending.append(pending[0])
    if rng.randrange(3):
        pending.append(f"C2:{second}")
    return {"open": ",".join(pending) or "none", "posted": f"C3:{settled}"}


def _available(balance, outstanding):
    holds = (
        dict(row.split(":") for row in outstanding.split(","))
        if outstanding != "none"
        else {}
    )
    return max(0, int(balance) - sum(map(int, holds.values())))


def preview(balance, outstanding, amount):
    free = _available(balance, outstanding)
    amount = int(amount)
    finding = "fits" if 0 < amount <= free else "does not fit"
    return {"free": str(free), "finding": finding}


def transfer(plan, source, destination, amount):
    sheet = balances(plan)
    amount = int(amount)
    if (source, destination) != (sheet["source"], sheet["destination"]) or not (
        0 < amount <= _available(sheet["balance"], commitments(plan)["open"])
    ):
        return "No transfer recorded: route or available funds did not pass the guard."
    return (
        f"Moved ${amount} from {source} to {destination}. Balances: "
        f"{source} ${int(sheet['balance']) - amount}, {destination} ${int(sheet['dest_balance']) + amount}."
    )


def _transfer_slip(transfer_ref):
    rng = Random(f"slip:{transfer_ref}")
    source, destination = rng.choice(_PAIRS)
    return source, destination, str(rng.randrange(10, 101))


def journal(transfer_ref):
    source, destination, amount = _transfer_slip(transfer_ref)
    pattern = Random(f"journal:{transfer_ref}").randrange(5)
    if pattern == 2:
        return {"debit": "missing", "credit": "missing"}
    credit = str(int(amount) * 2) if pattern == 3 else amount
    debit = str(int(amount) * 2) if pattern == 4 else amount
    return {"debit": f"{source}:{debit}", "credit": f"{destination}:{credit}"}


def cases(rng, count):
    for _ in range(count):
        plan = f"BE-{rng.randrange(10000, 100000)}"
        sheet = balances(plan)
        free = _available(sheet["balance"], commitments(plan)["open"])
        amount = rng.choice(
            (
                max(1, free - rng.randrange(12)),
                max(1, free),
                free + rng.randrange(1, 51),
            )
        )
        yield {
            "plan": plan,
            "source": sheet["source"],
            "destination": sheet["destination"],
            "amount": str(amount),
        }


def _conditional_move_cases(rng, count, fits):
    while count:
        plan = f"BE-{rng.randrange(10000, 100000)}"
        sheet = balances(plan)
        amount = rng.randint(1, int(sheet["balance"]))
        free = _available(sheet["balance"], commitments(plan)["open"])
        if (amount <= free) == fits:
            yield {
                "plan": plan,
                "source": sheet["source"],
                "destination": sheet["destination"],
                "amount": str(amount),
            }
            count -= 1


def transfer_cases(rng, count):
    yield from _conditional_move_cases(rng, count, fits=True)


def blocked_transfer_cases(rng, count):
    yield from _conditional_move_cases(rng, count, fits=False)


def audit_cases(rng, count):
    for _ in range(count):
        ref = f"BT-{rng.randrange(10000, 100000)}"
        source, destination, amount = _transfer_slip(ref)
        posted = journal(ref)
        if posted["debit"] == "missing":
            finding = "No posting was found for that reference; the slip alone is not proof it moved"
        elif posted == {
            "debit": f"{source}:{amount}",
            "credit": f"{destination}:{amount}",
        }:
            finding = "Both postings match one transfer; don't enter it again"
        else:
            finding = "The postings don't match the slip on both sides; don't enter another transfer"
        yield {
            "transfer_ref": ref,
            "source": source,
            "destination": destination,
            "amount": amount,
            "finding": finding,
        }


_SHEET = Call("balances", save_as="sheet", plan="{plan}")
_HOLDS = Call("commitments", save_as="holds", plan="{plan}")
_PREVIEW = Call(
    "preview",
    save_as="check",
    balance="{sheet.balance}",
    outstanding="{holds.open}",
    amount="{amount}",
)
_AUTHORIZED_MOVE = User(
    (
        "If it fits after holds, move ${amount} from {source} to {destination} in {plan} now.",
        "In {plan}, transfer ${amount} from {source} into {destination} once, provided all open expenses stay covered.",
        "I approve a ${amount} move from {source} to {destination} for {plan}. Check the holds first; apply only if safe.",
    )
)

SCHEMA = Schema(
    id="personal_budget_envelope_reallocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "balances",
            ("read_envelope_balances", "lookup_budget_sheet"),
            (
                "Show balances after posted entries, before pending holds.",
                "Read both current envelope balances net of posted spending.",
            ),
            (Parameter(("plan", "budget_ref")),),
        ),
        Tool(
            "commitments",
            ("read_expense_holds", "list_envelope_commitments"),
            (
                "Read source holds as ID:USD, separated into open and posted.",
                "Show pending and already-posted source commitments; IDs can repeat.",
            ),
            (Parameter(("plan", "budget_ref")),),
        ),
        Tool(
            "preview",
            ("preview_envelope_move", "check_transfer_capacity"),
            (
                "Subtract open holds once per ID from the posted balance; check the requested amount.",
                "Estimate safe transfer capacity without recording a move.",
            ),
            (
                Parameter(("balance", "posted_balance")),
                Parameter(("outstanding", "open_holds")),
                Parameter(("amount", "move_usd")),
            ),
        ),
        Tool(
            "transfer",
            ("record_envelope_transfer", "apply_guarded_move"),
            (
                "Record one authorized move only if open commitments remain covered.",
                "Debit source and credit destination once, subject to the current balance guard.",
            ),
            (
                Parameter(("plan", "budget_ref")),
                Parameter(("source", "from_envelope")),
                Parameter(("destination", "to_envelope")),
                Parameter(("amount", "move_usd")),
            ),
        ),
        Tool(
            "journal",
            ("read_transfer_journal", "lookup_posted_move"),
            (
                "Read actual debit and credit by transfer reference.",
                "Find both ledger postings for a prior move, as envelope:USD.",
            ),
            (Parameter(("transfer_ref", "move_id")),),
        ),
    ),
    tasks=(
        Task(
            "posted_balances",
            (
                (
                    User(
                        (
                            "Show the current posted balances for budget {plan}, before open holds.",
                            "For {plan}, which two envelope balances are on the sheet? Don't simulate a transfer.",
                            "Pull the current balances after booked spending for {plan}; I only need the sheet values.",
                        )
                    ),
                    _SHEET,
                    Assistant(
                        (
                            "Posted balances: {sheet.source} ${sheet.balance}; {sheet.destination} ${sheet.dest_balance}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "commitment_status",
            (
                (
                    User(
                        (
                            "Which source commitments in {plan} are still open and which are already posted?",
                            "Show the holds on plan {plan}, separating pending expenses from posted ones.",
                            "I need the expense commitment IDs and amounts for the source envelope in {plan}; no transfer.",
                        )
                    ),
                    _HOLDS,
                    Assistant(
                        (
                            "Open (ID:USD): {holds.open}. Already posted: {holds.posted}. Repeated IDs are the same commitment.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "move_preview",
            (
                (
                    User(
                        (
                            "Would moving ${amount} from {source} to {destination} fit in {plan} after holds? Don't move it.",
                            "Preview ${amount} from {source} into {destination} under {plan}. Leave all balances alone.",
                            "In {plan}, is there room for ${amount} from {source} to {destination} without touching committed money? Quote only.",
                        )
                    ),
                    _SHEET,
                    _HOLDS,
                    _PREVIEW,
                    Assistant(
                        (
                            "${check.free} is free after counting each open hold once. The ${amount} move {check.finding}. "
                            "Posted expenses are already in the balance. Nothing moved.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "authorized_move",
            (
                (
                    _AUTHORIZED_MOVE,
                    _SHEET,
                    _HOLDS,
                    _PREVIEW,
                    Call(
                        "transfer",
                        plan="{plan}",
                        source="{sheet.source}",
                        destination="{sheet.destination}",
                        amount="{amount}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            transfer_cases,
            case_count=88,
        ),
        Task(
            "authorized_move_blocked",
            (
                (
                    _AUTHORIZED_MOVE,
                    _SHEET,
                    _HOLDS,
                    _PREVIEW,
                    Assistant(
                        (
                            "Nothing moved. {sheet.source} has ${check.free} free after open holds, "
                            "so the requested ${amount} transfer to {sheet.destination} would not fit.",
                        )
                    ),
                ),
            ),
            blocked_transfer_cases,
            case_count=87,
        ),
        Task(
            "move_intake",
            (
                (
                    User(
                        (
                            "I'm thinking about shifting some money in {plan}. Start by showing the envelope balances.",
                            "I might rebalance {plan}; show me the current sheet while I decide how much.",
                            "Before I decide on a move for {plan}, what are the balances in the two envelopes?",
                        )
                    ),
                    _SHEET,
                    Assistant(
                        (
                            "{sheet.source} has ${sheet.balance} posted and {sheet.destination} has ${sheet.dest_balance}. "
                            "Nothing moved. What amount and direction do you want to consider?",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "prior_move_audit",
            (
                (
                    User(
                        (
                            "My slip {transfer_ref} says ${amount} from {source} to {destination}. Verify both ledger postings; don't enter it again.",
                            "Before counting slip {transfer_ref}, check whether the journal shows ${amount} out of {source} into {destination}.",
                            "Match the records for {transfer_ref} to the slip: ${amount}, {source} to {destination}. Read only.",
                        )
                    ),
                    Call("journal", transfer_ref="{transfer_ref}"),
                    Assistant(
                        (
                            "Journal debit: {result.debit}; credit: {result.credit}. {finding}.",
                        )
                    ),
                ),
            ),
            audit_cases,
        ),
    ),
)

SIMULATIONS = {
    "balances": (direct_case, balances),
    "commitments": (direct_case, commitments),
    "preview": (direct_case, preview),
    "transfer": (direct_case, transfer),
    "journal": (direct_case, journal),
}
