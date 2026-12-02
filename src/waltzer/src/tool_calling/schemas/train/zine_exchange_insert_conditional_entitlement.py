"""Reconcile issue-specific insert entitlements in a fictional zine exchange."""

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


OUTCOMES = ("rule_scope", "declined", "consent_scope", "short", "picked", "discrepancy")


def _tickets():
    rng = Random(92031)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(OUTCOMES) * 240 * 11))
    for outcome in OUTCOMES:
        for _ in range(240):
            (
                ticket,
                issue,
                other,
                rule,
                consent,
                stock,
                pick,
                audit,
                insert,
                alternate,
                row,
            ) = (f"{ref:06x}" for ref in (next(refs) for _ in range(11)))
            qty = rng.randint(2, 5)
            rule_issue = other if outcome == "rule_scope" else issue
            consent_issue = other if outcome == "consent_scope" else issue
            choice = "declined" if outcome == "declined" else "opted in"
            free = rng.randrange(qty) if outcome == "short" else qty + rng.randrange(5)
            split = rng.randint(0, free)
            bins = [
                f"{issue}/{insert}: {split}",
                f"{issue}/{insert}: {free - split}",
                f"{other}/{insert}: {rng.randint(2, 9)}",
                f"{issue}/{alternate}: {rng.randint(2, 9)}",
            ]
            rng.shuffle(bins)
            observed = qty + rng.choice((-1, 1)) if outcome == "discrepancy" else qty
            yield (
                ticket,
                (
                    outcome,
                    issue,
                    {
                        "ref": rule,
                        "issue": rule_issue,
                        "insert": insert,
                        "qty": qty,
                        "condition": "issue opt-in",
                    },
                    {"ref": consent, "issue": consent_issue, "choice": choice},
                    {"ref": stock, "free by issue/insert": "; ".join(bins)},
                    free,
                    pick,
                    {"roll": audit, "entry": row, "counted": observed},
                ),
            )


TICKETS = dict(_tickets())


def _rule(ticket):
    return TICKETS[ticket][2]


def _consent(ticket):
    return TICKETS[ticket][3]


def _stock(ticket):
    return TICKETS[ticket][4]


def _pick(ticket, rule_ref, consent_ref, stock_ref, quantity):
    _, issue, rule, consent, stock, free, pick, _ = TICKETS[ticket]
    if (
        (rule_ref, consent_ref, stock_ref)
        != (rule["ref"], consent["ref"], stock["ref"])
        or rule["issue"] != issue
        or consent["issue"] != issue
        or consent["choice"] != "opted in"
        or quantity != str(rule["qty"])
        or free < rule["qty"]
    ):
        return {"status": "not picked"}
    return {"pick": pick, "booked": rule["qty"]}


def _tally(pick_ref):
    return TALLIES[pick_ref]


TALLIES = {entry[6]: entry[7] for entry in TICKETS.values()}


def _cases(rng, count, *, outcome=None):
    pool = [
        ticket
        for ticket, entry in TICKETS.items()
        if outcome is None or entry[0] == outcome
    ]
    for ticket in rng.sample(pool, count):
        _, issue, rule, _, _, free, _, _ = TICKETS[ticket]
        yield {
            "ticket": ticket,
            "issue": issue,
            "rule_issue": rule["issue"],
            "insert": rule["insert"],
            "free": free,
        }


TICKET = Parameter(("ticket", "packet_ref"))
RULE = Call("rule", ticket="{ticket}", save_as="rule")
CONSENT = Call("consent", ticket="{ticket}", save_as="consent")
STOCK = Call("stock", ticket="{ticket}", save_as="stock")
PICK = Call(
    "pick",
    ticket="{ticket}",
    rule_ref="{rule.ref}",
    consent_ref="{consent.ref}",
    stock_ref="{stock.ref}",
    quantity="{rule.qty}",
    save_as="pick",
)
TALLY = Call("tally", pick_ref="{pick.pick}", save_as="tally")
FILL = User(
    (
        "Ticket {ticket} is for issue {issue}. Pick the full insert allowance only if the rule and opt-in cover that issue and stock can fill it. Check the pick against the packing tally.",
        "For {ticket}, fill the insert allocation for {issue} only with a matching rule, affirmative issue consent and enough exact stock. If picked, compare to the packer's count.",
        "Can you book the inserts for {ticket}, issue {issue}? No partial picks, cross-issue rules or borrowed consent. Reconcile any booking with the separate packing tally.",
    )
)


def _conditional(outcome):
    trace = (FILL, RULE)
    if outcome != "rule_scope":
        trace += (CONSENT,)
    if outcome in ("short", "picked", "discrepancy"):
        trace += (STOCK,)
    if outcome in ("picked", "discrepancy"):
        trace += (PICK, TALLY)
    reply = {
        "rule_scope": "The rule is for {rule.issue}, not {issue}; no pick.",
        "declined": "The issue preference says declined. No insert pick for {issue}.",
        "consent_scope": "The opt-in covers {consent.issue}, not {issue}; nothing picked.",
        "short": "Only {free} exact inserts are free for {issue}; the rule grants {rule.qty}. No partial pick.",
        "picked": "Pick {pick.pick} booked {pick.booked}; packing roll {tally.roll} counted the same {tally.counted}.",
        "discrepancy": "Pick {pick.pick} booked {pick.booked}, but roll {tally.roll} counted {tally.counted}. The pick is recorded, not verified.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="zine_exchange_insert_conditional_entitlement",
    offer_all_tools=True,
    tools=(
        Tool(
            "rule",
            ("read_insert_rule", "get_allocation_policy"),
            (
                "Read the issue, insert and quantity governed by a ticket rule.",
                "Fetch the ticket's insert allowance and opt-in condition.",
            ),
            (TICKET,),
        ),
        Tool(
            "consent",
            ("read_insert_opt_in", "lookup_issue_preference"),
            (
                "Read the member's insert choice and the issue it covers.",
                "Fetch ticket consent with its issue scope.",
            ),
            (TICKET,),
        ),
        Tool(
            "stock",
            ("list_free_insert_bins", "read_insert_inventory"),
            (
                "List free insert counts by exact issue and design.",
                "Read the issue/insert quantities from the stock snapshot.",
            ),
            (TICKET,),
        ),
        Tool(
            "pick",
            ("book_insert_pick", "record_packet_pick"),
            (
                "Book a full pick with matching rule, consent and stock references.",
                "Record the entitled quantity using rule, preference and inventory evidence.",
            ),
            (
                TICKET,
                Parameter(("rule_ref", "policy_ref")),
                Parameter(("consent_ref", "choice_ref")),
                Parameter(("stock_ref", "inventory_ref")),
                Parameter(("quantity", "count")),
            ),
        ),
        Tool(
            "tally",
            ("read_packing_tally", "lookup_pack_roll"),
            (
                "Read the separately logged physical pack count for a pick.",
                "Fetch the independent packing roll entry by pick reference.",
            ),
            (Parameter(("pick_ref", "booking_ref")),),
        ),
    ),
    tasks=(
        *(_conditional(outcome) for outcome in OUTCOMES),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "What insert allowance and condition are written against {ticket}? Just the rule.",
                            "Read the nominal insert rule for {ticket}; which issue and quantity does it cover?",
                            "For {ticket}, quote the policy scope and amount without booking anything.",
                        )
                    ),
                    RULE,
                    Assistant(
                        (
                            "Issue {rule.issue}: {rule.qty} of insert {rule.insert}, with issue opt-in.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preference_only",
            (
                (
                    User(
                        (
                            "What insert preference is on {ticket}, and for which issue? Don't pick anything.",
                            "Check only the recorded opt-in choice on {ticket}, including its scope.",
                            "Tell me whether the member accepted inserts on {ticket} and what issue that choice names.",
                        )
                    ),
                    CONSENT,
                    Assistant(
                        ("The preference for {consent.issue} says {consent.choice}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory_only",
            (
                (
                    User(
                        (
                            "How many free inserts {insert} for issue {issue} are in the bins for {ticket}? No pick.",
                            "Total design {insert} for issue {issue} from {ticket}'s inventory only.",
                            "At {ticket}, sum free stock for exactly {issue}/{insert}; ignore other pairs.",
                        )
                    ),
                    STOCK,
                    Assistant(
                        ("There are {free} free inserts {insert} for issue {issue}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("rule", _rule),
        ("consent", _consent),
        ("stock", _stock),
        ("pick", _pick),
        ("tally", _tally),
    )
}
