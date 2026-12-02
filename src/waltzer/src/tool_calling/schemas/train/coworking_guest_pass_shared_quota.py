"""Apply one independently sufficient guest-pass allowance in a local ledger replay."""

from datetime import date, timedelta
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


BRANCHES = ("no_days", "wrong_scope", "too_short", "personal", "shared", "mismatch")


def _fixtures():
    rng = Random(220411)
    codes = iter(rng.sample(range(10000, 999999), 6 * 224 * 4))
    for branch in BRANCHES:
        for index in range(224):
            ticket, personal, shared, receipt = (str(next(codes)) for _ in range(4))
            start = date(2027, 1, 1) + timedelta(days=rng.randrange(240))
            site, other = rng.sample(("Alder", "Mica", "Juniper", "Moss"), 2)
            elapsed = sorted(rng.sample(range(5), rng.randrange(1, 4)))
            attended = (
                []
                if branch == "no_days"
                else [(start + timedelta(days=n)).isoformat() for n in elapsed]
            )
            cancelled = [(start + timedelta(days=max(elapsed) + 1)).isoformat()]
            scans = attended + (
                rng.choices(attended, k=rng.randrange(1, 3)) if attended else []
            )
            rng.shuffle(scans)
            visit = {"site": site, "checkins": scans, "cancelled": cancelled}
            days = len(attended)
            person = {
                "pass": personal,
                "site": site,
                "owner": "guest",
                "left": days + rng.randrange(5),
            }
            pool = {
                "pass": shared,
                "site": site,
                "owner": "host team",
                "left": days + rng.randrange(7),
            }
            if branch == "wrong_scope":
                person[("site", "owner")[index % 2]] = (other, "another guest")[
                    index % 2
                ]
                pool[("owner", "site")[index % 2]] = ("another team", other)[index % 2]
            elif branch == "too_short":
                if index % 3 == 0:
                    person["site"] = other
                else:
                    person["left"] = rng.randrange(days)
                pool["left"] = rng.randrange(days)
            elif branch == "shared" or (branch == "mismatch" and index % 2):
                key = ("owner", "site", "left")[index % 3]
                person[key] = {
                    "owner": "another guest",
                    "site": other,
                    "left": days - 1,
                }[key]
            if branch == "personal" or (branch == "mismatch" and index % 2 == 0):
                if index % 4 == 0:
                    pool["site"] = other
                elif index % 4 == 2:
                    pool["left"] = days - 1
            records = [person, pool]
            rng.shuffle(records)
            # The posted ledger is separate from the debit receipt; partial/extra posting is possible.
            posted = days if branch != "mismatch" else days + rng.choice((-1, 1))
            yield ticket, (branch, visit, records, receipt, posted)


BOOK = dict(_fixtures())
POSTINGS = {row[3]: row[4] for row in BOOK.values()}


def _visits(ticket):
    return BOOK[ticket][1]


def _allowances(ticket):
    return {"passes": BOOK[ticket][2]}


def _pick(site, records, days):
    for owner in ("guest", "host team"):
        for item in records:
            if item["owner"] == owner and item["site"] == site and item["left"] >= days:
                return item["pass"]
    return None


def _debit(ticket, allowance, days):
    _, visits, records, receipt, _ = BOOK[ticket]
    charge = len(set(visits["checkins"]))
    if (
        not charge
        or days != str(charge)
        or allowance != _pick(visits["site"], records, charge)
    ):
        return {"status": "rejected"}
    return {"receipt": receipt, "debited": charge}


def _posting(receipt):
    return {"posted": POSTINGS[receipt]}


def _policy(ticket):
    return {
        "site": BOOK[ticket][1]["site"],
        "rule": "One day per distinct checked-in local date; cancellations don't count. Match visit site and guest or host team. A pass must cover the whole visit. Prefer the guest pass when both qualify.",
    }


def _cases(rng, count, *, branch=None):
    pool = [
        ticket for ticket, row in BOOK.items() if branch is None or row[0] == branch
    ]
    for ticket in rng.sample(pool, count):
        _, visit, records, _, _ = BOOK[ticket]
        days = len(set(visit["checkins"]))
        yield {
            "ticket": ticket,
            "days": str(days),
            "allowance": _pick(visit["site"], records, days),
        }


TICKET = Parameter(("ticket", "visit_ref"))
VISITS = Call("visits", ticket="{ticket}", save_as="visit")
PASSES = Call("allowances", ticket="{ticket}", save_as="passes")
POLICY = Call("policy", ticket="{ticket}", save_as="policy")
DEBIT = Call(
    "debit",
    ticket="{ticket}",
    allowance="{allowance}",
    days="{days}",
    save_as="receipt",
)
POST = Call("posting", receipt="{receipt.receipt}", save_as="audit")
APPLY = User(
    (
        "Settle guest visit {ticket}. Count distinct checked-in dates only. Use one pass for the visit site that belongs to this guest or host team and covers all days, guest first if both fit. Verify any debit in the posted ledger.",
        "For {ticket}, use one allowance and confirm its posting, but only if it covers every checked-in date (one per date) and matches the site and guest or host team. Prefer the guest's pass if both work.",
        "Debit {ticket} only for unique check-in dates. Don't pool passes: use a site-matched guest or host-team allowance with enough days, guest preferred. Compare the receipt with the ledger afterward.",
    )
)


def _settle(branch):
    trace = (APPLY, VISITS)
    if branch == "no_days":
        reply = "There are no checked-in days. I didn't debit a pass."
    else:
        trace += (PASSES,)
        if branch == "wrong_scope":
            reply = "{days} chargeable days at {visit.site}, but neither pass matches both the holder and site requirements. No debit."
        elif branch == "too_short":
            reply = "{days} chargeable days at {visit.site}, but no matching pass covers them in full. I didn't combine balances or debit anything."
        else:
            trace += (DEBIT, POST)
            if branch == "mismatch":
                reply = "Pass {allowance}: receipt says {receipt.debited} days, but the ledger shows {audit.posted}. The posting doesn't reconcile; I didn't retry."
            else:
                reply = "Pass {allowance} was debited {receipt.debited} days, and the ledger independently shows {audit.posted}."
    return Task(
        branch, (trace + (Assistant((reply,)),),), partial(_cases, branch=branch)
    )


SCHEMA = Schema(
    "coworking_guest_pass_shared_quota",
    (
        Tool(
            "visits",
            ("guest_checkins", "visit_dates"),
            (
                "Read local check-in and cancellation dates.",
                "Show recorded guest attendance dates.",
            ),
            (TICKET,),
        ),
        Tool(
            "allowances",
            ("pass_balances", "visit_allowances"),
            (
                "List pass holders, sites and balances.",
                "Read guest and shared allowance records.",
            ),
            (TICKET,),
        ),
        Tool(
            "policy",
            ("guest_day_rules", "allowance_policy"),
            (
                "Read guest pass charging and priority rules.",
                "Find the visit site's allowance policy.",
            ),
            (TICKET,),
        ),
        Tool(
            "debit",
            ("debit_guest_pass", "spend_pass_days"),
            (
                "Debit one allowance for the given days.",
                "Charge visit days to one pass and issue a receipt.",
            ),
            (
                TICKET,
                Parameter(("allowance", "pass_ref")),
                Parameter(("days", "charge_days")),
            ),
        ),
        Tool(
            "posting",
            ("read_pass_posting", "lookup_guest_debit"),
            (
                "Read independently posted days for a receipt.",
                "Look up the ledger entry by debit receipt.",
            ),
            (Parameter(("receipt", "debit_ref")),),
        ),
    ),
    tuple(_settle(branch) for branch in BRANCHES)
    + (
        Task(
            "attendance",
            (
                (
                    User(
                        (
                            "What check-ins and cancellations are recorded for {ticket}? No charges.",
                            "Pull the attendance evidence for guest visit {ticket}, not the balance.",
                            "Show the raw visit dates behind {ticket} without debiting.",
                        )
                    ),
                    VISITS,
                    Assistant(
                        (
                            "At {visit.site}, check-ins: {visit.checkins}; cancellations: {visit.cancelled}. That's {days} distinct checked-in days. No debit.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "balances",
            (
                (
                    User(
                        (
                            "Which pass records are on {ticket}? I'm not approving a charge.",
                            "List holders, sites and remaining days for both allowances on {ticket}.",
                            "Show the balances attached to {ticket}; leave them alone.",
                        )
                    ),
                    PASSES,
                    Assistant(
                        (
                            "Allowance records: {passes.passes}. I didn't spend any days.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rules",
            (
                (
                    User(
                        (
                            "What is the charging rule for the site on guest visit {ticket}?",
                            "Read the policy behind guest pass charges for {ticket}, no payment.",
                            "How does the site handling {ticket} choose between pass allowances?",
                        )
                    ),
                    POLICY,
                    Assistant(("At {policy.site}: {policy.rule}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("visits", _visits),
        ("allowances", _allowances),
        ("policy", _policy),
        ("debit", _debit),
        ("posting", _posting),
    )
}
