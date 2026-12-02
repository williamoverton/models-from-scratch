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


POLICIES = {"counter": "A", "mail": "B"}


def _rules(channel):
    return {
        "tie_first": POLICIES[channel],
        "method": "Split discount by gross price, floor shares, award spare cent by largest remainder; round line tax half up.",
    }


def _preview(amounts, line, tie_first):
    a, b, coupon, tax_bp = map(int, amounts.split("/"))
    off_a = off_b = 0
    if coupon:
        gross = a + b
        off_a, rem_a = divmod(coupon * a, gross)
        off_b, rem_b = divmod(coupon * b, gross)
        if off_a + off_b < coupon:
            if rem_a > rem_b or (rem_a == rem_b and tie_first == "A"):
                off_a += 1
            else:
                off_b += 1
    discount, price = (off_a, a) if line == "A" else (off_b, b)
    net = price - discount
    tax = (net * tax_bp + 5000) // 10000
    return {"discount": discount, "net": net, "tax": tax, "total": net + tax}


def _fixtures():
    rng = Random(134216)
    rows = {}
    for i, receipt in enumerate(rng.sample(range(10000, 99999), 384)):
        a = rng.randrange(600, 1700)
        b = a if rng.randrange(4) == 0 else rng.randrange(1100, 4100)
        coupon = rng.randrange(151, 800, 2)
        tax_bp = rng.choice((0, 625, 725, 875))
        amounts = f"{a}/{b}/{coupon}/{tax_bp}"
        channel = rng.choice(tuple(POLICIES))
        closed = (
            rng.choice(("already returned", "past return window")) if i % 2 == 1 else ""
        )
        # The old register has its own tax table. For a two-line purchase,
        # rounding A's exact share to the nearest cent gives its allocation;
        # the register assigns B whatever remains.
        old_tax = tax_bp + rng.choice((0, 0, 0, 175))
        old_a = (2 * a * coupon + a + b - (POLICIES[channel] == "B")) // (2 * (a + b))
        quotes = {
            line: (net * (10000 + old_tax) + 5000) // 10000
            for line, net in (("A", a - old_a), ("B", b - coupon + old_a))
        }
        rows[str(receipt)] = (amounts, channel, closed, quotes)
    return rows


RECEIPTS = _fixtures()


def _read(receipt):
    amounts, channel, closed, _ = RECEIPTS[receipt]
    result = {"amounts": amounts, "channel": channel, "status": closed or "returnable"}
    if not closed:
        result["tie_first"] = POLICIES[channel]
    return result


def _prior(receipt, line):
    return {"total": RECEIPTS[receipt][3][line]}


def _verify(calculated, recorded):
    delta = int(calculated) - int(recorded)
    return {"match": "matches" if delta == 0 else "differs from", "delta": delta}


def _cases(returnable=None):
    rows = tuple(
        (ref, amounts, channel)
        for ref, (amounts, channel, closed, _) in RECEIPTS.items()
        if returnable is None or returnable == (not closed)
    )

    def cases(rng, count):
        while count:
            batch = rng.sample(rows, min(count, len(rows)))
            for ref, amounts, channel in batch:
                yield {
                    "receipt": ref,
                    "amounts": amounts,
                    "channel": channel,
                    "line": rng.choice(("A", "B")),
                    "tie": POLICIES[channel],
                }
            count -= len(batch)

    return cases


REQUEST = User(
    (
        "On receipt {receipt}, estimate a return of line {line} only if still returnable; don't issue it.",
        "If receipt {receipt} can still be returned, what would just line {line} pay back? Quote only.",
        "For {receipt}, preview the amount back on {line} if the receipt is returnable. No refund.",
    )
)
QUOTE = Assistant(
    (
        "Line {line}: {result.discount}¢ discount, {result.net}¢ net, {result.tax}¢ tax. Estimated return: {result.total}¢; nothing issued.",
        "The proposed amount is {result.total}¢ ({result.net}¢ after the {result.discount}¢ discount, plus {result.tax}¢ tax).",
    )
)
RECEIPT = Parameter(("receipt", "sale_ticket"))
LINE = Parameter(("line", "return_item"))
READ = Call("receipt", save_as="sale", receipt="{receipt}")
SCHEMA = Schema(
    id="consumer_return_bundle_proration",
    offer_all_tools=True,
    tools=(
        Tool(
            "receipt",
            ("read_bundle_receipt", "bundle_sale_facts"),
            (
                "Read gross A/B cents, discount cents, tax bps, and return status.",
                "Fetch original bundle amounts and whether a quote is eligible.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "rules",
            ("read_proration_terms", "bundle_rounding_rules"),
            (
                "Read apportionment, tax rounding, and tie priority by channel.",
                "Get the channel's exact allocation policy.",
            ),
            (Parameter(("channel", "return_channel")),),
        ),
        Tool(
            "preview",
            ("estimate_line_return", "prorate_return_preview"),
            (
                "Quote one line; inputs are gross A/B cents, coupon cents, tax bps, and tie priority.",
                "Simulate partial return without issuing it. Amounts format: A/B/coupon/tax-bps.",
            ),
            (
                Parameter(("amounts", "bundle_amounts")),
                LINE,
                Parameter(("tie_first", "equal_remainder_priority")),
            ),
        ),
        Tool(
            "prior",
            ("read_saved_estimate", "register_quote_snapshot"),
            (
                "Read the previously recorded quote for one line.",
                "Look up the old register estimate, not a new return.",
            ),
            (RECEIPT, LINE),
        ),
        Tool(
            "verify",
            ("reconcile_return_quotes", "compare_return_estimates"),
            (
                "Compare a computed total and an observed total in cents.",
                "Report whether a new and saved quote agree, with signed delta.",
            ),
            (
                Parameter(("calculated", "new_cents")),
                Parameter(("recorded", "saved_cents")),
            ),
        ),
    ),
    tasks=(
        Task(
            "eligible_preview",
            (
                (
                    REQUEST,
                    READ,
                    Call(
                        "preview",
                        amounts="{sale.amounts}",
                        line="{line}",
                        tie_first="{sale.tie_first}",
                    ),
                    QUOTE,
                ),
            ),
            _cases(True),
        ),
        Task(
            "ineligible_preview",
            (
                (
                    REQUEST,
                    READ,
                    Assistant(
                        (
                            "No estimate for line {line}: the receipt is marked {sale.status}.",
                            "I didn't calculate a return: receipt {receipt} is {sale.status}.",
                        )
                    ),
                ),
            ),
            _cases(False),
        ),
        Task(
            "inspect_bundle",
            (
                (
                    User(
                        (
                            "Read the gross lines, discount and tax inputs for {receipt}; don't price a return.",
                            "Transcribe the bundle's original amounts on {receipt}, including the tax rate.",
                            "I need the recorded split inputs for {receipt}, not an estimate.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "{sale.amounts}: gross A/B cents, discount cents, and tax basis points.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "read_policy",
            (
                (
                    User(
                        (
                            "How are bundle discounts and tax rounded for {channel} returns?",
                            "Give the exact proration terms at the {channel} channel and who wins a remainder tie.",
                            "For {channel}, how is a spare discount cent assigned on a partial return?",
                        )
                    ),
                    Call("rules", channel="{channel}"),
                    Assistant(
                        ("{result.method} Equal remainders go to {result.tie_first}.",)
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "manual_preview",
            (
                (
                    User(
                        (
                            "Offline quote for line {line}: gross A/B, coupon and tax bps = {amounts}. Ties to {tie}.",
                            "Estimate only {line} from {amounts} (gross A/B cents, coupon cents, tax bps), tie winner {tie}.",
                            "Use A/B/coupon/tax-bps {amounts}, priority {tie} on a tie. What would return of {line} pay?",
                        )
                    ),
                    Call(
                        "preview", amounts="{amounts}", line="{line}", tie_first="{tie}"
                    ),
                    QUOTE,
                ),
            ),
            _cases(),
        ),
        Task(
            "read_saved",
            (
                (
                    User(
                        (
                            "What quote was saved for line {line} on {receipt}? No fresh preview.",
                            "Find the old register estimate for {receipt}, line {line}.",
                            "Read, don't recalculate, {receipt}'s line {line} quote.",
                        )
                    ),
                    Call("prior", receipt="{receipt}", line="{line}"),
                    Assistant(
                        ("The saved amount for line {line} is {result.total}¢.",)
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "audit_quote",
            (
                (
                    User(
                        (
                            "Check the old {receipt} quote for {line} against my preview of {amount} cents.",
                            "I calculated {amount} cents for line {line}; compare with the saved quote on {receipt}.",
                            "For {receipt}, line {line}, reconcile my {amount}¢ estimate with the register estimate.",
                        )
                    ),
                    Call("prior", save_as="prior", receipt="{receipt}", line="{line}"),
                    Call("verify", calculated="{amount}", recorded="{prior.total}"),
                    Assistant(
                        (
                            "Your {amount}¢ {result.match} the saved {prior.total}¢; yours minus saved is {result.delta}¢.",
                        )
                    ),
                ),
            ),
            lambda rng, count: (
                {
                    **case,
                    "amount": _preview(case["amounts"], case["line"], case["tie"])[
                        "total"
                    ],
                }
                for case in _cases()(rng, count)
            ),
        ),
    ),
)
SIMULATIONS = {
    "receipt": (direct_case, _read),
    "rules": (direct_case, _rules),
    "preview": (direct_case, _preview),
    "prior": (direct_case, _prior),
    "verify": (direct_case, _verify),
}
