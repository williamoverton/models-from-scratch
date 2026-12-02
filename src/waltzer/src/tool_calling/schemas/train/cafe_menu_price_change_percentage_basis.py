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

ITEMS = ("cocoa", "white tea", "espresso", "iced coffee", "ginger soda")
UNITS = ("cup", "two-cup tray", "jug")
CURRENCIES = ("USD", "CAD", "EUR")
BASES = ("service included", "service extra", "no service charge")


def _records():
    refs, versions, register = Random(415), Random(830), Random(967)
    pairs = refs.sample(range(100000, 999999), 1500)
    quotes = iter(refs.sample(range(100000, 999999), 3000))
    for pair in pairs:
        dimensions = (ITEMS, UNITS, CURRENCIES, BASES)
        old_meta = tuple(versions.choice(values) for values in dimensions)
        new_meta = tuple(
            versions.choice(values) if versions.randrange(16) == 0 else value
            for value, values in zip(old_meta, dimensions)
        )
        confirmed = versions.randrange(6) != 0
        old_price = 0 if versions.randrange(9) == 0 else 25 * versions.randint(8, 40)
        new_price = max(0, old_price + versions.choice((-125, -50, 0, 50, 100, 175)))
        rung = tuple(
            max(0, price + register.choice((0, 0, 0, 0, -25, 50)))
            for price in (old_price, new_price)
        )
        own_refs = (f"Q{next(quotes)}", f"Q{next(quotes)}")
        yield (
            f"P{pair}",
            (own_refs, confirmed, (old_meta, old_price), (new_meta, new_price), rung),
        )


PAIRS = dict(_records())
QUOTES = {
    ref: quote
    for (old_ref, new_ref), _, old, new, _ in PAIRS.values()
    for ref, quote in ((old_ref, old), (new_ref, new))
}


def _pair(pair):
    (old_ref, new_ref), confirmed, _, _, _ = PAIRS[pair]
    return {
        "old": old_ref,
        "new": new_ref,
        "scope": "confirmed" if confirmed else "unconfirmed",
    }


def _quote(quote):
    (item, unit, currency, basis), cents = QUOTES[quote]
    return {"line": f"{item}: {currency} {cents / 100:.2f} per {unit}, {basis}"}


def _assessment(row):
    _, confirmed, (old_meta, old_price), (new_meta, new_price), _ = row
    labels = ("item", "selling unit", "currency", "service-charge basis")
    mismatches = [
        label
        for label, before, after in zip(labels, old_meta, new_meta)
        if before != after
    ]
    if not confirmed:
        mismatches.insert(0, "unconfirmed comparison scope")
    if mismatches:
        return f"No percentage: {', '.join(mismatches)}", ""
    if old_price == 0:
        return "Percentage undefined from a zero baseline", ""
    percent = (
        f"{(new_price - old_price) * 100 / old_price:+.1f}%"
        if new_price != old_price
        else "0.0%"
    )
    item, unit, currency, basis = old_meta
    return (
        f"{item}: {currency} {old_price / 100:.2f} to {new_price / 100:.2f} per {unit} ({basis}); {percent}",
        percent,
    )


def _change(pair):
    finding, percent = _assessment(PAIRS[pair])
    result = {"finding": finding}
    if percent:
        result["percent"] = percent
    return result


def _matches(row):
    _, _, (_, old), (_, new), observed = row
    return (old, new) == observed


def _verify(pair):
    row = PAIRS[pair]
    if not row[1]:
        return {
            "check": "Cannot link the print and till entries while scope is unconfirmed"
        }
    _, _, (old_meta, old), (new_meta, new), observed = row
    entries = []
    for label, meta, printed, rung in zip(
        ("old", "new"), (old_meta, new_meta), (old, new), observed
    ):
        currency = meta[2]
        detail = (
            f"agree at {currency} {printed / 100:.2f}"
            if printed == rung
            else f"{currency} {printed / 100:.2f} printed vs {rung / 100:.2f} rung"
        )
        entries.append(f"{label}: {detail}")
    return {"check": "; ".join(entries)}


def _draft(pair, percent):
    row = PAIRS[pair]
    _, computed = _assessment(row)
    if not computed or computed != percent or not _matches(row):
        raise ValueError("Draft needs a comparable, register-verified change")
    item, unit, _, _ = row[2][0]
    return {
        "draft": f"{item.capitalize()} ({unit}): price change {percent}",
        "status": "draft only",
    }


def _cases(rng, count, *, branch=None):
    candidates = []
    for pair, row in PAIRS.items():
        if not row[1]:
            state = "unconfirmed"
        elif not _assessment(row)[1]:
            state = "incomparable"
        else:
            state = "verified" if _matches(row) else "disagrees"
        if branch is None or state == branch:
            candidates.append(pair)
    for pair in rng.sample(candidates, count):
        yield {"pair": pair, "quote": rng.choice(PAIRS[pair][0])}


PAIR = Parameter(("pair", "comparison_ref"))
CHANGE = Call("change", save_as="change", pair="{pair}")
VERIFY = Call("verify", save_as="till", pair="{pair}")
DRAFT_REQUEST = User(
    (
        "For {pair}, stage a price-change notice only if the percentage is comparable and both till prices agree. Do not publish.",
        "Prepare a draft for {pair} only with a valid percent and agreement between both printed and till prices.",
        "Check the percentage and till amounts for {pair}. Stage a draft only on valid, matching evidence.",
    )
)

SCHEMA = Schema(
    id="cafe_menu_price_change_percentage_basis",
    tools=(
        Tool(
            "pair",
            ("read_change_docket", "find_price_versions"),
            (
                "Read old and new quote references and scope status.",
                "Find the two versions recorded for a change.",
            ),
            (PAIR,),
        ),
        Tool(
            "quote",
            ("read_price_quote", "get_version_line"),
            (
                "Read item, price, unit, currency and charge basis.",
                "Transcribe one version's menu line by quote reference.",
            ),
            (Parameter(("quote", "version_ref")),),
        ),
        Tool(
            "change",
            ("compare_price_percent", "compute_menu_change"),
            (
                "Compute percentage only for comparable scoped prices.",
                "Check basis and report the percent from the old price.",
            ),
            (PAIR,),
        ),
        Tool(
            "verify",
            ("verify_price_snapshots", "compare_print_and_till"),
            (
                "Compare print prices with independent old and new till observations.",
                "Check both versions against the recorded till amounts.",
            ),
            (PAIR,),
        ),
        Tool(
            "draft",
            ("stage_price_notice", "save_change_draft"),
            (
                "Stage an unpublished notice for a verified percentage.",
                "Create a notice draft from an approved comparable change.",
            ),
            (PAIR, Parameter(("percent", "verified_change"))),
        ),
    ),
    tasks=(
        Task(
            "compute-change",
            (
                (
                    User(
                        (
                            "What's the percentage change for {pair}, if the prices are comparable?",
                            "Compare the old and new price in {pair}; report percent only on a valid basis.",
                            "Calculate the menu percentage for {pair} if scope, item, unit, currency and service terms match.",
                        )
                    ),
                    Call("change", pair="{pair}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read-docket",
            (
                (
                    User(
                        (
                            "Which quote versions are linked to {pair}, and is scope confirmed?",
                            "Read the old and new quote IDs from {pair}; don't compute a percentage.",
                            "Show the version pointers and scope status for {pair}.",
                        )
                    ),
                    Call("pair", pair="{pair}"),
                    Assistant(
                        (
                            "Old: {result.old}; new: {result.new}. Scope: {result.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-old-quote",
            (
                (
                    User(
                        (
                            "Transcribe only the old price line referenced by {pair}.",
                            "What did the prior menu quote for {pair}? Show its unit and service basis.",
                            "Open the old quote linked to {pair}, without comparing prices.",
                        )
                    ),
                    Call("pair", save_as="docket", pair="{pair}"),
                    Call("quote", quote="{docket.old}"),
                    Assistant(("{result.line}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read-named-quote",
            (
                (
                    User(
                        (
                            "Read the posted menu line on quote {quote}.",
                            "What's directly printed on {quote}, including the basis?",
                            "Transcribe item, unit and amount from {quote}; skip comparisons.",
                        )
                    ),
                    Call("quote", quote="{quote}"),
                    Assistant(("{result.line}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify-till",
            (
                (
                    User(
                        (
                            "Did the till amounts match both price versions for {pair}?",
                            "Reconcile the printed prices with the till snapshots for {pair}.",
                            "Check print against till for {pair}; no percent or draft.",
                        )
                    ),
                    Call("verify", pair="{pair}"),
                    Assistant(("{result.check}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stage-verified",
            (
                (
                    DRAFT_REQUEST,
                    CHANGE,
                    VERIFY,
                    Call("draft", pair="{pair}", percent="{change.percent}"),
                    Assistant(("Staged, not published: {result.draft}.",)),
                ),
            ),
            partial(_cases, branch="verified"),
        ),
        Task(
            "withhold-disagreement",
            (
                (
                    DRAFT_REQUEST,
                    CHANGE,
                    VERIFY,
                    Assistant(("No draft. {change.finding}. Till: {till.check}.",)),
                ),
            ),
            partial(_cases, branch="disagrees"),
        ),
        Task(
            "withhold-no-percentage",
            (
                (
                    DRAFT_REQUEST,
                    CHANGE,
                    VERIFY,
                    Assistant(("No draft. {change.finding}. Till: {till.check}.",)),
                ),
            ),
            partial(_cases, branch="incomparable"),
        ),
        Task(
            "withhold-unconfirmed-scope",
            (
                (
                    DRAFT_REQUEST,
                    CHANGE,
                    Assistant(
                        (
                            "No draft. {change.finding}. Till verification needs confirmed scope.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="unconfirmed"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pair": (direct_case, _pair),
    "quote": (direct_case, _quote),
    "change": (direct_case, _change),
    "verify": (direct_case, _verify),
    "draft": (direct_case, _draft),
}
