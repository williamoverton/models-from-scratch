"""Account for fictional setup/reset intervals at exact minute boundaries."""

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

OUTCOMES = ("posted", "lag", "unsigned", "clock", "missing", "unchanged")
RULE = "Count only setup/reset minutes inside the charge window (start included, end excluded)."
CLOCKS = ("Atlas", "Birch", "Reed", "Tern")


def _minutes(window, setup, reset):
    return sum(
        max(0, min(window[1], end) - max(window[0], start))
        for start, end in (setup, reset)
    )


def _fixtures():
    rng = Random(37209)
    count = 192 * len(OUTCOMES)
    keys = iter(rng.sample(range(0x10000), count))
    receipts = iter(rng.sample(range(0x10000), count))
    records, pools = {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(192):
            key = f"B{next(keys):04X}"
            start = rng.randrange(420, 900)
            end = start + rng.randrange(45, 181)
            setup_end = start + rng.choice((0, 0, rng.randint(-15, 18)))
            reset_start = end + rng.choice((0, 0, rng.randint(-18, 15)))
            setup = (setup_end - rng.randrange(10, 31, 5), setup_end)
            reset = (reset_start, reset_start + rng.randrange(10, 31, 5))
            minutes = _minutes((start, end), setup, reset)
            charged = (
                minutes if outcome == "unchanged" else minutes + rng.randrange(5, 21, 5)
            )
            clock, other_clock = rng.sample(CLOCKS, 2)
            observed = sum(
                setup[0] <= t < setup[1] or reset[0] <= t < reset[1]
                for t in range(start, end)
            )
            missing = rng.choice(("setup", "reset")) if outcome == "missing" else None
            records[key] = {
                "account": {"window": (start, end), "clock": clock, "charged": charged},
                "scan": {
                    "clock": other_clock if outcome == "clock" else clock,
                    "signed": outcome != "unsigned",
                    "setup": None if missing == "setup" else setup,
                    "reset": None if missing == "reset" else reset,
                },
                "export": observed if outcome in ("posted", "unchanged") else charged,
                "receipt": f"{next(receipts):04X}",
            }
            pools[outcome].append(key)
    return records, pools


RECORDS, POOLS = _fixtures()


def _account(booking):
    return RECORDS[booking]["account"]


def _scan(booking):
    return RECORDS[booking]["scan"]


def _rule(booking):
    return {"policy": RULE, "units": "minutes since midnight on the account clock"}


def _export(booking):
    return {"minutes": RECORDS[booking]["export"]}


def _post(booking, minutes):
    account, scan = _account(booking), _scan(booking)
    if (
        not scan["signed"]
        or scan["clock"] != account["clock"]
        or None in (scan["setup"], scan["reset"])
    ):
        return {"status": "unsupported"}
    amount = _minutes(account["window"], scan["setup"], scan["reset"])
    if minutes != str(amount) or amount == account["charged"]:
        return {"status": "not posted"}
    return {"receipt": RECORDS[booking]["receipt"]}


def _cases(rng, count, *, outcome=None):
    pool = tuple(RECORDS) if outcome is None else POOLS[outcome]
    for booking in rng.sample(pool, count):
        account, scan = _account(booking), _scan(booking)
        fields = {"booking": booking}
        if None in (scan["setup"], scan["reset"]):
            fields["missing"] = "setup" if scan["setup"] is None else "reset"
        else:
            fields["amount"] = _minutes(account["window"], scan["setup"], scan["reset"])
        yield fields


REQUEST = User(
    (
        "Correct the boundary charge for {booking} only from a signed scan with both intervals on the account clock. Verify any correction in the export.",
        "For {booking}, apply the window rule to setup and reset. Adjust only with both intervals from a signed, clock-matched scan; check the export after a change.",
        "Fix {booking}'s setup/reset minutes if needed. Require a signed scan, both intervals and the account clock. Confirm any posting against the export.",
    )
)
ACCOUNT = Call("account", booking="{booking}", save_as="account")
SCAN = Call("scan", booking="{booking}", save_as="scan")
EXPORT = Call("export", booking="{booking}", save_as="export")
FINDINGS = {
    "posted": "Posted {amount} minutes ({posting.receipt}); the export also shows {export.minutes}.",
    "lag": "Posted {amount} minutes ({posting.receipt}), but the export shows {export.minutes}. The correction isn't verified.",
    "unsigned": "No change: the scan wasn't signed.",
    "clock": "No change: the scan uses {scan.clock}, but the account window uses {account.clock}.",
    "missing": "No change: the {missing} interval wasn't recorded. Missing isn't the same as zero minutes.",
    "unchanged": "The two intervals contribute {amount} minutes inside the window, matching the current charge. No posting needed.",
}


def _adjust(outcome):
    steps = (REQUEST, ACCOUNT, SCAN)
    if outcome in ("posted", "lag"):
        steps += (
            Call("post", booking="{booking}", minutes="{amount}", save_as="posting"),
            EXPORT,
        )
    return Task(
        outcome,
        ((*steps, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


BOOKING = Parameter(("booking", "booking_ref"))
SCHEMA = Schema(
    "makerspace_booking_setup_reset_accounting",
    (
        Tool(
            "account",
            ("read_charge_window", "get_boundary_account"),
            (
                f"Read the window, clock and charge. {RULE}",
                "Read booking charges and the half-open window for counting setup/reset minutes.",
            ),
            (BOOKING,),
        ),
        Tool(
            "scan",
            ("read_setup_reset_scan", "get_interval_record"),
            (
                "Read the signed status, clock and logged intervals.",
                "Show minute-of-day setup and reset evidence.",
            ),
            (BOOKING,),
        ),
        Tool(
            "post",
            ("post_boundary_minutes", "adjust_interval_charge"),
            (
                "Post a corrected setup/reset minute total.",
                "Replace the booked auxiliary minute charge.",
            ),
            (BOOKING, Parameter(("minutes", "minute_total"))),
        ),
        Tool(
            "export",
            ("read_charge_export", "exported_minute_balance"),
            (
                "Read setup/reset minutes in the independent export.",
                "Show the separate exported setup/reset charge.",
            ),
            (BOOKING,),
        ),
        Tool(
            "rule",
            ("read_boundary_rule", "get_minute_policy"),
            (
                "Retrieve exact charge boundary conventions.",
                "Look up the window inclusion policy and units.",
            ),
            (BOOKING,),
        ),
    ),
    (
        *(_adjust(outcome) for outcome in OUTCOMES),
        _lookup(
            "account",
            (
                "What window bounds are on {booking}'s charge account?",
                "Which minute window is recorded for {booking}?",
                "Pull the charge window and clock for {booking}, no edits.",
            ),
            ACCOUNT,
            "The window is {account.window} in minute-of-day on clock {account.clock} (end excluded).",
        ),
        _lookup(
            "scan",
            (
                "Was the interval scan for {booking} signed?",
                "Check the signoff flag on {booking}'s setup/reset scan.",
                "Read the signed field on the scan for {booking}; don't adjust the charge.",
            ),
            SCAN,
            "Scan signed: {scan.signed}.",
        ),
        _lookup(
            "export",
            (
                "How many setup/reset minutes appear on {booking}'s export?",
                "Read {booking}'s exported minute charge, not the charge account.",
                "What does the export show for {booking}'s extra minutes?",
            ),
            EXPORT,
            "The export shows {export.minutes} minutes.",
        ),
        _lookup(
            "rule",
            (
                "Is the end minute included under {booking}'s counting policy?",
                "What exact boundary convention applies to {booking}?",
                "Read the window inclusion rule and units for {booking}.",
            ),
            Call("rule", booking="{booking}"),
            "{result.policy} Units: {result.units}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "account": (direct_case, _account),
    "scan": (direct_case, _scan),
    "post": (direct_case, _post),
    "export": (direct_case, _export),
    "rule": (direct_case, _rule),
}
