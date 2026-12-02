"""Reconcile fictional art-day exchange trays in exact mark units."""

from math import gcd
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


def _fixtures():
    rng = Random(4651)
    ids = iter(rng.sample(range(1000, 10000), 4 * 180))
    slips, trays, rules, desks = {}, {}, {}, {}
    outcomes = [kind for kind in range(6) for _ in range(30)]
    rng.shuffle(outcomes)
    for kind in outcomes:
        slip, tray, rule, desk = (f"{prefix}{next(ids)}" for prefix in "STER")
        small = rng.randint(2, 5)
        large = rng.randint(2 * small, 5 * small)
        ring_step = small // gcd(large, small)
        rings = ring_step * rng.randint(1, 4)
        dots = rings * large // small
        claimed = (rings, dots + (1 if kind == 2 else 0))
        actual = (claimed[0], claimed[1])
        if kind == 1:
            actual = (rings, dots - rng.randint(1, min(3, dots - 1)))
        elif kind == 3:
            actual = (rings + ring_step, dots + ring_step * large // small)
        slips[slip] = {
            "tray": tray,
            "rule": rule,
            "seal": "invalid" if kind == 4 else "valid",
            "rings_in": claimed[0],
            "dots_out": claimed[1],
        }
        trays[tray] = {
            "rings_in": actual[0],
            "dots_out": actual[1],
            "count": "unwitnessed" if kind == 5 else "witnessed",
        }
        rules[rule] = {"ring": large, "dot": small}
        desks[desk] = rng.choice(
            ("count view only", "leave tray with steward", "leave slip in review rack")
        )
    return slips, trays, rules, desks


SLIPS, TRAYS, RULES, DESKS = _fixtures()


def _slip(slip):
    return SLIPS[slip]


def _tray(tray):
    return TRAYS[tray]


def _rule(rule):
    return RULES[rule]


def _desk(desk):
    return DESKS[desk]


def _quote(rule, rings):
    values = _rule(rule)
    units = int(rings) * values["ring"]
    whole, rem = divmod(units, values["dot"])
    return {
        "units": units,
        "equivalent": (
            f"{whole} whole dots plus {rem} units; no exact whole-dot exchange"
            if rem
            else f"exactly {whole} dots"
        ),
    }


def _finding(slip, tray, rule):
    if slip["seal"] != "valid":
        return "The slip seal is invalid; I can't verify the exchange."
    if tray["count"] != "witnessed":
        return "The tray has no witnessed count; I can't verify the exchange."
    slip_in, slip_out = slip["rings_in"] * rule["ring"], slip["dots_out"] * rule["dot"]
    tray_in, tray_out = tray["rings_in"] * rule["ring"], tray["dots_out"] * rule["dot"]
    if (slip["rings_in"], slip["dots_out"]) != (tray["rings_in"], tray["dots_out"]):
        unit_note = (
            "The tray balances on its own."
            if tray_in == tray_out
            else "The tray does not balance."
        )
        return f"Slip and tray disagree. Slip: {slip_in} in/{slip_out} out; tray: {tray_in} in/{tray_out} out. {unit_note}"
    if slip_in != slip_out:
        return f"The signed slip matches the witnessed tray, but {slip_in} units in and {slip_out} out do not balance."
    return f"Verified: the signed slip matches the witnessed tray and both show {tray_in} units in and out."


def _cases(rng, count):
    for _ in range(count):
        slip, desk = rng.choice(tuple(SLIPS)), rng.choice(tuple(DESKS))
        signed = _slip(slip)
        tray, rule = signed["tray"], signed["rule"]
        yield dict(
            slip=slip,
            tray=tray,
            rule=rule,
            desk=desk,
            rings=str(rng.randint(1, 13)),
            finding=_finding(signed, _tray(tray), _rule(rule)),
        )


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


SLIP = Parameter(("slip", "ticket"))
TRAY = Parameter(("tray", "tray_ref"))
RULE = Parameter(("rule", "ratio_card"))
DESK = Parameter(("desk", "desk_ref"))
RINGS = Parameter(("rings", "ring_count"))

SCHEMA = Schema(
    id="art_day_token_exchange_nonfinancial_conservation",
    tools=(
        Tool(
            "slip",
            ("read_signed_slip", "exchange_ticket"),
            (
                "Read the slip quantities and seal check.",
                "Retrieve signed exchange claims and linked refs.",
            ),
            (SLIP,),
        ),
        Tool(
            "tray",
            ("read_tray_count", "tray_observation"),
            (
                "Read actual tray counts and witness status.",
                "Retrieve the independent tray tally.",
            ),
            (TRAY,),
        ),
        Tool(
            "rule",
            ("read_denominations", "exchange_ratio_card"),
            (
                "Read exact mark units per token.",
                "Get ring and dot values from a ratio card.",
            ),
            (RULE,),
        ),
        Tool(
            "quote",
            ("quote_dots", "compute_dot_equivalent"),
            (
                "Convert proposed rings to dots on a ratio card.",
                "Calculate an exact ring-to-dot quote; no exchange.",
            ),
            (RULE, RINGS),
        ),
        Tool(
            "desk",
            ("desk_instruction", "read_exchange_notice"),
            (
                "Read desk handling instructions.",
                "Look up the exchange counter's posted notice.",
            ),
            (DESK,),
        ),
    ),
    tasks=(
        _task(
            "verify",
            (
                "Verify exchange slip {slip} against the witnessed tray and check that pretend token units balance.",
                "Can you reconcile the signed claim on {slip} with the actual tray and its exact ratio? Don't change anything.",
                "Audit {slip}: independent tray count, valid seal and equal units in and out. Is it verified?",
            ),
            Call("slip", slip="{slip}", save_as="signed"),
            Call("tray", tray="{signed.tray}", save_as="observed"),
            Call("rule", rule="{signed.rule}"),
            Assistant(("{finding}",)),
        ),
        _task(
            "slip_only",
            (
                "For {slip}, give me what the signed slip claims, not what was on the tray.",
                "Pull the signature check and written quantities for {slip}; no physical tally needed.",
                "What's recorded on exchange slip {slip}, including its seal status?",
            ),
            Call("slip", slip="{slip}"),
            Assistant(
                (
                    "Slip: {result.rings_in} rings in, {result.dots_out} dots out; seal {result.seal}.",
                )
            ),
        ),
        _task(
            "tray_only",
            (
                "How many rings in and dots out were counted on tray {tray}? Include witness status.",
                "Get the actual tally from {tray}; don't read it off a signed exchange slip.",
                "What did the independent count on {tray} show, and was it witnessed?",
            ),
            Call("tray", tray="{tray}"),
            Assistant(
                (
                    "Tray: {result.rings_in} rings in, {result.dots_out} dots out; count {result.count}.",
                )
            ),
        ),
        _task(
            "unit_values",
            (
                "For art-day rule card {rule}, how many units is each ring and dot worth?",
                "Read the exact token denominations on {rule}, not an exchange quote.",
                "What's the mark-unit value per ring and per dot under {rule}?",
            ),
            Call("rule", rule="{rule}"),
            Assistant(
                ("One ring is {result.ring} units and one dot is {result.dot} units.",)
            ),
        ),
        _task(
            "quote",
            (
                "How many dots would {rings} rings be on ratio card {rule}? Quote only.",
                "Convert {rings} fictional rings to whole dots under {rule}; tell me if the ratio leaves a remainder.",
                "For {rule}, tell me the dot equivalent of {rings} rings without touching a tray.",
            ),
            Call("quote", rule="{rule}", rings="{rings}"),
            Assistant(
                (
                    "{rings} rings equal {result.units} mark units: {result.equivalent}. Nothing was exchanged.",
                )
            ),
        ),
        _task(
            "unsupported_close",
            (
                "I only have counter ref {desk}. Could you sign off an exchange? At least read me the posted handling note.",
                "Would {desk} be enough to clear an exchange? I have no slip or tray ref. Check the desk instruction.",
                "Please pull {desk}'s posted note. I was told to clear an exchange but don't have its ticket or tray.",
            ),
            Call("desk", desk="{desk}"),
            Assistant(
                (
                    "Desk note: {result}. I need the signed slip and a witnessed tray count to verify an exchange.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "slip": (direct_case, _slip),
    "tray": (direct_case, _tray),
    "rule": (direct_case, _rule),
    "quote": (direct_case, _quote),
    "desk": (direct_case, _desk),
}
