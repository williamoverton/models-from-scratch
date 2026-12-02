"""Compare fictional garment sizes without silently doubling ambiguous widths."""

from decimal import Decimal
from fractions import Fraction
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

_INCH = Decimal("2.54")
_PROTOCOLS = {
    "B7": (
        True,
        "cm",
        "Lay seam to seam and double one-sided flat width; express circumference in cm.",
    ),
    "F2": (
        False,
        "cm",
        "Report circumference in cm; flat width is not approved as a proxy.",
    ),
    "J9": (
        True,
        "in",
        "Lay seam to seam and double one-sided flat width; express circumference in in.",
    ),
    "N4": (
        False,
        "in",
        "Report circumference in in; no flat-to-around conversion is authorized.",
    ),
}
_rng = Random(85304)
_RECORDS = {}
_RECHECKS = {}
for number, check_code in zip(
    _rng.sample(range(1000, 9000), 240),
    _rng.sample(range(1000, 9000), 240),
    strict=True,
):
    card, check = f"C{number}", f"V{check_code}"
    protocol = _rng.choice(tuple(_PROTOCOLS))
    dimensions = _rng.sample(("chest", "waist", "hip", "hem"), 2)
    readings = {}
    secondary = {}
    for name in dimensions:
        unit = _rng.choice(("cm", "in"))
        width = Decimal(
            _rng.randrange(32, 64) if unit == "cm" else _rng.randrange(13, 27)
        )
        basis = _rng.choice(("flat", "flat", "around", "unknown"))
        entered = width * (2 if basis == "around" else 1)
        readings[name] = (entered, unit, basis)
        secondary[name] = (width * 2 + _rng.choice((0, 0, 0, 1, -1)), unit)
    _RECORDS[card] = (protocol, readings, check, f"P{_rng.randrange(10000, 99999)}")
    _RECHECKS[check] = secondary


def _in_unit(value, source, target):
    if source == target:
        return value
    return value * _INCH if source == "in" else value / _INCH


def _label(value, source, target):
    # Every source reading is a finite decimal. An inch conversion can repeat.
    if source == "cm" and target == "in":
        fraction = Fraction(value) / Fraction(_INCH)
        if fraction.denominator % 127 == 0:
            return f"{fraction.numerator}/{fraction.denominator} in"
    return f"{format(_in_unit(value, source, target).normalize(), 'f')} {target}"


def _card(card):
    protocol, readings, check, _ = _RECORDS[card]
    values = "; ".join(
        f"{dimension} {value} {unit} {basis}"
        for dimension, (value, unit, basis) in readings.items()
    )
    return {"sizes": values, "protocol": protocol, "recheck": check}


def _protocol(protocol):
    return {"rule": _PROTOCOLS[protocol][2]}


def _compare(card, protocol):
    assigned, readings, _, _ = _RECORDS[card]
    if assigned != protocol:
        return {"around": "Protocol not assigned to this card.", "complete": False}
    double, target, _ = _PROTOCOLS[protocol]
    values = {}
    for dimension, (value, unit, basis) in readings.items():
        if basis == "around" or basis == "flat" and double:
            values[dimension] = _label(
                value * (2 if basis == "flat" else 1), unit, target
            )
        else:
            values[dimension] = f"unresolved ({value} {unit} {basis})"
    return {
        "around": "; ".join(f"{name} {value}" for name, value in values.items()),
        "complete": all(
            not value.startswith("unresolved") for value in values.values()
        ),
    }


def _verify(recheck, expected, protocol):
    _, unit, _ = _PROTOCOLS[protocol]
    rows = _RECHECKS[recheck]
    predicted = dict(entry.split(" ", 1) for entry in expected.split("; "))
    findings = []
    for dimension, (value, source) in rows.items():
        observed = _label(value, source, unit)
        estimate = predicted.get(dimension, "not provided")
        if estimate.startswith("unresolved") or dimension not in predicted:
            findings.append(
                f"{dimension}: recheck {observed}; no comparable card value"
            )
        elif observed == estimate:
            findings.append(f"{dimension}: agrees at {observed}")
        else:
            findings.append(f"{dimension}: card {estimate}, recheck {observed}")
    return {"finding": "; ".join(findings)}


def _publish(card, protocol):
    comparison = _compare(card, protocol)
    if not comparison["complete"]:
        return {"notice": "Not published: circumference is unresolved."}
    return {"notice": f"Posted under {_RECORDS[card][3]}: {comparison['around']}."}


def _cases(rng, count, *, mode=None):
    eligible = tuple(
        card
        for card, (protocol, _, _, _) in _RECORDS.items()
        if mode is None or _compare(card, protocol)["complete"] == mode
    )
    for _ in range(count):
        card = rng.choice(eligible)
        yield {"card": card, "protocol": _RECORDS[card][0]}


def _complete(rng, count):
    return _cases(rng, count, mode=True)


def _incomplete(rng, count):
    return _cases(rng, count, mode=False)


_POST = User(
    (
        "Post the circumference summary for {card} under its assigned protocol {protocol}, but only if every dimension can be resolved. Otherwise report what you know without posting.",
        "Use {protocol} for {card}. Publish only if both circumference values are justified; if either is unclear, just report the values and gaps.",
        "Can you put up the size summary for {card} using {protocol}? Leave it unpublished unless every circumference is supported.",
    )
)
_CARD = Parameter(("card", "size_card"))
_PROTOCOL = Parameter(("protocol", "basis_rule"))
SIMULATIONS = {
    name: (direct_case, function)
    for name, function in (
        ("card", _card),
        ("protocol", _protocol),
        ("compare", _compare),
        ("verify", _verify),
        ("publish", _publish),
    )
}
SCHEMA = Schema(
    id="clothing_exchange_flat_circumference_basis",
    tools=(
        Tool(
            "card",
            ("read_garment_card", "get_size_source"),
            (
                "Read recorded values, bases and linked recheck.",
                "Show raw exchange measurements and their protocol.",
            ),
            (_CARD,),
        ),
        Tool(
            "protocol",
            ("read_size_protocol", "lookup_basis_rule"),
            (
                "Read the protocol's conversion authority.",
                "Describe the measurement basis and output unit.",
            ),
            (_PROTOCOL,),
        ),
        Tool(
            "compare",
            ("compare_size_bases", "circumference_summary"),
            (
                "Normalize circumference under the named assigned rule.",
                "Compare dimensions without converting unsupported bases.",
            ),
            (_CARD, _PROTOCOL),
        ),
        Tool(
            "verify",
            ("verify_tape_recheck", "compare_remeasured_sizes"),
            (
                "Compare an independent tape recheck to the expected circumferences under the rule.",
                "Report agreement, differences and unavailable comparisons against a recheck.",
            ),
            (
                Parameter(("recheck", "second_tape_ref")),
                Parameter(("expected", "card_summary")),
                _PROTOCOL,
            ),
        ),
        Tool(
            "publish",
            ("publish_size_summary", "post_circumferences"),
            (
                "Post a card summary only when all values are resolved under its rule.",
                "Publish the complete normalized measurements to the local exchange.",
            ),
            (_CARD, _PROTOCOL),
        ),
    ),
    tasks=(
        Task(
            "raw_card",
            (
                (
                    User(
                        (
                            "Show the numbers and bases originally written on {card}.",
                            "Pull the unconverted garment dimensions for {card}.",
                            "How were the measurements on {card} recorded? Don't double anything.",
                        )
                    ),
                    Call("card", card="{card}"),
                    Assistant(
                        ("{result.sizes}. Assigned protocol: {result.protocol}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rule",
            (
                (
                    User(
                        (
                            "Does {protocol} permit doubling a flat width? What units does it use?",
                            "Read the circumference rules in protocol {protocol}.",
                            "What's the measurement convention documented in {protocol}?",
                        )
                    ),
                    Call("protocol", protocol="{protocol}"),
                    Assistant(("{result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Apply {protocol} to {card}. What are the circumference values, including any gaps?",
                            "Summarize {card} in the circumference basis under {protocol}. Leave ambiguous dimensions unresolved.",
                            "Which dimensions on {card} can {protocol} express as circumference, whether recorded flat or already measured around?",
                        )
                    ),
                    Call("compare", card="{card}", protocol="{protocol}"),
                    Assistant(("Circumference: {result.around}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Verify {card}'s normalized circumference values against its linked independent tape recheck.",
                            "Compare the flat or around readings on {card} with the linked circumference measurements, but only under the assigned protocol.",
                            "Does the tape recheck linked to {card} support its circumference summary? Report any differences and gaps.",
                        )
                    ),
                    Call("card", save_as="source", card="{card}"),
                    Call(
                        "compare",
                        save_as="comparison",
                        card="{card}",
                        protocol="{source.protocol}",
                    ),
                    Call(
                        "verify",
                        recheck="{source.recheck}",
                        expected="{comparison.around}",
                        protocol="{source.protocol}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "post_complete",
            (
                (
                    _POST,
                    Call(
                        "compare",
                        save_as="comparison",
                        card="{card}",
                        protocol="{protocol}",
                    ),
                    Call("publish", card="{card}", protocol="{protocol}"),
                    Assistant(("{result.notice}",)),
                ),
            ),
            _complete,
        ),
        Task(
            "withhold_incomplete",
            (
                (
                    _POST,
                    Call("compare", card="{card}", protocol="{protocol}"),
                    Assistant(("Not posted. Circumference: {result.around}.",)),
                ),
            ),
            _incomplete,
        ),
    ),
    offer_all_tools=True,
)
