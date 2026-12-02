"""Convert measurements without losing significant recorded digits or provenance."""

from decimal import Decimal, ROUND_HALF_UP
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


_UNITS = {
    "cm": ("length", 1),
    "m": ("length", 100),
    "g": ("mass", 1),
    "kg": ("mass", 1000),
}


def _decimal(amount, places):
    return amount.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _records():
    rng = Random(1627)
    rows = rng.sample(range(10000, 99000), 120)
    sources = rng.sample(range(10000, 99000), len(rows))
    registers = rng.sample(range(10000, 99000), len(rows))
    for row, source, register in zip(rows, sources, registers, strict=True):
        unit = rng.choice(tuple(_UNITS))
        kind, scale = _UNITS[unit]
        (same,) = (
            key
            for key, (dimension, _) in _UNITS.items()
            if dimension == kind and key != unit
        )
        other = rng.choice(
            tuple(key for key, (dimension, _) in _UNITS.items() if dimension != kind)
        )
        target = rng.choice((same, same, same, other))
        places = rng.randint(1, 3)
        nominal = Decimal(rng.randint(75000, 850000)).scaleb(-2)
        source_places = rng.randint(0, 3) + len(str(scale)) - 1
        amount = _decimal(nominal / scale, source_places)
        # The destination register logs a separate reading and its own display precision.
        observed_places = places + rng.choice((0, 0, 0, 0, 1))
        deviation = rng.choice((0, 0, 0, 0, Decimal("0.2"), Decimal("-0.1")))
        target_kind, target_scale = _UNITS[target]
        register_base = (
            nominal if target_kind == kind else Decimal(rng.randint(750, 8500))
        )
        observed = _decimal(register_base / target_scale + deviation, observed_places)
        origin = rng.choice(
            ("bench log", "intake sheet", "measurement ledger", "packing notes")
        )
        yield (
            f"Q{row}",
            (
                amount,
                unit,
                origin,
                f"M{source}",
                target,
                places,
                observed,
                f"D{register}",
            ),
        )


_ROWS = dict(_records())
_SOURCES = {row[3]: key for key, row in _ROWS.items()}


def _source(row):
    amount, unit, origin, ref, *_ = _ROWS[row]
    return {"recorded": f"{amount:f} {unit}", "origin": origin, "ref": ref}


def _rule(source_unit, target):
    source_kind, source_scale = _UNITS[source_unit]
    target_kind, target_scale = _UNITS[target]
    if source_kind != target_kind:
        return {"status": "incompatible", "reason": f"{source_kind} vs {target_kind}"}
    return {
        "factor": f"{Decimal(source_scale) / target_scale:f}",
        "ref": "metric exact factors",
    }


def _preview(row, target, places):
    amount, unit, *_ = _ROWS[row]
    source = _source(row)
    rule = _rule(unit, target)
    if "factor" not in rule:
        return {**source, **rule}
    converted = _decimal(amount * Decimal(rule["factor"]), int(places))
    return {**source, "converted": f"{converted:f} {target}", "rule": rule["ref"]}


def _register(row):
    *_, target, _, value, ref = _ROWS[row]
    return {"recorded": f"{value:f} {target}", "ref": ref}


def _stage(source, register, quantity):
    row = _SOURCES[source]
    observed = _register(row)
    if (register, quantity) != (observed["ref"], observed["recorded"]):
        return {"status": "not staged"}
    magnitude, unit = quantity.split()
    places = max(0, -Decimal(magnitude).as_tuple().exponent)
    preview = _preview(row, unit, str(places))
    if quantity != preview.get("converted"):
        return {"status": "not staged"}
    return {"draft": f"conversion-{register}"}


def _branch(row, target, places):
    proposed = _preview(row, target, str(places))
    if "converted" not in proposed:
        return "incompatible"
    return (
        "match" if proposed["converted"] == _register(row)["recorded"] else "different"
    )


def _cases(rng, count, *, branch=None):
    rows = []
    for row, (_, _, _, _, target, places, _, _) in _ROWS.items():
        outcome = _branch(row, target, places) if branch is not None else None
        if (
            branch is None
            or branch == outcome
            or branch == "compatible"
            and outcome != "incompatible"
        ):
            rows.append(row)
    for _ in range(count):
        row = rng.choice(rows)
        _, unit, _, _, target, places, _, _ = _ROWS[row]
        yield {"row": row, "unit": unit, "target": target, "places": places}


ROW = Parameter(("row", "measurement_id"))
TARGET = Parameter(("target", "to_unit"))
SOURCE = Call("source", row="{row}")
PREVIEW = Call(
    "preview", row="{row}", target="{target}", places="{places}", save_as="calc"
)
REGISTER = Call("register", row="{row}", save_as="observed")
CONVERT = User(
    (
        "Preview {row} in {target} to {places} decimal places. Include the original measurement and its source; don't save anything.",
        "For {row}, show a read-only conversion to {target} at {places} decimal places and cite the source row. Convert only if compatible.",
        "Can you convert {row} to {target} with {places} decimal places for a preview? Keep the original value and provenance visible.",
    )
)
AUDIT = User(
    (
        "For {row}, compare conversion to {target} at {places} decimal places against the separate register. Stage a draft only if compatible and the value, unit, and decimal places all match.",
        "Verify {row} in {target} to {places} decimal places against the destination register. Draft the conversion only on an exact displayed match, including trailing zeros and unit.",
        "Check a {target} conversion of {row} at {places} decimal places against its independent record. Stage only if units are compatible and both records agree at that exact precision.",
    )
)
REFUSE = Assistant(
    (
        "The {calc.origin} {calc.ref} records {calc.recorded}. I can't convert this to {target}: {calc.reason}. Nothing staged.",
    )
)


def _audit(branch):
    if branch == "incompatible":
        return (AUDIT, PREVIEW, REFUSE)
    prefix = (AUDIT, PREVIEW, REGISTER)
    if branch == "match":
        return (
            *prefix,
            Call(
                "stage",
                source="{calc.ref}",
                register="{observed.ref}",
                quantity="{calc.converted}",
            ),
            Assistant(
                (
                    "Both show {calc.converted}. I staged {result.draft}, retaining {calc.recorded} from {calc.origin} {calc.ref} and the exact metric rule.",
                )
            ),
        )
    return (
        *prefix,
        Assistant(
            (
                "The conversion gives {calc.converted}; the register shows {observed.recorded}. The displayed records don't match, so I didn't stage a draft.",
            )
        ),
    )


SIMULATIONS = {
    "source": (direct_case, _source),
    "rule": (direct_case, _rule),
    "preview": (direct_case, _preview),
    "register": (direct_case, _register),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="table_unit_conversion_provenance",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_original_measure", "measurement_source"),
            (
                "Read the exact source cell, unit, and origin.",
                "Get the recorded measurement and its citation.",
            ),
            (ROW,),
        ),
        Tool(
            "rule",
            ("lookup_unit_rule", "metric_factor"),
            (
                "Read the exact factor or dimension mismatch.",
                "Check unit compatibility and approved factor.",
            ),
            (Parameter(("source_unit", "from_unit")), TARGET),
        ),
        Tool(
            "preview",
            ("preview_unit_conversion", "converted_cell"),
            (
                "Preview compatible conversion half-up with source citation.",
                "Convert without saving, returning original units and provenance.",
            ),
            (ROW, TARGET, Parameter(("places", "decimal_places"))),
        ),
        Tool(
            "register",
            ("read_destination_register", "recorded_destination_value"),
            (
                "Read the separate destination measurement.",
                "Get the register value with its recorded precision.",
            ),
            (ROW,),
        ),
        Tool(
            "stage",
            ("stage_checked_conversion", "draft_verified_measure"),
            (
                "Stage an agreed measurement with source and register refs.",
                "Draft a provenanced conversion from matching local records.",
            ),
            (
                Parameter(("source", "original_ref")),
                Parameter(("register", "destination_ref")),
                Parameter(("quantity", "value_with_unit")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(f"audit_{branch}", (_audit(branch),), partial(_cases, branch=branch))
            for branch in ("match", "different", "incompatible")
        ),
        Task(
            "preview_compatible",
            (
                (
                    CONVERT,
                    PREVIEW,
                    Assistant(
                        (
                            "{calc.converted} at {places} decimal places. Original: {calc.recorded} from {calc.origin} {calc.ref}; rule: {calc.rule}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="compatible"),
        ),
        Task(
            "preview_incompatible",
            ((CONVERT, PREVIEW, REFUSE),),
            partial(_cases, branch="incompatible"),
        ),
        Task(
            "unit_rule",
            (
                (
                    User(
                        (
                            "What's the exact approved multiplier from {unit} to {target}? Just read the rule, no cell conversions.",
                            "Look up the conversion-table factor for {unit} → {target}; don't round or change a row.",
                            "What does the metric rule say to multiply by when going from {unit} to {target}?",
                        )
                    ),
                    Call("rule", source_unit="{unit}", target="{target}"),
                    Assistant(
                        ("Multiply by {result.factor}, from the {result.ref} rule.",)
                    ),
                ),
            ),
            partial(_cases, branch="compatible"),
        ),
        Task(
            "registered_value",
            (
                (
                    User(
                        (
                            "For {row}, what amount and unit are already in the destination register? Don't calculate from the source.",
                            "Read the destination entry as written for {row}, keeping trailing zeros.",
                            "Quote the stored destination measurement for {row}, including its recorded precision.",
                        )
                    ),
                    REGISTER,
                    Assistant(
                        ("Register {observed.ref} records {observed.recorded}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "missing_target",
            (
                (
                    User(
                        (
                            "I may need {row} converted but haven't chosen a target unit or precision. First, what does the source show?",
                            "Read the original value and origin for {row}. Wait for me to pick a unit and precision before converting.",
                            "Before I choose conversion settings for {row}, show me the original reading and where it came from. Don't draft yet.",
                        )
                    ),
                    SOURCE,
                    Assistant(
                        (
                            "{result.recorded}, from {result.origin} {result.ref}. Nothing staged; what target unit and decimal precision should I use?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
