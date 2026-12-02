"""Bound the remaining contents of an open package using weighing evidence."""

from decimal import Decimal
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


UNITS = {"g": 1, "kg": 1000}
FORMATS = ("lined pouch", "cardboard tub", "glass jar", "metal tin")


def _reading(value, unit):
    return str(Decimal(value).scaleb(-3).normalize()) if unit == "kg" else str(value)


def _grams(value, unit):
    return int(Decimal(value) * UNITS[unit])


def _build():
    rng = Random(29139)
    packages, scales, tares, repeats = {}, {}, {}, {}
    mass_unit = ("g", "kg")
    for serial in rng.sample(range(10000, 99999), 950):
        package = f"OP{serial}"
        scale, tare = (f"{rng.getrandbits(36):09x}" for _ in range(2))
        original = rng.choice((125, 190, 250, 300, 375, 425, 500, 750))
        form = rng.choice(FORMATS)
        low = rng.randint(8, 150)
        high = low + rng.randint(3, 29)
        gross = low + rng.randint(0, original + 48)
        scale_unit, tare_unit = (rng.choice(mass_unit) for _ in range(2))
        status = "stable"
        fault = rng.choice(
            (
                "",
                "",
                "",
                "",
                "",
                "unstable",
                "scale unit",
                "tare unit",
                "order",
                "too light",
                "format",
            )
        )
        tare_form = form
        if fault == "unstable":
            status = "unstable"
        elif fault == "scale unit":
            scale_unit = "mL"
        elif fault == "tare unit":
            tare_unit = "mL"
        elif fault == "order":
            low, high = high, low
        elif fault == "too light":
            gross = low - rng.randint(1, 7)
        elif fault == "format":
            tare_form = rng.choice(tuple(other for other in FORMATS if other != form))
        packages[package] = scale, tare, original
        scales[scale] = package, form, _reading(gross, scale_unit), scale_unit, status
        tares[tare] = (
            package,
            tare_form,
            _reading(low, tare_unit),
            _reading(high, tare_unit),
            tare_unit,
        )
        repeat_unit = rng.choice((*mass_unit, *mass_unit, "mL"))
        repeat_gross = gross + rng.choice((-1, 0, 0, 0, 1, 4, 10))
        repeats[package] = (
            _reading(repeat_gross, repeat_unit),
            repeat_unit,
            rng.choice(("stable",) * 4 + ("unstable",)),
        )
    return packages, scales, tares, repeats


PACKAGES, SCALES, TARES, REPEATS = _build()


def _original(package):
    return {"original_g": PACKAGES[package][2]}


def _scale(package):
    ref = PACKAGES[package][0]
    _, form, reading, unit, status = SCALES[ref]
    return {
        "weigh_ref": ref,
        "format": form,
        "gross": f"{reading} {unit}",
        "status": status,
    }


def _tare(package):
    ref = PACKAGES[package][1]
    _, form, low, high, unit = TARES[ref]
    return {"tare_ref": ref, "format": form, "observed": f"{low} to {high} {unit}"}


def _bounds(weigh_ref, tare_ref):
    package, form, gross, scale_unit, status = SCALES[weigh_ref]
    other, tare_form, low, high, tare_unit = TARES[tare_ref]
    if (package, form) != (other, tare_form):
        finding = "the tare study does not cover this package format"
    elif status != "stable":
        finding = "the scale never stabilized"
    elif scale_unit not in UNITS or tare_unit not in UNITS:
        finding = "gross and tare must both be recorded in mass units (g or kg)"
    else:
        weight = _grams(gross, scale_unit)
        light, heavy = (_grams(value, tare_unit) for value in (low, high))
        if not 0 <= light <= heavy:
            finding = "the tare endpoints are inconsistent"
        elif weight < light:
            finding = "gross is below the lightest supported empty package"
        else:
            finding = f"{max(0, weight - heavy)} to {weight - light} g inclusive"
            return {"finding": finding}
    return {"finding": f"not supported: {finding}"}


def _repeat(weigh_ref):
    package, _, gross, unit, first_state = SCALES[weigh_ref]
    second, second_unit, state = REPEATS[package]
    if first_state != "stable" or state != "stable":
        finding = "not comparable because a weighing was unstable"
    elif unit not in UNITS or second_unit not in UNITS:
        finding = "not comparable because a reading is not in g or kg"
    else:
        delta = _grams(second, second_unit) - _grams(gross, unit)
        finding = "the same mass" if delta == 0 else f"different by {abs(delta)} g"
    return {
        "second_gross": f"{second} {second_unit}",
        "status": state,
        "finding": finding,
    }


def _cases(rng, count):
    for package in rng.sample(tuple(PACKAGES), count):
        yield {"package": package}


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


PACKAGE = Parameter(("package", "open_pack_id"))
WEIGH_REF = Parameter(("weigh_ref", "gross_key"))
TARE_REF = Parameter(("tare_ref", "tare_study_key"))
ORIGINAL = Call("original", save_as="original", package="{package}")
SCALE = Call("scale", save_as="scale", package="{package}")
TARE = Call("tare", save_as="tare", package="{package}")
BOUNDS = Call("bounds", weigh_ref="{scale.weigh_ref}", tare_ref="{tare.tare_ref}")
REPEAT = Call("repeat", weigh_ref="{scale.weigh_ref}")

SCHEMA = Schema(
    "pantry_open_package_remaining_quantity_evidence",
    (
        Tool(
            "original",
            ("read_unopened_net", "original_net_label"),
            (
                "Read the original printed net; not a remaining weight.",
                "Retrieve the sealed-pack declaration, not a weighing.",
            ),
            (PACKAGE,),
        ),
        Tool(
            "scale",
            ("read_open_pack_gross", "gross_weighing_log"),
            (
                "Read the first scale observation, including the container.",
                "Look up raw gross, scale status, and package format.",
            ),
            (PACKAGE,),
        ),
        Tool(
            "tare",
            ("read_tare_study", "empty_pack_limits"),
            (
                "Read the observed tare range and packaging format.",
                "Get the supported empty-package bounds and units.",
            ),
            (PACKAGE,),
        ),
        Tool(
            "bounds",
            ("bound_remaining_mass", "open_net_interval"),
            (
                "Use gross and tare evidence to bound remaining mass or explain why not.",
                "Normalize g/kg and subtract the supported tare interval from gross.",
            ),
            (WEIGH_REF, TARE_REF),
        ),
        Tool(
            "repeat",
            ("verify_repeat_weighing", "compare_second_gross"),
            (
                "Compare a gross reading with a separate repeat weighing.",
                "Check independent gross observations for usable units, stability and agreement.",
            ),
            (WEIGH_REF,),
        ),
    ),
    (
        _task(
            "original_label",
            (
                "What net amount was printed originally on {package}, before opening?",
                "Read the unopened net declaration for {package}, not how much remains.",
                "Give me the original labeled net of {package}; don't infer current contents.",
            ),
            (ORIGINAL,),
            "Original declared net: {original.original_g} g. That is not the remaining mass.",
        ),
        _task(
            "raw_gross",
            (
                "Read the first gross scale entry for {package}, including its status.",
                "What did the scale display for {package}, container included?",
                "Show the as-recorded weighing of {package} without subtracting tare.",
            ),
            (SCALE,),
            "Gross reading: {scale.gross} ({scale.status}), format: {scale.format}.",
        ),
        _task(
            "raw_tare",
            (
                "What empty-container range is recorded against {package}?",
                "Show the tare study for {package}, including its format and original units.",
                "Read the empty packaging evidence for {package}; no gross calculation.",
            ),
            (TARE,),
            "Tare study: {tare.observed} for {tare.format}.",
        ),
        _task(
            "remaining_bounds",
            (
                "How much can be left in {package} given the gross and supported tare range? A range, not a guess.",
                "Bound the remaining mass in {package} from weighing evidence. Say if the records don't support a bound.",
                "Subtract the empty-pack range from {package}'s observed gross to find the supported net range, if possible.",
            ),
            (SCALE, TARE, BOUNDS),
            "Remaining mass: {result.finding}. The printed original net is not a weighing.",
        ),
        _task(
            "gross_repeat_check",
            (
                "Do the first and repeat gross weighings of {package} agree? Don't subtract tare.",
                "Check the recorded weight of {package} against its independent repeat on the scale.",
                "Compare the two gross readings for {package}, accounting for units and stability.",
            ),
            (SCALE, REPEAT),
            "First: {scale.gross} ({scale.status}); repeat: {result.second_gross} ({result.status}). Comparison: {result.finding}.",
        ),
        _task(
            "hold_inventory_edit",
            (
                "I may update {package}'s inventory after confirming its tare. For now, just get the original net from the label.",
                "Don't set a remaining amount for {package} from its sealed label. Show me that printed amount only.",
                "Read {package}'s original declaration; I haven't approved changing the amount left.",
            ),
            (ORIGINAL,),
            "The printed net is {original.original_g} g. No remaining amount was recorded.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, read)
    for name, read in (
        ("original", _original),
        ("scale", _scale),
        ("tare", _tare),
        ("bounds", _bounds),
        ("repeat", _repeat),
    )
}
