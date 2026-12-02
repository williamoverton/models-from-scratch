"""Derive catalog blend percentages from documented layer mass and composition."""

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

_LAYERS = ("face", "core", "back")


def _records():
    rng = Random(19848)
    rows = {}
    for code in rng.sample(range(0x10000, 0xFFFFF), 640):
        fibers = tuple(
            rng.sample(("cotton", "linen", "wool", "silk", "ramie", "hemp"), 3)
        )
        masses = tuple(rng.randrange(1, 12) * 5 for _ in _LAYERS)
        total = sum(masses)
        mode = rng.randrange(8)
        missing_weights = {
            2: (1, 2),
            3: (1, 2),
            4: (1, 2),
            5: (0, 1, 2),
            7: (2,),
        }.get(mode, ())
        declared_mass = tuple(
            None if i in missing_weights else m for i, m in enumerate(masses)
        )
        declared_total = total if mode in (2, 3, 7) else None
        anchor = rng.randrange(0, 8) * 5
        shares = []
        for i in range(3):
            first = (
                anchor
                if mode == 5 or (mode == 3 and i != 0)
                else rng.randrange(0, 11) * 5
            )
            second = rng.randrange(0, (100 - first) // 5 + 1) * 5
            shares.append((first, second, 100 - first - second))
        if mode == 4:
            shares[1] = (shares[1][0], 0, 100 - shares[1][0])
            shares[2] = (shares[2][0], 0, 100 - shares[2][0])
        profiles = tuple(shares) if mode != 6 else (shares[0], None, shares[2])
        # The independent whole-swatch assay can report a different split.
        bench = tuple(
            sum((Fraction(m * p[i], total) for m, p in zip(masses, shares)), Fraction())
            for i in range(3)
        )
        if rng.randrange(3) == 0:
            high = max(range(3), key=bench.__getitem__)
            low = (high + 1) % 3
            bench = tuple(
                value - 2 if i == high else value + 2 if i == low else value
                for i, value in enumerate(bench)
            )
        if rng.randrange(6) == 0:
            bench = None
        rows[f"B{code:x}"] = (fibers, declared_mass, declared_total, profiles, bench)
    return rows


_ROWS = _records()


def _mass(swatch):
    _, masses, total, _, _ = _ROWS[swatch]
    parts = ", ".join(
        f"{name} {m} g" if m is not None else f"{name} unknown"
        for name, m in zip(_LAYERS, masses)
    )
    whole = f"{total} g" if total is not None else "unrecorded"
    return f"Layer weigh slips: {parts}; independent whole mass {whole}."


def _profiles(swatch):
    fibers, _, _, profiles, _ = _ROWS[swatch]
    parts = "; ".join(
        f"{name} "
        + ("/".join(map(str, profile)) if profile is not None else "no profile")
        for name, profile in zip(_LAYERS, profiles)
    )
    return f"Composition sheets (% by mass, {'/'.join(fibers)}): {parts}."


def _component(masses, total, rates):
    if None in rates:
        return None, None
    known_mass = sum(m for m in masses if m is not None)
    known = sum(
        (Fraction(m * p, 100) for m, p in zip(masses, rates) if m is not None),
        Fraction(),
    )
    missing = {p for m, p in zip(masses, rates) if m is None}
    if not missing:
        return known * 100 / known_mass, known
    percent = None
    grams = None
    if len(missing) == 1:
        rate = next(iter(missing))
        if total is not None:
            grams = known + Fraction((total - known_mass) * rate, 100)
            return grams * 100 / total, grams
        if rate == 0:
            grams = known
        if known * 100 == known_mass * rate:
            percent = rate
    return percent, grams


def _blend(swatch):
    fibers, masses, total, profiles, _ = _ROWS[swatch]
    amounts = [
        _component(
            masses, total, tuple(p[i] if p is not None else None for p in profiles)
        )
        for i in range(len(fibers))
    ]
    percentages = ",".join(
        f"{f}={p if p is not None else '?'}" for f, (p, _) in zip(fibers, amounts)
    )
    grams = ",".join(
        f"{f}={g if g is not None else '?'}" for f, (_, g) in zip(fibers, amounts)
    )
    return {
        "percent": percentages,
        "grams": grams,
        "basis": f"{_mass(swatch)} {_profiles(swatch)}",
    }


def _assay(swatch):
    fibers, _, _, _, bench = _ROWS[swatch]
    if bench is None:
        return "No independent whole-swatch assay on file."
    return (
        "Whole-swatch assay: "
        + ", ".join(f"{f} {p}%" for f, p in zip(fibers, bench))
        + "."
    )


def _verify(swatch, percent):
    fibers, _, _, _, bench = _ROWS[swatch]
    if bench is None:
        return _assay(swatch)
    expected = dict(entry.split("=") for entry in percent.split(","))
    known = {f: Fraction(p) for f, p in expected.items() if p != "?"}
    differences = [
        f"{f} ({known[f]}% vs {p}%)"
        for f, p in zip(fibers, bench)
        if f in known and known[f] != p
    ]
    message = (
        "No derivable percentages to check."
        if not known
        else f"Disagreement, derived vs assay: {', '.join(differences)}."
        if differences
        else "Assay agrees with all derived percentages."
    )
    return f"{_assay(swatch)} {message}"


def _cases(rng, count):
    for swatch in rng.sample(tuple(_ROWS), count):
        yield {"swatch": swatch}


SWATCH = Parameter(("swatch", "sample_ref"))
PERCENT = Parameter(("percent", "derived_percentages"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("mass", _mass),
        ("profiles", _profiles),
        ("blend", _blend),
        ("assay", _assay),
        ("verify", _verify),
    )
}
_REPORT = "Derived whole %: {result.percent}; grams: {result.grams}. A question mark means undetermined."

SCHEMA = Schema(
    "fabric_swatch_catalog_blend_percentage_basis",
    (
        Tool(
            "mass",
            ("read_layer_masses", "lookup_swatch_weigh_slips"),
            (
                "Read layer and whole mass records.",
                "List documented gram values without assuming proportions.",
            ),
            (SWATCH,),
        ),
        Tool(
            "profiles",
            ("read_layer_percentages", "get_layer_composition_sheets"),
            (
                "Read fiber percentages by layer.",
                "Fetch the separate composition sheets without blending them.",
            ),
            (SWATCH,),
        ),
        Tool(
            "blend",
            ("derive_whole_swatch_blend", "calculate_mass_weighted_composition"),
            (
                "Derive exact whole percentages and grams where supported.",
                "Combine documented weights and percentages; preserve unknowns.",
            ),
            (SWATCH,),
        ),
        Tool(
            "assay",
            ("read_whole_cloth_assay", "lookup_independent_blend_report"),
            (
                "Read the independent whole-swatch assay.",
                "Get the directly observed whole fiber percentages.",
            ),
            (SWATCH,),
        ),
        Tool(
            "verify",
            ("compare_blend_to_assay", "check_composition_basis"),
            (
                "Check derived whole percentages against the assay.",
                "Report agreement or discrepancies with an independent observation.",
            ),
            (SWATCH, PERCENT),
        ),
    ),
    (
        Task(
            "mass_inputs",
            (
                (
                    User(
                        (
                            "Show the recorded layer weights and any whole weight for {swatch}.",
                            "For {swatch}, which masses actually appear on weigh slips? Don't compute a blend.",
                            "Read the gram measurements for {swatch}. Leave unweighed layers unknown.",
                        )
                    ),
                    Call("mass", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "layer_sheets",
            (
                (
                    User(
                        (
                            "Read the composition sheets for the layers of {swatch}, not the overall blend.",
                            "What fiber percentages are separately documented for {swatch} by layer?",
                            "List the layer profile percentages on {swatch} without weighting or filling gaps.",
                        )
                    ),
                    Call("profiles", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "whole_basis",
            (
                (
                    User(
                        (
                            "What whole-swatch composition can we derive for {swatch}? Include any fixed grams and don't assume equal layer masses.",
                            "Weight the layer percentages for {swatch} by documented mass, keeping any components that stay fixed even if weights are missing.",
                            "For {swatch}, work out supported whole mass percentages and gram amounts; mark anything that depends on missing proportions unknown.",
                        )
                    ),
                    Call("blend", swatch="{swatch}"),
                    Assistant((_REPORT + " {result.basis}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_assay",
            (
                (
                    User(
                        (
                            "Read the independent whole-swatch assay for {swatch} only.",
                            "What's the directly measured overall blend in the assay for {swatch}?",
                            "Show the standalone assay report on {swatch}, not a weighted estimate.",
                        )
                    ),
                    Call("assay", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_basis",
            (
                (
                    User(
                        (
                            "Derive the whole percentages for {swatch}, then compare them with the independent assay. Don't change the catalog.",
                            "Work out what's supported by the documented layers of {swatch} and check the resulting whole percentages against the assay.",
                            "For {swatch}, cross-check the mass-weighted blend with the separate assay; report any conflicts, without filing changes.",
                        )
                    ),
                    Call("blend", swatch="{swatch}", save_as="derived"),
                    Call("verify", swatch="{swatch}", percent="{derived.percent}"),
                    Assistant(
                        (
                            "Derived %: {derived.percent}; grams: {derived.grams}. A question mark means undetermined. {result}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "face_share_not_whole",
            (
                (
                    User(
                        (
                            "Before anyone copies the face-layer percentages to the whole-swatch label for {swatch}, tell me what the documented weights and profiles support.",
                            "The whole blend for {swatch} is blank. Check the documented basis instead of assuming the face sheet applies to every layer.",
                            "Is it safe to use the face profile as a shortcut for the whole blend of {swatch}? Report only the values the records support, without editing.",
                        )
                    ),
                    Call("blend", swatch="{swatch}"),
                    Assistant(
                        (
                            "Don't substitute a single layer for the whole. "
                            + _REPORT
                            + " No catalog fields were changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
