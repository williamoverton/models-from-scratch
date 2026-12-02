"""Join shuffled fictional tape lines by garment reference and named dimension."""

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

_CM = {"cm": Decimal(1), "mm": Decimal("0.1"), "in": Decimal("2.54")}
_rng = Random(31585)
_PACKETS = {}
_CHECKS = {}
for number, check_id in zip(
    _rng.sample(range(1000, 9000), 240),
    _rng.sample(range(1000, 9000), 240),
    strict=True,
):
    packet, check = f"P{number}", f"V{check_id}"
    dimensions = ("chest", "waist", "hip", "sleeve", "hem")
    manifest = {}
    independent = {}
    lines = []
    for ref in _rng.sample(range(11, 89), 2):
        garment = f"G{ref}"
        manifest[garment] = tuple(_rng.sample(dimensions, 2))
        for dimension in manifest[garment]:
            unit = _rng.choice(tuple(_CM))
            value = Decimal(
                _rng.randrange(18, 35) if unit == "in" else _rng.randrange(45, 90)
            )
            if unit == "mm":
                value *= 10
            lines.append((garment, dimension, value, unit))
            independent[f"{garment}/{dimension}"] = (
                value + Decimal(_rng.choice(("0", "0", "0.5", "-1"))),
                unit,
            )
    issue = _rng.choice(
        (
            "complete",
            "complete",
            "duplicate",
            "missing",
            "bad_ref",
            "bad_dim",
            "bad_unit",
        )
    )
    index = _rng.randrange(len(lines))
    garment, dimension, value, unit = lines[index]
    if issue == "duplicate":
        lines.append((garment, dimension, value + _rng.choice((0, 1, 2)), unit))
    elif issue == "missing":
        del lines[index]
    elif issue == "bad_ref":
        lines[index] = (_rng.choice(("G94", "-")), dimension, value, unit)
    elif issue == "bad_dim":
        incorrect = _rng.choice(
            tuple(name for name in dimensions if name not in manifest[garment]) + ("-",)
        )
        lines[index] = (garment, incorrect, value, unit)
    elif issue == "bad_unit":
        lines[index] = (garment, dimension, value, _rng.choice(("?", "pt")))
    _rng.shuffle(lines)
    _PACKETS[packet] = (
        manifest,
        tuple(lines),
        check,
        f"F{_rng.randrange(10000, 99999)}",
    )
    _CHECKS[check] = independent


def _cm(value, unit):
    return format((value * _CM[unit]).normalize(), "f")


def _line(ref, dimension, value, unit):
    return f"{ref}/{dimension} {value} {unit}"


def _raw(packet):
    return {
        "lines": "; ".join(
            f"L{i} {_line(*row)}" for i, row in enumerate(_PACKETS[packet][1], 1)
        )
    }


def _requirements(packet):
    manifest = _PACKETS[packet][0]
    return {
        "dimensions": "; ".join(
            f"{ref}: {', '.join(names)}" for ref, names in manifest.items()
        )
    }


def _join(packet):
    manifest, lines, check, _ = _PACKETS[packet]
    slots = {
        (ref, dimension): [] for ref, dims in manifest.items() for dimension in dims
    }
    issues = []
    for i, (ref, dimension, value, unit) in enumerate(lines, 1):
        key = (ref, dimension)
        if key not in slots:
            issues.append(f"unmatched L{i}: {_line(ref, dimension, value, unit)}")
        else:
            slots[key].append((i, value, unit))
    joined = []
    for (ref, dimension), rows in slots.items():
        label = f"{ref}/{dimension}"
        if not rows:
            issues.append(f"missing {label}")
        elif len(rows) > 1:
            inputs = ", ".join(f"L{i} {value} {unit}" for i, value, unit in rows)
            issues.append(f"duplicate {label}: {inputs}")
        else:
            i, value, unit = rows[0]
            if unit in _CM:
                joined.append(f"{label}={_cm(value, unit)}")
            else:
                issues.append(
                    f"unknown unit L{i}: {_line(ref, dimension, value, unit)}"
                )
    return {
        "cm": "; ".join(joined),
        "issues": "; ".join(issues) or "none",
        "check": check,
    }


def _verify(check, expected):
    joined = dict(entry.split("=", 1) for entry in expected.split("; ") if entry)
    observations = _CHECKS[check]
    details = []
    agrees = 0
    for label, (value, unit) in sorted(observations.items()):
        measure = _cm(value, unit)
        prior = joined.get(label)
        if prior is None:
            details.append(f"{label}: only recheck {measure}")
        elif measure == prior:
            agrees += 1
        else:
            details.append(f"{label}: joined {prior}, recheck {measure}")
    return {
        "report": f"{agrees} of {len(joined)} joined values agree in cm"
        + (f"; {'; '.join(details)}" if details else "")
    }


def _file(packet):
    if _join(packet)["issues"] != "none":
        return {"filed": "Not filed: component join has exceptions."}
    return {"filed": f"Filed joined sizes for {packet} under {_PACKETS[packet][3]}."}


def _cases(rng, count, *, complete=None):
    eligible = tuple(
        packet
        for packet in _PACKETS
        if complete is None or (_join(packet)["issues"] == "none") == complete
    )
    for _ in range(count):
        yield {"packet": rng.choice(eligible)}


def _ready(rng, count):
    return _cases(rng, count, complete=True)


def _exceptions(rng, count):
    return _cases(rng, count, complete=False)


_FILE = User(
    (
        "Join {packet} and file the cm summary only if every required dimension has one supported reading and there are no extra lines. Otherwise just report the exceptions.",
        "For {packet}, publish joined sizes only on a clean join: one convertible line per expected dimension, no leftovers. Leave a messy packet unfiled.",
        "Please file the sizes for {packet} if the join is complete, unambiguous and has no unmatched lines; if not, show me what needs fixing instead.",
    )
)
_PACKET = Parameter(("packet", "garment_bundle"))
SIMULATIONS = {
    name: (direct_case, function)
    for name, function in (
        ("raw", _raw),
        ("requirements", _requirements),
        ("join", _join),
        ("verify", _verify),
        ("file", _file),
    )
}
SCHEMA = Schema(
    id="clothing_exchange_measurement_component_join",
    tools=(
        Tool(
            "raw",
            ("read_garment_tape_lines", "show_component_rows"),
            (
                "Show the original measurement lines in tape order.",
                "Read raw references, dimensions, values and units.",
            ),
            (_PACKET,),
        ),
        Tool(
            "requirements",
            ("read_expected_dimensions", "get_garment_manifest"),
            (
                "Read expected dimensions by garment reference.",
                "Show required measurement slots, not the tape values.",
            ),
            (_PACKET,),
        ),
        Tool(
            "join",
            ("join_garment_measurements", "resolve_tape_components"),
            (
                "Join tape rows by reference and dimension; normalize unique supported values.",
                "Return cm values, exceptions and the linked recheck.",
            ),
            (_PACKET,),
        ),
        Tool(
            "verify",
            ("compare_independent_tape", "verify_joined_sizes"),
            (
                "Compare joined cm values against separate tape readings by the same keys.",
                "Check attributed measurements against an independent observation.",
            ),
            (
                Parameter(("check", "remeasurement_slip")),
                Parameter(("expected", "joined_cm")),
            ),
        ),
        Tool(
            "file",
            ("file_joined_sizes", "publish_measurement_join"),
            (
                "File a complete component join with no exceptions.",
                "Publish clean joined measurements to the local exchange.",
            ),
            (_PACKET,),
        ),
    ),
    tasks=(
        Task(
            "raw_tape",
            (
                (
                    User(
                        (
                            "Show the raw tape lines for {packet} in their original order.",
                            "What was entered on each line of {packet}? No joining or converting yet.",
                            "Pull the unaltered garment measurements from {packet}, including line numbers.",
                        )
                    ),
                    Call("raw", packet="{packet}"),
                    Assistant(("{result.lines}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_manifest",
            (
                (
                    User(
                        (
                            "Which dimensions are required for each garment on {packet}?",
                            "Read the measurement requirements on {packet}, not the tape readings.",
                            "Show the garment keys and their expected size fields for {packet}.",
                        )
                    ),
                    Call("requirements", packet="{packet}"),
                    Assistant(("Expected: {result.dimensions}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "join_components",
            (
                (
                    User(
                        (
                            "Join {packet} by garment and dimension, in cm where justified. Keep any extra lines and flag missing or repeated readings.",
                            "Resolve the measurements on {packet} without assuming row order. Show the joined values and exceptions.",
                            "Which sizes can be attributed on {packet}? Give cm values, and keep duplicate, missing or unmatched lines visible.",
                        )
                    ),
                    Call("join", packet="{packet}"),
                    Assistant(("cm: {result.cm}\nExceptions: {result.issues}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_join",
            (
                (
                    User(
                        (
                            "Check the joined values for {packet} against its linked independent remeasurement.",
                            "Did the second tape agree with the cm sizes joined from {packet}? Compare by garment and dimension.",
                            "Verify the attribution on {packet} using the linked recheck. Call out size disagreements and gaps.",
                        )
                    ),
                    Call("join", save_as="joined", packet="{packet}"),
                    Call("verify", check="{joined.check}", expected="{joined.cm}"),
                    Assistant(("{result.report}. Join exceptions: {joined.issues}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_clean",
            (
                (
                    _FILE,
                    Call("join", save_as="joined", packet="{packet}"),
                    Call("file", packet="{packet}"),
                    Assistant(("{result.filed}",)),
                ),
            ),
            _ready,
        ),
        Task(
            "withhold_exceptions",
            (
                (
                    _FILE,
                    Call("join", packet="{packet}"),
                    Assistant(("Not filed. {result.issues}.",)),
                ),
            ),
            _exceptions,
        ),
    ),
    offer_all_tools=True,
)
