"""Resolve fictional receipt units at the line and section scopes only."""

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
_rng = Random(39681)
_RECEIPTS = {}
_LEDGER = {}
for number, ledger_id in zip(
    _rng.sample(range(1000, 9000), 240),
    _rng.sample(range(1000, 9000), 240),
    strict=True,
):
    receipt, ledger = f"R{number}", f"L{ledger_id}"
    sections = _rng.sample(("intake", "counter", "returns", "refit"), 2)
    dimensions = _rng.sample(("chest", "waist", "hip", "sleeve", "hem"), 4)
    garments = [f"G{n}" for n in _rng.sample(range(11, 99), 2)]
    lines = []
    ledger_rows = {}
    for index, section in enumerate(sections):
        header = (
            _rng.choice((*_CM, "?")) if index == 0 else _rng.choice((*_CM, "?", ""))
        )
        lines.append(f"[{section}]" + (f" unit={header}" if header else ""))
        entries = []
        for j, dimension in enumerate(dimensions[2 * index : 2 * index + 2]):
            garment = garments[j]
            override = _rng.choice(("", "", "", *_CM, "pt"))
            effective = override or header
            witness_unit = effective if effective in _CM else _rng.choice(tuple(_CM))
            value = (
                _rng.randrange(24, 39)
                if witness_unit == "in"
                else _rng.randrange(62, 96)
            )
            if witness_unit == "mm":
                value *= 10
            parts = [f"ref={garment}", f"dim={dimension}", f"size={value}"]
            if override:
                parts.append(f"unit={override}")
            _rng.shuffle(parts)
            entries.append(" ".join(parts))
            key = f"{section}/{garment}/{dimension}"
            ledger_rows[key] = (
                Decimal(value) + Decimal(_rng.choice(("0", "0", "0.5", "-1"))),
                witness_unit,
            )
        _rng.shuffle(entries)
        lines.extend(entries)
    _RECEIPTS[receipt] = (
        tuple(lines),
        sections,
        ledger,
        f"S{_rng.randrange(10000, 99999)}",
    )
    _LEDGER[ledger] = ledger_rows


def _rows(receipt):
    for line in _RECEIPTS[receipt][0]:
        if line.startswith("["):
            head, _, tail = line.partition("]")
            section = head[1:]
            header = tail.removeprefix(" unit=")
            continue
        parts = dict(part.split("=", 1) for part in line.split())
        label = f"{section}/{parts['ref']}/{parts['dim']}"
        unit = parts.get("unit", header)
        basis = "line" if "unit" in parts else "header" if header else "none"
        yield section, label, parts["size"], unit, basis


def _cm(value, unit):
    return format((Decimal(value) * _CM[unit]).normalize(), "f")


def _raw(receipt):
    return {"text": "\n".join(_RECEIPTS[receipt][0])}


def _units(receipt, section):
    resolved = []
    for current, label, _, unit, basis in _rows(receipt):
        if section == current:
            status = unit or "missing"
            if unit and unit not in _CM:
                status += " (unknown)"
            resolved.append(f"{label.split('/', 1)[1]}: {status} via {basis}")
    return {"units": "; ".join(resolved)}


def _normalize(receipt):
    values = []
    unresolved = []
    for _, label, value, unit, basis in _rows(receipt):
        if unit in _CM:
            values.append(f"{label}={_cm(value, unit)}")
        else:
            unresolved.append(f"{label}: {value} {unit or '(no unit)'} [{basis}]")
    return {
        "cm": "; ".join(values),
        "unresolved": "; ".join(unresolved),
        "ledger": _RECEIPTS[receipt][2],
    }


def _audit(ledger, expected):
    copied = dict(entry.split("=", 1) for entry in expected.split("; ") if entry)
    findings = []
    for label, (value, unit) in sorted(_LEDGER[ledger].items()):
        observed = _cm(value, unit)
        if label not in copied:
            findings.append(f"{label}: ledger {observed}, receipt not comparable")
        elif copied[label] != observed:
            findings.append(f"{label}: receipt {copied[label]}, ledger {observed}")
    compared = copied.keys() & _LEDGER[ledger].keys()
    matched = sum(copied[label] == _cm(*_LEDGER[ledger][label]) for label in compared)
    return {
        "finding": f"{matched} of {len(compared)} comparable lines agree in cm"
        + (f"; {'; '.join(findings)}" if findings else "")
    }


def _file(receipt):
    if _normalize(receipt)["unresolved"]:
        return {"status": "Not filed: unresolved units."}
    return {
        "status": f"Filed normalized receipt {receipt}; record {_RECEIPTS[receipt][3]}."
    }


def _cases(rng, count, *, open_units=None):
    eligible = tuple(
        receipt
        for receipt in _RECEIPTS
        if open_units is None or bool(_normalize(receipt)["unresolved"]) == open_units
    )
    for _ in range(count):
        receipt = rng.choice(eligible)
        yield {"receipt": receipt, "section": rng.choice(_RECEIPTS[receipt][1])}


def _known(rng, count):
    return _cases(rng, count, open_units=False)


def _unresolved(rng, count):
    return _cases(rng, count, open_units=True)


_FILE = User(
    (
        "Normalize receipt {receipt} to cm and file it only if each line has a known unit. Otherwise leave it unfiled and tell me what is unresolved.",
        "Please file the cm version of {receipt} if every line can be converted. If not, show the valid conversions and the exceptions without filing.",
        "Go ahead and file {receipt} once all units are supported; if any aren't, report the cm entries and the gaps instead.",
    )
)
_RECEIPT = Parameter(("receipt", "intake_slip"))
SIMULATIONS = {
    name: (direct_case, function)
    for name, function in (
        ("raw", _raw),
        ("units", _units),
        ("normalize", _normalize),
        ("audit", _audit),
        ("file", _file),
    )
}
SCHEMA = Schema(
    id="clothing_exchange_receipt_unit_header_inheritance",
    tools=(
        Tool(
            "raw",
            ("read_exchange_receipt", "get_receipt_source"),
            (
                "Show the original sections and receipt lines.",
                "Read a receipt verbatim, without conversion.",
            ),
            (_RECEIPT,),
        ),
        Tool(
            "units",
            ("explain_section_units", "section_unit_sources"),
            (
                "Trace each line's effective unit in one section.",
                "Distinguish line overrides, inherited headers and missing units.",
            ),
            (_RECEIPT, Parameter(("section", "receipt_block"))),
        ),
        Tool(
            "normalize",
            ("normalize_receipt_sizes", "receipt_values_in_cm"),
            (
                "Convert supported units to cm and retain exceptions and the ledger link.",
                "Read line components by name and normalize under scoped headers.",
            ),
            (_RECEIPT,),
        ),
        Tool(
            "audit",
            ("verify_against_counter_ledger", "compare_receipt_ledger"),
            (
                "Compare normalized line values with independent counter readings.",
                "Check provided cm values by section, garment and dimension in a linked ledger.",
            ),
            (
                Parameter(("ledger", "counter_book")),
                Parameter(("expected", "cm_lines")),
            ),
        ),
        Tool(
            "file",
            ("file_normalized_receipt", "archive_cm_receipt"),
            (
                "File a fully convertible receipt in the local exchange archive.",
                "Record normalized sizes only if all lines have known units.",
            ),
            (_RECEIPT,),
        ),
    ),
    tasks=(
        Task(
            "read_source",
            (
                (
                    User(
                        (
                            "Show {receipt} verbatim, including its section headers and inline fields.",
                            "What does the unconverted receipt {receipt} say?",
                            "Pull the original receipt text for {receipt} in its printed order.",
                        )
                    ),
                    Call("raw", receipt="{receipt}"),
                    Assistant(("{result.text}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "trace_section",
            (
                (
                    User(
                        (
                            "On {receipt}, explain where each unit in the {section} section came from.",
                            "Which lines in {receipt}'s {section} block override the header, inherit it or lack a unit?",
                            "Check the effective units in section {section} of {receipt} without converting the values.",
                        )
                    ),
                    Call("units", receipt="{receipt}", section="{section}"),
                    Assistant(("{result.units}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "normalize",
            (
                (
                    User(
                        (
                            "Convert {receipt} to exact cm values where possible; keep lines with unresolved units.",
                            "Give me the cm view of {receipt}, with any unit exceptions. Don't file it.",
                            "Interpret {receipt}'s section defaults and line overrides. List the cm entries and anything you couldn't convert.",
                        )
                    ),
                    Call("normalize", receipt="{receipt}"),
                    Assistant(
                        ("cm: {result.cm}\nUnresolved lines: {result.unresolved}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Check the converted values on {receipt} against the linked counter ledger.",
                            "Can the independent counter readings confirm {receipt}'s cm values? Flag differences and uncomparable lines.",
                            "Reconcile receipt {receipt} with its linked ledger; don't file anything.",
                        )
                    ),
                    Call("normalize", save_as="normalized", receipt="{receipt}"),
                    Call(
                        "audit",
                        ledger="{normalized.ledger}",
                        expected="{normalized.cm}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_complete",
            (
                (
                    _FILE,
                    Call("normalize", save_as="normalized", receipt="{receipt}"),
                    Call("file", receipt="{receipt}"),
                    Assistant(("{result.status}",)),
                ),
            ),
            _known,
        ),
        Task(
            "file_withheld",
            (
                (
                    _FILE,
                    Call("normalize", receipt="{receipt}"),
                    Assistant(
                        ("Not filed. cm: {result.cm}\nUnresolved: {result.unresolved}",)
                    ),
                ),
            ),
            _unresolved,
        ),
    ),
    offer_all_tools=True,
)
