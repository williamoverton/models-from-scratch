"""Compare corroborated catalogue dimensions on the same measurement basis."""

from decimal import Decimal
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


_BASES = {
    "overall width": "Outside edge to outside edge in display configuration.",
    "seat height": "Floor to the top of the unloaded seat.",
    "packed depth": "Outside depth of the shipping carton.",
}
_MM = {"mm": Decimal(1), "cm": Decimal(10), "in": Decimal("25.4")}
_NEARBY_BASIS = {
    "overall width": "inside width",
    "seat height": "loaded seat height",
    "packed depth": "display depth",
}


def _fixtures():
    rng = Random(217)
    ids = iter(rng.sample(range(10000, 99999), 2400))
    for _ in range(1200):
        dossier, proof = (f"{next(ids)}" for _ in range(2))
        left, right = rng.choice(
            ("Ash / Cove", "Reed / Moss", "Fern / Elm", "Sable / Hill")
        ).split(" / ")
        listing, maker, observed = {}, {}, {}
        for side, basis in ((s, b) for s in (left, right) for b in _BASES):
            key = side, basis
            inches = rng.randrange(14, 30)
            mm = inches * _MM["in"]
            listing_unit = rng.choice(tuple(_MM))
            listing[key] = (
                mm / _MM[listing_unit],
                listing_unit if rng.randrange(12) else None,
                basis,
            )
            status = rng.choice(("same",) * 6 + ("missing", "different", "other basis"))
            if status != "missing":
                reading = (
                    inches + rng.choice((-1, 1, 2)) if status == "different" else inches
                )
                unit = rng.choice(tuple(_MM))
                recorded_basis = (
                    _NEARBY_BASIS[basis] if status == "other basis" else basis
                )
                maker[key] = (reading * _MM["in"] / _MM[unit], unit, recorded_basis)
            # A physical reread is a separate observation; it can find a new value
            # or be unable to measure a basis even when the paperwork agrees.
            audit = rng.choice((inches, inches, inches, inches + 1, None))
            if audit is not None:
                observed[key] = audit * _MM["in"], "mm", basis
        yield dossier, proof, (left, right, listing), maker, (left, right, observed)


_ROWS, _PROOFS = {}, {}
for _dossier, _proof, _listing_record, _maker_record, _observation in _fixtures():
    _ROWS[_dossier] = _proof, _listing_record, _maker_record
    _PROOFS[_proof] = _observation


def _text(value, unit):
    return f"{format(value.normalize(), 'f')} {unit or '(unit unstated)'}"


def _raw(dossier, basis, source):
    _, (left, right, listing), maker = _ROWS[dossier]
    records = listing if source == "listing" else maker
    readings = []
    for side in (left, right):
        record = records.get((side, basis))
        if record is None:
            readings.append(f"{side}: not stated")
            continue
        value, unit, recorded_basis = record
        qualifier = "" if recorded_basis == basis else f" ({recorded_basis} instead)"
        readings.append(f"{side}: {_text(value, unit)}{qualifier}")
    return "; ".join(readings)


def _listing(dossier, basis):
    return _raw(dossier, basis, "listing")


def _maker(dossier, basis):
    return _raw(dossier, basis, "maker")


def _basis(basis):
    return _BASES[basis]


def _mm(reading):
    value, unit, _ = reading
    return value * _MM[unit]


def _pair(left, right, records, basis, unit):
    return "/".join(
        _text(_mm(records[side, basis]) / _MM[unit], unit) for side in (left, right)
    )


def _crosswalk(dossier, bases, unit):
    proof, (left, right, listings), makers = _ROWS[dossier]
    pairs, exclusions = [], []
    for basis in bases.split(", "):
        gaps = []
        for side in (left, right):
            key = side, basis
            if key not in makers:
                gaps.append(f"{side} lacks maker entry")
            elif makers[key][2] != basis:
                gaps.append(f"{side} maker uses {_NEARBY_BASIS[basis]}")
            elif listings[key][1] is None:
                gaps.append(f"{side} seller unit unstated")
            elif _mm(makers[key]) != _mm(listings[key]):
                gaps.append(f"{side} sources conflict")
        if gaps:
            exclusions.append(f"{basis}: {', '.join(gaps)}")
        else:
            pairs.append(f"{basis}: {_pair(left, right, makers, basis, unit)}")
    return {
        "items": f"{left}/{right}",
        "pairs": "; ".join(pairs) or "none",
        "exclusions": "; ".join(exclusions) or "none",
        "proof": proof,
    }


def _audit(proof, unit, pairs):
    if pairs == "none":
        return "no corroborated pair to verify"
    left, right, observations = _PROOFS[proof]
    findings = []
    for row in pairs.split("; "):
        basis, _, primary = row.partition(": ")
        statuses = []
        for side, expected in zip((left, right), primary.split("/"), strict=True):
            reading = observations.get((side, basis))
            if reading is None:
                statuses.append(f"{side} reread missing")
                continue
            observed = _text(_mm(reading) / _MM[unit], unit)
            statuses.append(
                f"{side} matches"
                if observed == expected
                else f"{side} differs ({observed})"
            )
        findings.append(f"{basis}: {', '.join(statuses)}")
    return "; ".join(findings)


def _cases(rng, count, *, checkable=None):
    for dossier in rng.sample(
        tuple(_ROWS), len(_ROWS) if checkable is not None else count
    ):
        bases = ", ".join(rng.sample(tuple(_BASES), rng.choice((2, 3))))
        unit = rng.choice(tuple(_MM))
        if (
            checkable is not None
            and (_crosswalk(dossier, bases, unit)["pairs"] != "none") != checkable
        ):
            continue
        yield {
            "dossier": dossier,
            "bases": bases,
            "basis": rng.choice(tuple(_BASES)),
            "unit": unit,
        }
        count -= 1
        if not count:
            return


def _task(task_id, prompts, calls, reply, *, checkable=None):
    return Task(
        task_id,
        ((User(prompts), *calls, Assistant((reply,))),),
        partial(_cases, checkable=checkable),
    )


_DOSSIER = Parameter(("dossier", "catalogue_pair"))
_BASIS = Parameter(("basis", "measurement_kind"))
_UNIT = Parameter(("unit", "output_unit"))
_COMPARE = Call(
    "crosswalk",
    dossier="{dossier}",
    bases="{bases}",
    unit="{unit}",
    save_as="comparison",
)
_RESULT = "{comparison.items}, respectively: {comparison.pairs}. Blocked bases: {comparison.exclusions}."
_VERIFY = (
    "Compare {bases} in {unit} for {dossier}, then check any usable pair against the independent reread.",
    "For {dossier}, I need the corroborated {bases} in {unit}, independently checked where comparable.",
    "Show {bases} in {unit} for {dossier} where the paperwork agrees; tell me if a separate measurement differs.",
)

SCHEMA = Schema(
    "furniture_catalogue_dimension_basis_crosswalk",
    (
        Tool(
            "crosswalk",
            ("compare_dimensions", "crosswalk_measurements"),
            (
                "Compare requested bases only where listing and maker agree for both items.",
                "Normalize corroborated same-basis pairs; flag gaps and conflicts.",
            ),
            (_DOSSIER, Parameter(("bases", "requested_bases")), _UNIT),
        ),
        Tool(
            "listing",
            ("read_listing_sizes", "seller_measurements"),
            (
                "Read both seller entries for one basis in their printed units.",
                "Fetch original listing dimensions without normalization.",
            ),
            (_DOSSIER, _BASIS),
        ),
        Tool(
            "maker",
            ("read_maker_sizes", "maker_card_dimensions"),
            (
                "Read both maker entries for one basis, including omissions.",
                "Fetch the original maker dimensions for a measurement kind.",
            ),
            (_DOSSIER, _BASIS),
        ),
        Tool(
            "basis",
            ("define_dimension_basis", "measurement_scope"),
            (
                "Explain what a catalogue measurement includes.",
                "Read the measurement glossary, not item sizes.",
            ),
            (_BASIS,),
        ),
        Tool(
            "audit",
            ("verify_dimension_rows", "check_independent_reread"),
            (
                "Check comparison rows against independent readings using the returned proof reference.",
                "Compare corroborated rows with a separate observation; report mismatches.",
            ),
            (
                Parameter(("proof", "reread_ref")),
                _UNIT,
                Parameter(("pairs", "corroborated_rows")),
            ),
        ),
    ),
    (
        _task(
            "compare_requested_bases",
            (
                "Compare {bases} in {unit} for catalogue pair {dossier}. Skip any basis the paperwork can't corroborate.",
                "For {dossier}, which of {bases} can I compare in {unit}? Keep the gaps visible.",
                "Put {bases} side by side in {unit} for {dossier}, but only where both entries are backed up.",
            ),
            (_COMPARE,),
            _RESULT,
        ),
        _task(
            "verify_requested_bases",
            _VERIFY,
            (
                _COMPARE,
                Call(
                    "audit",
                    proof="{comparison.proof}",
                    unit="{unit}",
                    pairs="{comparison.pairs}",
                ),
            ),
            _RESULT + " Independent check: {result}.",
            checkable=True,
        ),
        _task(
            "verify_no_comparable_basis",
            _VERIFY,
            (_COMPARE,),
            "No comparable {comparison.items} pair to verify. {comparison.exclusions}.",
            checkable=False,
        ),
        _task(
            "transcribe_listing",
            (
                "What {basis} did the seller print for each item in {dossier}? Leave the units alone.",
                "Read the original listing's {basis} for {dossier}; don't substitute maker figures.",
                "I need the seller's exact {basis} entries for pair {dossier}, not a comparison.",
            ),
            (Call("listing", dossier="{dossier}", basis="{basis}"),),
            "Seller entries: {result}.",
        ),
        _task(
            "inspect_maker_card",
            (
                "Does the maker card give {basis} for both pieces in {dossier}? Show that card only.",
                "Read {basis} from the maker records for {dossier}, keeping any gaps and original units.",
                "For {dossier}, what did the maker actually state for {basis}? Don't fill from the listing.",
            ),
            (Call("maker", dossier="{dossier}", basis="{basis}"),),
            "Maker entries: {result}.",
        ),
        _task(
            "clarify_basis_before_selecting",
            (
                "I'm not ready to compare pair {dossier}. What exactly does {basis} cover here?",
                "Before I pick fields for {dossier}, define {basis}; no item figures yet.",
                "For my {dossier} notes, is {basis} a packaging or furniture measurement? Just give the catalogue definition.",
            ),
            (Call("basis", basis="{basis}"),),
            "{basis}: {result}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolver)
    for tool, resolver in (
        ("crosswalk", _crosswalk),
        ("listing", _listing),
        ("maker", _maker),
        ("basis", _basis),
        ("audit", _audit),
    )
}
