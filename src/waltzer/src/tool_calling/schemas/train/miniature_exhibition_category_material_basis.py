"""Compare visible-area and structural-mass categories on independent evidence."""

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


MATERIALS = ("paper", "clay", "wood", "glass", "felt", "resin")
POLICY = "Surface: largest exposed area. Construction: largest structural mass. List co-leaders for a tie. An unknown measurement leaves that basis unresolved."


def _leaders(measurements):
    """Return every tied leader, or unknown when a measurement is missing."""
    if None in measurements.values():
        return "unknown"
    largest = max(measurements.values())
    return " / ".join(
        sorted(name for name, value in measurements.items() if value == largest)
    )


def _measure(rng, materials):
    """Generate one measurement set and independently vary completeness and ties."""
    values = rng.sample(range(31), len(materials))
    outcome = rng.randrange(5)
    if outcome == 0:
        values[values.index(min(values))] = max(values)
    elif outcome == 1:
        values[rng.randrange(len(values))] = None
    return dict(zip(materials, values))


def _audit(current, archived):
    """Compare a single basis, preserving ties and gaps in current evidence."""
    if current == "unknown":
        return "unverified (a measurement is missing)"
    supported = f"joint leaders {current}" if "/" in current else current
    if current == archived:
        return f"matches ({supported})"
    return f"differs (card: {archived}; current: {supported})"


def _build():
    """Create separate surface surveys, mass ledgers and archived judging cards."""
    rng = Random(43059)
    records = {}
    pools = {key: [] for key in ("unique", "tie", "missing", "hold", "audit_complete")}
    for number in rng.sample(range(10000, 99999), 2400):
        exhibit = f"E{number}"
        model = rng.choice(
            (
                "miniature orchard",
                "toy tram",
                "model gazebo",
                "dollhouse",
                "model greenhouse",
            )
        )
        materials = rng.sample(MATERIALS, 3)
        area, mass = (_measure(rng, materials) for _ in range(2))
        surface, structure = _leaders(area), _leaders(mass)
        basis = (
            "missing"
            if "unknown" in (surface, structure)
            else "tie"
            if "/" in surface + structure
            else "unique"
        )
        # The archived card can carry a category from before a measurement correction.
        old_area = {
            name: value if value is not None else rng.randint(2, 30)
            for name, value in area.items()
        }
        old_mass = {
            name: value if value is not None else rng.randint(2, 30)
            for name, value in mass.items()
        }
        if rng.choice((True, False)):
            old_area[rng.choice(materials)] += 30
        if rng.choice((True, False)):
            old_mass[rng.choice(materials)] += 30
        card = {"surface": _leaders(old_area), "structure": _leaders(old_mass)}
        records[exhibit] = (area, mass, card, model)
        case = {
            "exhibit": exhibit,
            "surface": surface,
            "structure": structure,
            "surface_audit": _audit(surface, card["surface"]),
            "structure_audit": _audit(structure, card["structure"]),
        }
        pools[basis].append(case)
        if basis != "unique":
            pools["hold"].append(case)
        if basis != "missing":
            pools["audit_complete"].append(case)
    return records, pools, pools["unique"] + pools["tie"] + pools["missing"]


RECORDS, POOLS, ALL = _build()


def _policy(exhibit):
    """Read the show's distinct material rules."""
    return POLICY


def _measurements(exhibit, *, index, unit):
    """Read one observed quantity per component material."""
    record = RECORDS[exhibit]
    values = ", ".join(
        f"{name} {f'{value}{unit}' if value is not None else '?'}"
        for name, value in record[index].items()
    )
    return {"model": record[3], "values": values} if index == 0 else {"values": values}


def _card(exhibit):
    """Read the independent judging card without recalculating it."""
    return RECORDS[exhibit][2]


def _save(exhibit, surface, structure):
    """Accept a draft only for two unique, evidence-backed categories."""
    area, mass, _, _ = RECORDS[exhibit]
    expected = (_leaders(area), _leaders(mass))
    valid = (
        all(value in MATERIALS for value in expected)
        and (surface, structure) == expected
    )
    return {"status": "saved" if valid else "not saved"}


def _cases(rng, count, *, outcome):
    """Sample the common setting or an evidence outcome."""
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, steps, reply, outcome=None):
    """Construct one deterministic trace per evidence outcome."""
    return Task(
        key, ((request, *steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "display_ref"))
RULE = Call("rule", exhibit="{exhibit}")
AREA = Call("area", exhibit="{exhibit}", save_as="area")
MASS = Call("mass", exhibit="{exhibit}", save_as="mass")
CARD = Call("card", exhibit="{exhibit}", save_as="card")
DRAFT = Call(
    "draft",
    exhibit="{exhibit}",
    surface="{surface}",
    structure="{structure}",
    save_as="draft",
)
BASIS = (RULE, AREA, MASS)
COMPARE_REQUEST = User(
    (
        "Compare the two material categories for {exhibit} under the show rules. Call out ties and missing measurements.",
        "Which materials classify {exhibit} on the visible surface and principal construction bases? Use the measured evidence and don't guess.",
        "For {exhibit}, work out the surface and construction classifications from the two measurements and the rule. Don't change the card.",
    )
)
SAVE_REQUEST = User(
    (
        "Apply the material rules to both measurements for {exhibit}, and save categories to a draft only if both are unique.",
        "Draft the show categories for {exhibit} from the measurements. If either basis is tied or incomplete, don't save.",
        "Write a material-category draft for {exhibit} only if the show rule yields one surface material and one construction material.",
    )
)
VERIFY_REQUEST = User(
    (
        "Check whether {exhibit}'s archived judging card agrees with both categories justified by current measurements and rules.",
        "Audit the archived card for {exhibit} against the surface and construction results under the show rule, without editing it.",
        "Does the stored card for {exhibit} match the two classifications the current evidence supports? Read only.",
    )
)
CLASSIFICATIONS = "Visible surface: {surface}. Principal construction: {structure}."
AUDIT_RESULT = (
    "Visible surface: {surface_audit}. Principal construction: {structure_audit}."
)

SCHEMA = Schema(
    "miniature_exhibition_category_material_basis",
    (
        Tool(
            "rule",
            ("material_category_rule", "show_material_policy"),
            (
                "Read surface and construction category criteria.",
                "Fetch show rules for classifying material.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "area",
            ("visible_area_survey", "read_surface_measurements"),
            (
                "Read exposed area by material, in square centimeters.",
                "Fetch measured visible area by component material (? means unknown).",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "mass",
            ("structural_mass_ledger", "read_core_measurements"),
            (
                "Read structural mass by material, in grams.",
                "Fetch measured structural contribution by material (? means unknown).",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "card",
            ("archived_judging_card", "read_recorded_categories"),
            (
                "Read the archived surface and construction categories.",
                "Fetch the stored judging card, not a fresh estimate.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "draft",
            ("save_material_draft", "write_category_pair"),
            (
                "Save two uniquely supported categories to a draft.",
                "Write surface and construction material fields to a draft only.",
            ),
            (
                EXHIBIT,
                Parameter(("surface", "visible_material")),
                Parameter(("structure", "construction_material")),
            ),
        ),
    ),
    (
        _task(
            "area",
            User(
                (
                    "Read the visible area survey for {exhibit}, by material.",
                    "Which exposed areas did the observer record for {exhibit}?",
                    "Show the raw surface measurements for {exhibit}, including gaps.",
                )
            ),
            (AREA,),
            "Visible area: {area.values}.",
        ),
        _task(
            "mass",
            User(
                (
                    "Read the structural mass ledger for {exhibit}, by material.",
                    "What construction masses are on record for {exhibit}?",
                    "Give me the raw structural measurements for {exhibit}, not the categories.",
                )
            ),
            (MASS,),
            "Structural mass: {mass.values}.",
        ),
        _task(
            "card",
            User(
                (
                    "Quote the stored judging categories for {exhibit}.",
                    "What does the archived judging card say for {exhibit}?",
                    "Read {exhibit}'s old surface and construction categories, without reclassifying it.",
                )
            ),
            (CARD,),
            "The card says {card.surface} for surface and {card.structure} for construction.",
        ),
        _task("compare_unique", COMPARE_REQUEST, BASIS, CLASSIFICATIONS, "unique"),
        _task(
            "compare_tie",
            COMPARE_REQUEST,
            BASIS,
            CLASSIFICATIONS + " A slash marks joint leaders.",
            "tie",
        ),
        _task(
            "compare_missing",
            COMPARE_REQUEST,
            BASIS,
            CLASSIFICATIONS + " Unknown marks a missing measurement.",
            "missing",
        ),
        _task(
            "draft_unique",
            SAVE_REQUEST,
            (*BASIS, DRAFT),
            "Draft {draft.status}. " + CLASSIFICATIONS,
            "unique",
        ),
        _task(
            "draft_hold",
            SAVE_REQUEST,
            BASIS,
            "Nothing saved: both categories must be unique. " + CLASSIFICATIONS,
            "hold",
        ),
        _task(
            "verify_complete",
            VERIFY_REQUEST,
            (CARD, *BASIS),
            AUDIT_RESULT,
            "audit_complete",
        ),
        _task(
            "verify_missing", VERIFY_REQUEST, (CARD, *BASIS), AUDIT_RESULT, "missing"
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rule": (direct_case, _policy),
    "area": (direct_case, partial(_measurements, index=0, unit=" cm²")),
    "mass": (direct_case, partial(_measurements, index=1, unit=" g")),
    "card": (direct_case, _card),
    "draft": (direct_case, _save),
}
