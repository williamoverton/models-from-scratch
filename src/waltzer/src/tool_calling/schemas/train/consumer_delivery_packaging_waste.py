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


MATERIALS = ("card", "film", "foam", "paper")


def _build_logs():
    rng = Random(8652)
    logs = {}
    for _ in range(150):
        log = f"{rng.randrange(16**12):012x}"
        shipments = {}
        for delivery in "AB":
            labels = rng.sample(MATERIALS, rng.randint(2, 3))
            masses = [10 * rng.randint(1, 24) for _ in labels]
            missing = rng.choice((None, None, None, *labels))
            parts = []
            for i, (label, grams) in enumerate(zip(labels, masses)):
                grams += rng.choice((0, 0, 0, 0, 1))
                value = f"{Decimal(grams).scaleb(-3):f}kg" if i % 2 else f"{grams}g"
                parts.append(f"{label}={'?' if label == missing else value}")
            # The batch-scale reading is recorded separately from component weights.
            scale = sum(masses) + rng.choice((0, 0, 0, -5, 10))
            shipments[delivery] = (" ".join(parts), missing, ", ".join(labels), scale)
        logs[log] = shipments
    return logs


LOGS = _build_logs()


def _pieces(log, deliveries):
    rows = {key: LOGS[log][key][0] for key in deliveries}
    return {
        "rows": " | ".join(rows.values()),
        "missing": ", ".join(
            f"{key} {LOGS[log][key][1]}" for key in rows if LOGS[log][key][1]
        )
        or "none",
    }


def _weigh(rows, material):
    known_grams = Decimal(0)
    missing = 0
    for label, value in (entry.split("=", 1) for entry in rows.split() if entry != "|"):
        if material != "all" and label != material:
            continue
        if value == "?":
            missing += 1
        elif value.endswith("kg"):
            known_grams += Decimal(value[:-2]) * 1000
        else:
            known_grams += Decimal(value[:-1])
    return {"grams": format(known_grams.normalize(), "f"), "missing": missing}


def _checklist(log, delivery):
    return LOGS[log][delivery][2]


def _scale(log, delivery):
    return {"grams": LOGS[log][delivery][3]}


def _check(parts, scale):
    gap = Decimal(parts) - Decimal(scale)
    return {
        "status": "agree" if gap == 0 else "disagree",
        "gap": format(gap.normalize(), "f"),
    }


def _cases(rng, count, *, complete=None):
    pairs = tuple(
        (log, key)
        for log, deliveries in LOGS.items()
        for key, shipment in deliveries.items()
        if complete is None or complete == (shipment[1] is None)
    )
    for _ in range(count):
        log, delivery = rng.choice(pairs)
        materials = tuple(part.split("=")[0] for part in LOGS[log][delivery][0].split())
        yield {"log": log, "delivery": delivery, "material": rng.choice(materials)}


LOG = Parameter(("log", "packing_ref"))
DELIVERY = Parameter(("delivery", "parcel"))
ONE = Call("pieces", save_as="pieces", log="{log}", deliveries="{delivery}")
BOTH = Call("pieces", save_as="pieces", log="{log}", deliveries="AB")
TOTAL = Call("weigh", save_as="mass", rows="{pieces.rows}", material="all")
SCALE = Call("scale", save_as="scale", log="{log}", delivery="{delivery}")
DELIVERY_TOTAL = User(
    (
        "Give the exact packaging weight in grams from the component records for delivery {delivery} in {log}. If any weight is absent, tell me which instead.",
        "For {log}, add up all packaging on delivery {delivery} in grams only if every piece has a weight. Otherwise name the gap.",
        "Can we get a complete gram total for delivery {delivery}'s packaging in {log}? Use component weights and flag any missing record rather than estimating.",
    )
)

SCHEMA = Schema(
    "consumer_delivery_packaging_waste",
    (
        Tool(
            "pieces",
            ("piece_weights", "read_packing_rows"),
            (
                "Read component weights for A, B or AB: g, kg or ? for missing.",
                "Get material weight entries for one or both deliveries (A, B, AB).",
            ),
            (LOG, Parameter(("deliveries", "delivery_selection"))),
        ),
        Tool(
            "weigh",
            ("sum_packaging", "convert_and_sum"),
            (
                "Sum rows in grams for a named material or all; count missing weights.",
                "Convert component weights to grams and aggregate by chosen material (or all).",
            ),
            (
                Parameter(("rows", "component_rows")),
                Parameter(("material", "material_filter")),
            ),
        ),
        Tool(
            "checklist",
            ("packing_checklist", "declared_materials"),
            (
                "Read the declared materials for a delivery, without weights.",
                "Look up a delivery's packaging inventory by material name.",
            ),
            (LOG, DELIVERY),
        ),
        Tool(
            "scale",
            ("batch_scale_grams", "scale_receipt"),
            (
                "Read the separate packaging batch-scale measurement in grams.",
                "Get the recorded whole-delivery packaging weight from the scale.",
            ),
            (LOG, DELIVERY),
        ),
        Tool(
            "check",
            ("check_mass", "reconcile_weights"),
            (
                "Compare component and scale grams; gap is parts minus scale.",
                "Flag whether an aggregated weight agrees with an independent scale reading.",
            ),
            (
                Parameter(("parts", "component_grams")),
                Parameter(("scale", "scale_grams")),
            ),
        ),
    ),
    (
        Task(
            "delivery_complete",
            (
                (
                    DELIVERY_TOTAL,
                    ONE,
                    TOTAL,
                    Assistant(
                        ("Delivery {delivery}'s packaging totals {mass.grams} g.",)
                    ),
                ),
            ),
            partial(_cases, complete=True),
        ),
        Task(
            "delivery_missing",
            (
                (
                    DELIVERY_TOTAL,
                    ONE,
                    Assistant(
                        ("No exact total: the weight is missing for {pieces.missing}.",)
                    ),
                ),
            ),
            partial(_cases, complete=False),
        ),
        Task(
            "material_across_deliveries",
            (
                (
                    User(
                        (
                            "Across deliveries A and B in {log}, how many grams of {material} were measured? Say how many {material} entries lack weights.",
                            "For {log}, total the known {material} weights in grams from both A and B, and count unweighed {material} pieces.",
                            "Ignore other materials. In A plus B of {log}, give the measured grams of {material} and its missing-weight count.",
                        )
                    ),
                    BOTH,
                    Call(
                        "weigh",
                        save_as="mass",
                        rows="{pieces.rows}",
                        material="{material}",
                    ),
                    Assistant(
                        (
                            "Known {material} weight: {mass.grams} g across A and B; {mass.missing} component entries lack weights.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "materials_only",
            (
                (
                    User(
                        (
                            "Which packaging materials were declared on delivery {delivery} in {log}? I don't need weights.",
                            "Read the packing checklist for {log}, delivery {delivery}, and give me the material names.",
                            "For delivery {delivery} in {log}, list what the packaging inventory calls the materials.",
                        )
                    ),
                    Call("checklist", log="{log}", delivery="{delivery}"),
                    Assistant(("Declared materials: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scale_only",
            (
                (
                    User(
                        (
                            "What does the scale receipt say for packaging on {delivery} in {log}?",
                            "In {log}, give the whole-packaging scale reading for delivery {delivery}, not the sum of components.",
                            "Look up the separate batch-scale measurement in grams for {log}, delivery {delivery}.",
                        )
                    ),
                    SCALE,
                    Assistant(
                        ("The scale logged {scale.grams} g for delivery {delivery}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "For {log}, delivery {delivery}, the component weights are complete. Compute their total and check it against the packaging scale receipt.",
                            "Compare delivery {delivery}'s complete component sum in {log} to its separate batch-scale measurement.",
                            "Verify the packaging weight for delivery {delivery} in {log}: add its complete piece records and reconcile against the scale.",
                        )
                    ),
                    ONE,
                    TOTAL,
                    SCALE,
                    Call("check", parts="{mass.grams}", scale="{scale.grams}"),
                    Assistant(
                        (
                            "Parts total {mass.grams} g; scale {scale.grams} g. They {result.status} (parts minus scale: {result.gap} g).",
                        )
                    ),
                ),
            ),
            partial(_cases, complete=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pieces": (direct_case, _pieces),
    "weigh": (direct_case, _weigh),
    "checklist": (direct_case, _checklist),
    "scale": (direct_case, _scale),
    "check": (direct_case, _check),
}
