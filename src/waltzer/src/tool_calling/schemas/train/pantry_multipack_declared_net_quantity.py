"""Reconcile carton net declarations with nested packet labels."""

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


def _mass(grams, kg):
    if kg:
        whole, fraction = divmod(grams, 1000)
        return f"{whole}.{fraction:03d} kg"
    return f"{grams} g"


def _grams(printed):
    value, unit = printed.split()
    return int(Decimal(value) * (1000 if unit == "kg" else 1))


def _build():
    rng = Random(29103)
    cartons, labels, layouts, counts = {}, {}, {}, {}
    for n in rng.sample(range(10000, 99999), 1000):
        box = f"BX{n}"
        label, layout, count = (f"{rng.getrandbits(40):010x}" for _ in range(3))
        trays, per_tray = rng.randint(2, 5), rng.randint(2, 8)
        extras, per_packet = (
            rng.randint(1, 4),
            rng.choice((25, 30, 40, 45, 50, 75, 100, 125)),
        )
        extra_grams = rng.choice((15, 20, 35, 50, None, None))
        nominal = trays * per_tray * per_packet + extras * (extra_grams or 0)
        declared = nominal + rng.choice((-25, 0, 0, 25, 50))
        cartons[box] = label, layout, count
        printed = _mass(per_packet, rng.choice((False, True)))
        extra_print = (
            None
            if extra_grams is None
            else _mass(extra_grams, rng.choice((False, True)))
        )
        labels[label] = box, _mass(declared, rng.choice((False, True)))
        layouts[layout] = box, trays, per_tray, printed, extras, extra_print
        counts[count] = (
            box,
            trays * per_tray + extras + rng.choice((-2, -1, 0, 0, 0, 1)),
        )
    return cartons, labels, layouts, counts


CARTONS, LABELS, LAYOUTS, COUNTS = _build()


def _outer(carton):
    ref = CARTONS[carton][0]
    return {"label_ref": ref, "carton_net": LABELS[ref][1]}


def _layout(carton):
    ref = CARTONS[carton][1]
    _, trays, per_tray, marked, extras, extra_marked = LAYOUTS[ref]
    loose_label = f"{extra_marked} each" if extra_marked else "weight unmarked"
    return {
        "layout_ref": ref,
        "print": f"{trays} trays × {per_tray} packets per tray × {marked} each; {extras} loose packets ({loose_label})",
    }


def _count(carton):
    ref = CARTONS[carton][2]
    return {"count_ref": ref, "counted_packets": COUNTS[ref][1]}


def _compare(label_ref, layout_ref):
    carton, printed = LABELS[label_ref]
    other, trays, per_tray, marked, extras, extra_marked = LAYOUTS[layout_ref]
    if carton != other:
        return {"finding": "label and layout belong to different cartons"}
    net = _grams(printed)
    known = trays * per_tray * _grams(marked)
    unknown = extras if extra_marked is None else 0
    if extra_marked is not None:
        known += extras * _grams(extra_marked)
    if known > net:
        finding = f"known packet mass exceeds the declaration by {known - net} g"
    elif unknown and known == net:
        finding = "the marked packets already equal the declaration; the unmarked contents make the total exceed it"
    elif unknown:
        finding = "the full sum is unknown; equality has not been established"
    elif known < net:
        finding = f"packet sum falls short of the declaration by {net - known} g"
    else:
        finding = "the complete packet sum matches the declaration"
    return {"outer_g": net, "known_g": known, "unmarked": unknown, "finding": finding}


def _verify(layout_ref, count_ref):
    carton, trays, per_tray, _, extras, _ = LAYOUTS[layout_ref]
    expected = trays * per_tray + extras
    other, actual = COUNTS[count_ref]
    if carton != other:
        return {"finding": "count and layout belong to different cartons"}
    return {
        "expected": expected,
        "finding": "agrees" if actual == expected else "disagrees",
    }


def _cases(rng, count):
    for carton in rng.sample(tuple(CARTONS), count):
        yield {"carton": carton}


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


CARTON = Parameter(("carton", "box_code"))
LABEL_REF = Parameter(("label_ref", "outer_key"))
LAYOUT_REF = Parameter(("layout_ref", "packet_key"))
COUNT_REF = Parameter(("count_ref", "tally_key"))
OUTER = Call("outer", save_as="outer", carton="{carton}")
LAYOUT = Call("layout", save_as="layout", carton="{carton}")
COUNT = Call("count", save_as="tally", carton="{carton}")
COMPARE = Call(
    "compare", label_ref="{outer.label_ref}", layout_ref="{layout.layout_ref}"
)
VERIFY = Call("verify", layout_ref="{layout.layout_ref}", count_ref="{tally.count_ref}")

SCHEMA = Schema(
    "pantry_multipack_declared_net_quantity",
    (
        Tool(
            "outer",
            ("read_outer_net", "carton_declaration"),
            (
                "Read the whole-carton printed net mass.",
                "Find the outer label total, not a per-packet value.",
            ),
            (CARTON,),
        ),
        Tool(
            "layout",
            ("read_packet_layout", "inner_weight_labels"),
            (
                "Read tray counts and individual packet markings.",
                "Show nested packet counts and printed unit weights.",
            ),
            (CARTON,),
        ),
        Tool(
            "count",
            ("read_physical_tally", "count_sheet_lookup"),
            (
                "Read the independently counted packets.",
                "Retrieve the stocktake packet tally.",
            ),
            (CARTON,),
        ),
        Tool(
            "compare",
            ("reconcile_carton_mass", "compare_printed_packet_sum"),
            (
                "Compare normalized packet weights to one outer net total.",
                "Sum marked packet masses and flag net gaps or missing weights.",
            ),
            (LABEL_REF, LAYOUT_REF),
        ),
        Tool(
            "verify",
            ("check_packet_tally", "verify_layout_count"),
            (
                "Compare the count sheet with the printed layout.",
                "Check actual versus expected packet count, not weight.",
            ),
            (LAYOUT_REF, COUNT_REF),
        ),
    ),
    (
        _task(
            "printed_outer",
            (
                "Only transcribe the outer net weight on {carton}.",
                "What net mass does the whole carton {carton} declare? No calculation needed.",
                "Read the package total printed on {carton}, not the packet amounts.",
            ),
            (OUTER,),
            "The carton declares {outer.carton_net} in total.",
        ),
        _task(
            "printed_inners",
            (
                "Show the inner tray and packet markings for {carton} as printed.",
                "How are the packets in {carton} laid out and what does each label say?",
                "Read the nesting and packet weights on {carton}; leave unmarked weights unknown.",
            ),
            (LAYOUT,),
            "The inner print reads: {layout.print}.",
        ),
        _task(
            "stocktake",
            (
                "What did stocktake actually count inside {carton}?",
                "Give me the physical packet tally for {carton}, not the printed count.",
                "Ignore the box layout for now. How many packets were counted in {carton}?",
            ),
            (COUNT,),
            "Stocktake counted {tally.counted_packets} packets.",
        ),
        _task(
            "reconcile_weight",
            (
                "Do the individual packet weights on {carton} add up to its declared carton net? Flag unmarked packets.",
                "Reconcile {carton}'s nested packet labels against its outer net in grams; don't assume missing weights.",
                "Check the combined weight from the tray and loose-packet labels on {carton} against the printed carton total.",
            ),
            (OUTER, LAYOUT, COMPARE),
            "Outer net: {result.outer_g} g. Known packet subtotal: {result.known_g} g; unmarked packets: {result.unmarked}. Finding: {result.finding}.",
        ),
        _task(
            "verify_stocktake",
            (
                "Compare what stocktake counted in {carton} with the printed packet layout, counts only.",
                "Does the actual packet tally for {carton} agree with how many packets the tray and loose-packet markings imply?",
                "Verify the layout count against the physical count for {carton}. Don't reconcile weight.",
            ),
            (COUNT, LAYOUT, VERIFY),
            "The printed layout implies {result.expected} packets; stocktake counted {tally.counted_packets}. The tally {result.finding}.",
        ),
        _task(
            "hold_carton_edit",
            (
                "I might correct {carton}'s catalog weight later. Before I decide, show only the current outer declaration.",
                "Don't enter a replacement mass for {carton} yet; I only have the carton label. What does it say?",
                "Read the net claim on {carton}. I haven't checked the packet weights or approved any edit.",
            ),
            (OUTER,),
            "The carton declares {outer.carton_net}. No catalog value was changed.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, read)
    for name, read in (
        ("outer", _outer),
        ("layout", _layout),
        ("count", _count),
        ("compare", _compare),
        ("verify", _verify),
    )
}
