"""Separate fictional exhibit makers, marketed brands, and distributors."""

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

FIRMS = (
    "Alder Works",
    "Dovekiln",
    "Ember Quay",
    "Juniper Loom",
    "Mallow Instruments",
    "Sedge Union",
)
OBJECTS = (
    "letter scale",
    "card index",
    "lantern viewer",
    "parcel counter",
    "shop clock",
)


def _fixtures():
    rng = Random(281402)
    refs = iter(rng.sample(range(10000, 99000), 4800))
    plates, cartons, invoices, registers = {}, {}, {}, {}
    for _ in range(1200):
        obj, carton, invoice, register = (f"MR{next(refs)}" for _ in range(4))
        maker, other, third = rng.sample(FIRMS, 3)
        brand = rng.choice((maker, other))
        distributor = rng.choice((maker, other, third))
        plates[obj] = {
            "object": rng.choice(OBJECTS),
            "maker": maker,
            "carton": carton,
            "invoice": invoice,
            "register": register,
        }
        cartons[carton] = brand
        invoices[invoice] = distributor
        registers[register] = rng.choice((maker, maker, other, None))
    return plates, cartons, invoices, registers


PLATES, CARTONS, INVOICES, REGISTERS = _fixtures()


def _cases(rng, count):
    for obj in rng.sample(tuple(PLATES), count):
        plate = PLATES[obj]
        yield {
            "obj": obj,
            "carton": plate["carton"],
            "invoice": plate["invoice"],
            "register": plate["register"],
        }


def _plate(obj):
    return PLATES[obj]


def _carton(carton):
    return {"brand": CARTONS[carton]}


def _invoice(invoice):
    return {"distributor": INVOICES[invoice]}


def _register(register):
    return {"maker": REGISTERS[register] or "not recorded"}


def _compare(register, plate_maker):
    maker = REGISTERS[register]
    if maker is None:
        return {
            "finding": "The production register does not name a maker; the plate is unverified."
        }
    if maker != plate_maker:
        return {
            "finding": f"The plate names {plate_maker}, but the register names {maker}. Leave the maker disputed."
        }
    return {"finding": f"The maker plate and production register both name {maker}."}


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "museum_technology_manufacturer_brand_role",
    (
        Tool(
            "plate",
            ("read_maker_plate", "artifact_plate"),
            (
                "Read the explicit maker line and linked records.",
                "Get the object's manufacturer plate and evidence links.",
            ),
            (Parameter(("obj", "artifact_ref")),),
        ),
        Tool(
            "carton",
            ("read_carton_brand", "box_marketed_as"),
            (
                "Read the marketed brand on the original carton.",
                "Find the brand from its packaging record.",
            ),
            (Parameter(("carton", "packaging_ref")),),
        ),
        Tool(
            "invoice",
            ("read_distribution_invoice", "shipment_distributor"),
            (
                "Read the named distributor on a shipment invoice.",
                "Get the distribution firm, not the maker.",
            ),
            (Parameter(("invoice", "shipment_ref")),),
        ),
        Tool(
            "register",
            ("read_production_register", "factory_maker_entry"),
            (
                "Read the maker named in the production register.",
                "Get the recorded builder from a factory entry.",
            ),
            (Parameter(("register", "production_ref")),),
        ),
        Tool(
            "compare",
            ("check_maker_attribution", "compare_maker_records"),
            (
                "Check a plate maker against the independent register.",
                "Compare supplied maker text with a production entry.",
            ),
            (
                Parameter(("register", "production_ref")),
                Parameter(("plate_maker", "named_maker")),
            ),
        ),
    ),
    (
        _task(
            "plate_maker",
            (
                "For {obj}, who is explicitly named as maker on the object plate?",
                "Read the maker line on {obj}, not the name it was sold under.",
                "What manufacturer attribution is stamped on {obj} itself?",
            ),
            Call("plate", obj="{obj}"),
            reply="The {result.object}'s maker plate names {result.maker}.",
        ),
        _task(
            "marketed_brand",
            (
                "What brand was {obj} sold under according to its carton {carton}?",
                "Read packaging record {carton} for the trade name, not the factory name.",
                "I only need the advertised brand on carton {carton}.",
            ),
            Call("carton", carton="{carton}"),
            reply="The carton gives the marketed brand as {result.brand}.",
        ),
        _task(
            "shipment_distributor",
            (
                "Who distributed {obj} according to invoice {invoice}?",
                "Read {invoice} for the shipping distributor, not the builder or trade name.",
                "Which company fills the distributor line on shipment invoice {invoice}?",
            ),
            Call("invoice", invoice="{invoice}"),
            reply="The invoice names {result.distributor} as distributor.",
        ),
        _task(
            "register_maker",
            (
                "For {obj}, read just the maker field in production register entry {register}.",
                "Which maker, if any, did the factory register put on file under {register}?",
                "Pull the factory's maker field from {register}. Don't substitute the badge name.",
            ),
            Call("register", register="{register}"),
            reply="Maker in the production register: {result.maker}.",
        ),
        _task(
            "source_roles",
            (
                "For {obj}, give separate maker, brand, and distributor fields with their sources. Keep any repeated names.",
                "Use {obj}'s plate and linked packaging and invoice to draft three source-attributed credits.",
                "Break out the maker on {obj}, its carton brand and its invoice distributor. Don't merge roles.",
            ),
            Call("plate", save_as="plate", obj="{obj}"),
            Call("carton", save_as="carton_reading", carton="{plate.carton}"),
            Call("invoice", invoice="{plate.invoice}"),
            reply="Maker (plate): {plate.maker}. Brand (carton): {carton_reading.brand}. "
            "Distributor (invoice): {result.distributor}.",
        ),
        _task(
            "verify_maker",
            (
                "Does the linked production register support {obj}'s maker plate? Report any disagreement, no edits.",
                "Cross-check {obj}'s maker attribution with its independent factory entry.",
                "For {obj}, compare the plate's maker line with the matching production entry and flag conflicts.",
            ),
            Call("plate", save_as="plate", obj="{obj}"),
            Call("compare", register="{plate.register}", plate_maker="{plate.maker}"),
            reply="{result.finding}",
        ),
        _task(
            "hold_maker_change",
            (
                "Someone wants to replace the maker of {obj} with the name on distribution invoice {invoice}. Read it but don't edit.",
                "Is the distributor on {invoice} enough to change who made {obj}? Check only that source.",
                "No maker evidence yet. Look up shipment invoice {invoice} for {obj}; leave the maker entry alone.",
            ),
            Call("invoice", invoice="{invoice}"),
            reply="The invoice names {result.distributor} as distributor. That doesn't establish manufacture; no change made.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "plate": (direct_case, _plate),
    "carton": (direct_case, _carton),
    "invoice": (direct_case, _invoice),
    "register": (direct_case, _register),
    "compare": (direct_case, _compare),
}
