"""Development only: matched menus for distinguishing adjacent count lookups."""

from random import Random

# Each adjacent pair swaps roles: both properties are requested independently.
# Fields are operation stem, service terminology, and a conversational equivalent.
_REGISTERS = (
    ("Rilvo", "depot", (
        ("paper_bales", "paper bales in storage", "stored bales of paper"),
        ("cardboard_bales", "cardboard bales in storage", "stored bales of cardboard"),
        ("glass_bins", "bins for glass", "glass recycling bins"),
        ("metal_bins", "bins for metal", "metal recycling bins"),
    )),
    ("Keldin", "hub", (
        ("parcel_intake", "parcels received today", "parcels that came in today"),
        ("parcel_dispatch", "parcels dispatched today", "parcels sent out today"),
        ("inbound_bays", "unloading bays", "bays for unloading"),
        ("outbound_bays", "loading bays", "bays for loading"),
    )),
    ("Mavren", "workshop", (
        ("washer_queue", "washing machines awaiting repair", "washers still waiting for repair"),
        ("dryer_queue", "dryers awaiting repair", "dryers still waiting for repair"),
        ("new_belts", "new drive belts on hand", "unused drive belts in stock"),
        ("used_belts", "used drive belts on hand", "secondhand drive belts in stock"),
    )),
    ("Tovek", "tile", (
        ("ridge_marks", "mapped ridges", "ridges marked on the map"),
        ("valley_marks", "mapped valleys", "valleys marked on the map"),
        ("lake_labels", "lake name labels", "labels showing lake names"),
        ("river_labels", "river name labels", "labels showing river names"),
    )),
    ("Belrix", "cabinet", (
        ("dial_gauges", "dial gauges", "gauges with dials"),
        ("digital_gauges", "digital gauges", "gauges with digital displays"),
        ("short_rules", "steel rulers under a metre long", "steel rulers shorter than one metre"),
        ("long_rules", "steel rulers over a metre long", "steel rulers longer than one metre"),
    )),
    ("Dunlo", "fleet", (
        ("van_leases", "leased vans", "vans on lease"),
        ("truck_leases", "leased trucks", "trucks on lease"),
        ("service_open", "open maintenance tickets", "maintenance tickets still open"),
        ("service_closed", "closed maintenance tickets", "maintenance tickets marked closed"),
    )),
    ("Orvyn", "warehouse", (
        ("oak_pallets", "oak pallets", "pallets made of oak"),
        ("pine_pallets", "pine pallets", "pallets made of pine"),
        ("small_crates", "crates marked small", "crates labelled as small"),
        ("large_crates", "crates marked large", "crates labelled as large"),
    )),
    ("Veska", "branch", (
        ("desk_units", "desktop computers in use", "desktops currently in use"),
        ("mobile_units", "laptop computers in use", "laptops currently in use"),
        ("colour_stock", "spare colour cartridges", "colour cartridges kept as spares"),
        ("black_stock", "spare black cartridges", "black cartridges kept as spares"),
    )),
    ("Peldra", "batch", (
        ("round_caps", "round end caps", "circular end caps"),
        ("square_caps", "square end caps", "square-shaped end caps"),
        ("brass_parts", "brass fittings", "fittings made of brass"),
        ("copper_parts", "copper fittings", "fittings made of copper"),
    )),
    ("Nerlo", "folder", (
        ("draft_forms", "draft forms", "forms in draft status"),
        ("final_forms", "finalised forms", "forms marked final"),
        ("scan_pages", "scanned pages", "pages captured by a scanner"),
        ("blank_pages", "blank pages", "empty pages"),
    )),
)

_REQUESTS = (
    "How many {term} does our {service} register show for {record}? Just the number.",
    "Please check {record} in our {service} records. I need the number of {phrase}. Digits only.",
    "For {record}, what's the count of {phrase} in our {service} log? Reply with the number alone.",
    "Can you look up the number of {term} for {record} in our {service} system? No words, just digits.",
    "I'm checking our {service} register. How many {phrase} are listed for {record}? Only send the number.",
)


def _tool(register, operation, suffix, opaque):
    """Describe the property even when the function name is uninformative."""
    service, entity, fields = register
    stem, term, _ = fields[operation]
    return {
        "name": f"{'lookup' if opaque else stem}_{suffix}",
        "parameters": [entity],
        "description": f"Count {term} for the given {entity} in the {service} register.",
    }


def _case(menu, position, prompt, argument, schema, task, result=None):
    """Provide a recorded value only on the menu that can answer the request."""
    messages = [{"role": "user", "content": prompt}]
    if result is None:
        messages.append({"role": "assistant", "content": "I can't get that count with these tools."})
    else:
        call = {"name": menu[position]["name"], "arguments": [argument]}
        messages.extend((
            {"role": "assistant", "tool_call": call},
            {"role": "tool", "content": result},
            {"role": "assistant", "content": result},
        ))
    return {
        "tools": menu,
        "messages": messages,
        "execution": {"schema_id": schema, "task_id": task},
    }


def cases():
    """Yield 10 registers × 4 properties × 5 requests as (positive, near, far)."""
    rng = Random(71953)
    # Hold the alias suffix fixed: an opaque near replacement changes only the description.
    suffixes = iter(rng.sample(range(1000, 10000), 200 * 4))
    records = iter(rng.sample(range(100, 1000), 200))
    for index, register in enumerate(_REGISTERS):
        service, entity, fields = register
        others = _REGISTERS[:index] + _REGISTERS[index + 1:]
        for operation, (task, term, phrase) in enumerate(fields):
            for template in _REQUESTS:
                argument = f"{service[:2]}{next(records)}"
                prompt = template.format(service=service, record=f"{entity} {argument}", term=term, phrase=phrase)
                size = rng.randint(2, 4)
                position = rng.randrange(size)
                far, *background = rng.sample(others, size)
                distractors = [
                    (other, rng.randrange(4), next(suffixes), rng.choice((True, False)))
                    for other in background
                ]
                # Match the naming style of the changed slot across conditions.
                opaque = rng.choice((True, False))
                variants = ((register, operation), (register, operation ^ 1), (far, rng.randrange(4)))
                trio = []
                suffix = next(suffixes)
                for source, field in variants:
                    menu = [_tool(*spec) for spec in distractors]
                    menu.insert(position, _tool(source, field, suffix, opaque))
                    result = str(rng.randint(2, 48)) if not trio else None
                    trio.append(_case(menu, position, prompt, argument, service.lower(), task, result))
                yield tuple(trio)
