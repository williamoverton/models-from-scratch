"""Allocate labeled practice laundry under explicit grouping and weight limits."""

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


_MASS_RANGES = (
    ("tee", 120, 280),
    ("polo", 170, 330),
    ("napkin", 40, 100),
    ("jeans", 330, 580),
    ("scarf", 90, 260),
    ("cap", 70, 180),
    ("socks", 50, 180),
    ("chinos", 260, 510),
    ("apron", 140, 320),
    ("towel", 200, 520),
    ("vest", 160, 370),
    ("beanie", 70, 160),
    ("sheet", 340, 620),
    ("pillowcase", 90, 220),
    ("cloth", 40, 160),
    ("shorts", 160, 360),
    ("mittens", 70, 200),
    ("shawl", 130, 350),
)


def _inventory(basket):
    rng = Random(f"laundry inventory:{basket}")
    return {
        item: (
            rng.choice(("cotton", "wool")),
            rng.choice(("light", "dark")),
            rng.randrange(low, high + 1, 10),
        )
        for item, low, high in rng.sample(_MASS_RANGES, rng.randrange(4, 8))
    }


def cases(rng, count):
    for label in rng.sample(range(10000, 100000), count):
        yield {"basket": f"B-{label}"}


def washer_cases(rng, count):
    for case in cases(rng, count):
        yield {**case, "machine": f"W-{rng.randrange(10000, 100000)}"}


def custom_cases(rng, count):
    for case in cases(rng, count):
        yield {**case, "cap": str(rng.randrange(200, 801, 25))}


def pair_cases(rng, count):
    for case in washer_cases(rng, count):
        pair = rng.sample(tuple(_inventory(case["basket"])), 2)
        yield {**case, "pair": ", ".join(pair)}


def basket_tags(basket):
    return "; ".join(
        f"{item}: {fabric} {color}, {mass} g"
        for item, (fabric, color, mass) in _inventory(basket).items()
    )


def washer_limit(machine):
    return {"grams": str(Random(f"washer capacity:{machine}").randrange(300, 851, 25))}


def fewest_loads(items, capacity):
    """Try the whole cohort in one load, or partition into the fewest that fit."""
    if not items:
        return []
    if sum(mass for _, mass in items) <= capacity:
        return [items]
    first, *rest = items
    best = None
    for mask in range(1 << len(rest)):
        group = [first] + [
            item for index, item in enumerate(rest) if mask & (1 << index)
        ]
        if sum(mass for _, mass in group) > capacity:
            continue
        remaining = [item for index, item in enumerate(rest) if not mask & (1 << index)]
        tail = fewest_loads(remaining, capacity)
        loads = [group, *tail]
        if best is None or len(loads) < len(best):
            best = loads
            if len(best) == 2:
                break
    return best


def plan_loads(basket, capacity_g):
    capacity = int(capacity_g)
    cohorts = {}
    for item, (fabric, color, mass) in _inventory(basket).items():
        cohorts.setdefault((fabric, color), []).append((item, mass))
    loads, held = [], []
    for items in cohorts.values():
        held.extend(item for item, mass in items if mass > capacity)
        eligible = [(item, mass) for item, mass in items if mass <= capacity]
        loads.extend(fewest_loads(eligible, capacity))
    plan = "; ".join(
        f"{' + '.join(item for item, _ in load)} ({sum(mass for _, mass in load)} g)"
        for load in loads
    )
    return f"Loads: {plan or 'none'}. Held out: {', '.join(held) or 'none'}."


def pair_check(basket, machine, pair):
    left, right = pair.split(", ")
    inventory = _inventory(basket)
    a, b = inventory[left], inventory[right]
    capacity = int(washer_limit(machine)["grams"])
    issues = []
    if a[0] != b[0]:
        issues.append("different fabrics")
    if a[1] != b[1]:
        issues.append("different color groups")
    if a[2] + b[2] > capacity:
        issues.append("over capacity")
    return {
        "weight": f"{a[2] + b[2]} g against the {capacity} g limit",
        "status": ", ".join(issues) or "the pair fits all three rules",
    }


def reserve_pair(basket, machine, pair):
    check = pair_check(basket, machine, pair)
    if check["status"] != "the pair fits all three rules":
        return f"No load saved: {check['status']} ({check['weight']})."
    return f"Saved only {pair} as a sample {machine} load ({check['weight']})."


SCHEMA = Schema(
    id="household_laundry_load_allocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "tags",
            ("read_basket_labels", "get_laundry_tags"),
            (
                "List each labeled practice basket item’s fabric, color class and dry grams.",
                "Read the sorting tags and dry weight for the requested sample basket.",
            ),
            (Parameter(("basket", "basket_label")),),
        ),
        Tool(
            "limit",
            ("read_washer_limit", "get_machine_dry_capacity"),
            (
                "Read the sample washer’s dry load limit in grams.",
                "Look up the selected practice machine’s capacity; does not plan a load.",
            ),
            (Parameter(("machine", "washer")),),
        ),
        Tool(
            "plan",
            ("plan_sorted_loads", "group_laundry_by_rules"),
            (
                "Find the fewest loads for a basket: same fabric and color per load, at or below capacity in g.",
                "Split all eligible practice items into minimum matching-fabric, matching-color loads within the gram limit.",
            ),
            (
                Parameter(("basket", "basket_label")),
                Parameter(("capacity_g", "max_dry_grams")),
            ),
        ),
        Tool(
            "check",
            ("check_laundry_pair", "audit_proposed_washer_load"),
            (
                "Check a comma-separated pair against same fabric, same color, and the sample washer’s gram limit.",
                "Report all sorting and capacity conflicts for two proposed items; save nothing.",
            ),
            (
                Parameter(("basket", "basket_label")),
                Parameter(("machine", "washer")),
                Parameter(("pair", "items")),
            ),
        ),
        Tool(
            "save",
            ("save_practice_load", "reserve_sample_pair"),
            (
                "Save the named pair as one practice load only if fabric, color, and washer capacity agree.",
                "Record an authorized comma-separated pair on the sample load sheet if it passes the sorting rules.",
            ),
            (
                Parameter(("basket", "basket_label")),
                Parameter(("machine", "washer")),
                Parameter(("pair", "items")),
            ),
        ),
    ),
    tasks=(
        Task(
            "split_basket",
            (
                (
                    User(
                        (
                            "Find the {machine} washer’s limit, then plan the fewest loads for the {basket}. Keep fabric and color matched in each load and stay within that limit. Don’t save it.",
                            "Use the recorded capacity of the {machine} to split the {basket} into as few loads as possible. Within each load use one fabric and one color group. Plan only.",
                            "How should I split the {basket} for the {machine} washer? Check its dry gram limit first, then minimize loads without mixing fabric or color groups.",
                        )
                    ),
                    Call("limit", save_as="washer", machine="{machine}"),
                    Call("plan", basket="{basket}", capacity_g="{washer.grams}"),
                    Assistant(("The {machine} limit is {washer.grams} g. {result}",)),
                ),
            ),
            washer_cases,
        ),
        Task(
            "custom_limit",
            (
                (
                    User(
                        (
                            "Use a {cap} g cap for the {basket}, regardless of the washer rating. Minimize loads, keep fabric and color separate, and hold out anything over the cap.",
                            "Plan the fewest loads for the {basket} at up to {cap} g each. Use one fabric and one color group per load and list any items too heavy on their own.",
                            "For the {basket}, group every item that fits into as few loads as possible at a {cap} g dry limit. Don’t mix fabrics or color classes.",
                        )
                    ),
                    Call("plan", basket="{basket}", capacity_g="{cap}"),
                    Assistant(("{result}",)),
                ),
            ),
            custom_cases,
        ),
        Task(
            "sort_before_booking",
            (
                (
                    User(
                        (
                            "I haven’t decided which washer to book for the {basket}. Show me the tags and weights first; don’t save any loads.",
                            "Before I commit to a machine or save a load, list the fabric, color group and dry weight of everything in the {basket}.",
                            "Read the sorting tags and dry weights for the {basket}. I’ll decide which machine to use after that.",
                        )
                    ),
                    Call("tags", basket="{basket}"),
                    Assistant(
                        ("Nothing was booked or saved. The tags read: {result}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "inspect_pair",
            (
                (
                    User(
                        (
                            "In the {basket}, can {pair} share a {machine} load under the same-fabric, same-color and dry-weight rules? Check, don’t save.",
                            "Audit this pair from the {basket} in the {machine}: {pair}. Tell me any fabric, color or capacity conflicts; make no booking.",
                            "Just check my proposed {machine} load from the {basket}: {pair}. Does it meet the fabric, color group and capacity rules?",
                        )
                    ),
                    Call(
                        "check", basket="{basket}", machine="{machine}", pair="{pair}"
                    ),
                    Assistant(
                        (
                            "Combined weight: {result.weight}. Pair check: {result.status}.",
                        )
                    ),
                ),
            ),
            pair_cases,
        ),
        Task(
            "record_pair",
            (
                (
                    User(
                        (
                            "Save one practice load on the {machine} for {pair} from the {basket}, but only if they meet fabric, color and weight rules.",
                            "Record this pair from the {basket} for the {machine}: {pair}. Save only if both tags match and the dry weight fits.",
                            "If {pair} from the {basket} match in fabric and color and fit within the {machine} limit, add that pair to the sample load sheet.",
                        )
                    ),
                    Call("save", basket="{basket}", machine="{machine}", pair="{pair}"),
                    Assistant(("{result}",)),
                ),
            ),
            pair_cases,
        ),
    ),
)


SIMULATIONS = {
    "tags": (direct_case, basket_tags),
    "limit": (direct_case, washer_limit),
    "plan": (direct_case, plan_loads),
    "check": (direct_case, pair_check),
    "save": (direct_case, reserve_pair),
}
