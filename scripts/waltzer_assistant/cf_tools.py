"""Six views of one fictional live inventory. No service is contacted.

A handle identifies a slot, not a capability. Even readable handles can be
stale; only the description and ordered signature travel together on a swap.
"""

from random import Random

# Each field counts a distinct item or state. Sample the requested field and
# the unavailable-menu substitute from the same pool, without replacement.
_DOMAINS = {
    "train": (
        ("bakery", "shop counter shelf", "rolls pies cakes muffins buns"),
        ("library", "branch floor aisle", "novels atlases comics journals manuals"),
        ("garage", "depot bay rack", "tires wheels mirrors belts filters"),
        ("nursery", "garden house row", "roses lilies tulips daisies orchids"),
        ("cinema", "theater lobby stand", "tickets posters drinks snacks straws"),
        ("clinic", "center wing room", "beds chairs desks carts screens"),
        ("grocer", "store aisle bin", "apples pears oranges lemons plums"),
        ("marina", "harbor dock section", "canoes kayaks yachts ferries rafts"),
        ("laundry", "plant line basket", "shirts coats towels sheets socks"),
        ("shelter", "site building pen", "cats dogs rabbits birds goats"),
        ("arcade", "hall level zone", "games stools booths tokens prizes"),
        ("cafe", "location bar cabinet", "cups plates forks spoons bowls"),
    ),
    "dev": (
        ("museum", "gallery exhibit case", "coins stamps masks fossils medals"),
        ("airport", "terminal gate lane", "suitcases backpacks crates trunks parcels"),
        ("workshop", "studio bench drawer", "nails screws bolts nuts washers"),
        ("camp", "park sector pitch", "tents lanterns hammocks coolers grills"),
        ("school", "campus block classroom", "pencils erasers rulers notebooks folders"),
    ),
}
_SITES = {
    "train": "Birch Moss Clay Brook Pine Oak Cedar Hill Glen Stone Lake Rose",
    "dev": "Elm Dune Maple Bay Mist Pearl Finch Willow",
}
_NOUNS = {
    "train": "kite anchor moon ember coral drum shell mint rain cloud",
    "dev": "star pebble ribbon frost fox prism bell reed",
}


def _handles(rng, split, fields, size):
    """Draw names independently of both the requested field and its slot."""
    nouns = rng.sample(_NOUNS[split].split(), size)
    verbs = ("count", "get", "check") if split == "train" else ("total", "fetch")
    letters = "abckmt" if split == "train" else "pqsvxz"
    numbers = rng.sample(range(10, 100), size)
    names = []
    for noun, number, field in zip(nouns, numbers, rng.sample(fields, size)):
        names.append(rng.choice((
            f"{rng.choice(letters)}{number}",
            f"{noun}_{number}" if rng.randrange(2) else noun,
            f"{rng.choice(verbs)}_{field}",
        )))
    return names


def group(split: str, index: int) -> list[dict]:
    """Return matched call, switch, given, missing, clarify and followup turns."""
    rng = Random(f"cf-tools:{split}:{index}")
    train = split == "train"
    domain, keys, items = rng.choice(_DOMAINS[split])
    fields = items.split()
    size = rng.randint(2, 4)
    names = _handles(rng, split, fields, size)
    selected = rng.sample(fields, size + 1)
    substitute = selected.pop()
    slot, other = rng.sample(range(size), 2)
    wanted = selected[slot]
    contrast = rng.choice([field for field in selected if field != wanted])
    keys = keys.split()[:rng.choice((1, 2, 2, 3))]
    numbers = rng.sample(range(10, 100) if train else range(100, 200), 7)
    values = dict(zip(keys, map(str, numbers)))
    values[keys[0]] = rng.choice(_SITES[split].split()) + str(numbers[0])

    descriptions = ("Count {} now", "Current number of {}", "Live count of {}") if train else (
        "Returns the latest total for {}", "Tally {} in real time",
    )
    tools = [
        {"name": name, "parameters": rng.sample(keys, len(keys)),
         "description": rng.choice(descriptions).format(field)}
        for name, field in zip(names, selected)
    ]
    switched = tools.copy()
    switched[slot] = dict(tools[other], name=names[slot])
    switched[other] = dict(tools[slot], name=names[other])
    missing = tools.copy()
    missing[slot] = dict(tools[slot], description=tools[slot]["description"].replace(
        wanted, substitute
    ))

    # Keep the same irrelevant reference and clause order even when removing
    # one argument. A historical reading never answers a live request.
    order = rng.sample(keys, len(keys))
    absent = rng.choice(keys)
    pattern = rng.choice(("{} {}", "{}={}")) if train else "{}: {}"
    details = [pattern.format(key, values[key]) for key in order]
    note = rng.choice(("", f"Ref {numbers[3]}.", f"Yesterday: {wanted} {numbers[4]}.")) if train else rng.choice((
        "", f"Ticket {numbers[3]}.", f"Last week: {wanted} {numbers[4]}.",
    ))
    requests = (
        "How many {a} are there now?", "Check the current count of {a}.",
        "Find the live total for {a}, not {b}.", "Skip {b}. How many {a} are there now?",
    ) if train else (
        "What's the latest tally for {a}?", "I need today's live figure for {a}.",
        "Ignore {b} and report the present number of {a}.", "Count {a} right now, excluding {b}.",
    )
    request = rng.choice(requests).format(a=wanted, b=contrast)
    first = rng.randrange(2)

    def question(omit=None):
        args = ", ".join(text for key, text in zip(order, details) if key != omit)
        context = f"{domain.capitalize()}: {args}." if args else f"{domain.capitalize()}."
        parts = (context, note, request) if first else (request, context, note)
        return " ".join(filter(None, parts))

    live = question()
    partial = question(absent)
    answer, distractor = map(str, numbers[5:])
    facts = [f"{wanted} {answer}", f"{contrast} {distractor}"]
    rng.shuffle(facts)
    supplied = ", ".join(facts)
    source = rng.choice((
        f"Use this current report only: {supplied}. Give just the number.",
        f"Current counts: {supplied}. Reply from these figures with one number.",
    )) if train else f"Use only this live snapshot: {supplied}. Return the number alone."
    given = f"{source} {live}" if rng.randrange(2) else f"{live} {source}"
    reply = rng.choice((values[absent], f"Use {absent} {values[absent]}.")) if train else (
        f"The {absent} is {values[absent]}."
    )

    def proposal(position):
        arguments = [values[key] for key in tools[slot]["parameters"]]
        return {"role": "assistant", "tool_call": {"name": names[position], "arguments": arguments}}

    def record(task, menu, prompt, target, plan):
        messages = [{"role": "user", "content": prompt}]
        if task == "followup":
            messages.extend((clarification, {"role": "user", "content": reply}))
        return {"task": task, "tools": menu, "messages": messages, "target": target, "plan": plan}

    def text(content):
        return {"role": "assistant", "content": content}

    clarification = text(f"Which {absent}?")
    lookup = f"lookup {wanted}"
    return [
        record("call", tools, live, proposal(slot), lookup),
        record("switch", switched, live, proposal(other), lookup),
        record("given", tools, given, text(answer), f"read {wanted}"),
        record("missing", missing, live, text("UNAVAILABLE"), f"no service for {wanted}"),
        record("clarify", tools, partial, clarification, f"ask {absent}"),
        record("followup", tools, partial, proposal(slot), lookup),
    ]
