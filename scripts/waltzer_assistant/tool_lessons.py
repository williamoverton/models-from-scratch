"""Deterministic, inert catalog lessons. Each adjacent pair changes one decision."""

from random import Random

# The second key narrows a site total to one section of that site.
_DOMAINS = {
    "train": (
        ("park", "trail", ("bench count", "bridge count", "sign count", "gate count")),
        ("museum", "gallery", ("painting count", "statue count", "photo count", "map count")),
        ("school", "class", ("student count", "desk count", "book count", "tablet count")),
        ("farm", "field", ("tree count", "nest count", "hive count", "pond count")),
    ),
    "validation": (
        ("library", "room", ("shelf count", "chair count", "lamp count", "table count")),
        ("garden", "plot", ("rose count", "lily count", "tulip count", "fern count")),
    ),
    "confirmation": (
        ("reserve", "zone", ("deer count", "fox count", "owl count", "rabbit count")),
        ("camp", "cabin", ("bed count", "window count", "locker count", "door count")),
    ),
}

# Keep the visible vocabulary and sentence frames separate across partitions.
_SITES = {
    "train": "Oak Pine Stone Mist Silver Red Green Lake Maple Mill Deer Birch",
    "validation": "Ash Copper Moss Pearl Willow Cedar",
    "confirmation": "Elm Amber Wolf Indigo Spruce Swan",
}
_WORDS = {
    "train": ("get read find check", "kite fern dusk mint finch reed"),
    "validation": ("fetch show", "opal wren flint sage plum"),
    "confirmation": ("report query", "lark cloud iris drift flax"),
}
_REQUESTS = {
    "train": (
        "What is the {metric} for {where}?",
        "Look up the {metric} for {where}.",
        "For {where}, tell me the {metric}.",
        "I need the {metric} for {where}.",
        "{where}: what is the {metric}?",
    ),
    "validation": (
        "Could you check the {metric} for {where}?",
        "For {where}, what's the recorded {metric}?",
    ),
    "confirmation": (
        "Please give me the {metric} for {where}.",
        "How high is the {metric} for {where}?",
    ),
}
_DESCRIPTIONS = {
    "train": ("Get the {metric} by {keys}.", "Find the {metric} for a given {keys}."),
    "validation": ("Returns the {metric} by {keys}.",),
    "confirmation": ("Report the {metric} for the specified {keys}.",),
}
_FACTS = {
    "train": "My notes for {where} say {facts}. What was the {metric}?",
    "validation": "The list for {where} shows {facts}. Which number is the {metric}?",
    "confirmation": "From this entry for {where}, give the {metric}: {facts}.",
}
_CLARIFY = {
    "train": "Which {key} should I use?",
    "validation": "Which {key} do you mean?",
    "confirmation": "Can you specify the {key}?",
}
_REPLY = {
    "train": "The {metric} is {value}.",
    "validation": "The recorded {metric} is {value}.",
    "confirmation": "It's {value}.",
}


def _catalog(rng, split, keys, metrics):
    """Sample distinct operations before choosing either target."""
    verbs, aliases = _WORDS[split]
    stems = rng.sample(aliases.split(), len(metrics))
    opaque = rng.choice((True, False))
    tools = []
    for metric, stem in zip(metrics, stems):
        term = stem if opaque else metric.split()[0]
        name = f"{rng.choice(verbs.split())}_{term}"
        params = rng.sample(keys, len(keys))
        description = rng.choice(_DESCRIPTIONS[split]).format(metric=metric, keys=" and ".join(params))
        tools.append({"name": name, "parameters": params, "description": description})
    return tools


def lesson(split: str, family: str, index: int) -> dict:
    """Return one member of a menu-matched pair without executing a lookup."""
    pair, side = divmod(index, 2)
    pair_id = f"tools:{split}:{family}:{pair}"
    rng = Random(pair_id)
    site, section, fields = rng.choice(_DOMAINS[split])
    keys = {"lookup": [site], "ordered": [site, section], "decline": [site, section]}[family]
    metrics = rng.sample(fields, rng.randint(2, 4))
    tools = _catalog(rng, split, keys, metrics)
    targets = rng.sample(range(len(tools)), 2)
    values = rng.sample(range(2, 99), 2)
    names = rng.sample(_SITES[split].split(), 2)
    suffix = rng.choice(("Hill", "Vale", "Creek", "Ridge", "Point", "Grove"))
    codes = rng.sample(range(10, 100), 2)
    prefix = rng.choice("ABCDEFGH")
    order = rng.sample(keys, len(keys))
    request = rng.choice(_REQUESTS[split])

    # Contrast operations on identical inputs, or change just one copied span.
    change = rng.choice(["metric", *keys]) if family != "decline" else "metric"
    target = targets[side if change == "metric" else 0]
    metric = metrics[target]
    inputs = {
        site: f"{names[side if change == site else 0]} {suffix}",
        section: f"{prefix}-{codes[side if change == section else 0]}",
    }
    mode = family
    if family == "decline":
        mode = rng.choice(("fact", "clarify"))
        if mode == "clarify":
            # Ask about the same operation, withholding opposite keys.
            target = targets[0]
            metric = metrics[target]
            missing = order[side]
            order = [order[1 - side]]

    where = ", ".join(f"{key} {inputs[key]}" for key in order)
    question = request.format(metric=metric, where=where)
    answer = _REPLY[split].format(metric=metric, value=values[side])
    messages = []
    if mode == "fact":
        facts = [f"{metrics[t]}: {value}" for t, value in zip(targets, values)]
        rng.shuffle(facts)
        question = _FACTS[split].format(where=where, facts=", ".join(facts), metric=metric)
    elif mode == "clarify":
        answer = _CLARIFY[split].format(key=missing)
    else:
        tool = tools[target]
        call = {"name": tool["name"], "arguments": [inputs[key] for key in tool["parameters"]]}
        messages.extend((
            {"role": "assistant", "tool_call": call},
            {"role": "tool", "content": str(values[side])},
        ))
    rng.shuffle(tools)
    return {
        "tools": tools,
        "messages": [{"role": "user", "content": question}, *messages, {"role": "assistant", "content": answer}],
        "execution": {
            "schema_id": f"{split}:{site}:{len(keys)}:{metric}",
            "task_id": f"{pair_id}:{mode}:{side}",
            "pair_id": pair_id,
        },
    }
