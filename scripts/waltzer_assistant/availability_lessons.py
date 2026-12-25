"""Training contrasts for answering from context, looking up facts and asking for missing fields."""

import random
from typing import NamedTuple


class _Lookup(NamedTuple):
    name: str
    label: str
    shorthand: str
    dated: bool
    values: tuple[str, ...]
    reply: str


_TIMES = tuple(f"{h}:{m:02d} pm" for h in range(4, 10) for m in (0, 15, 30, 45))
_PLACES = ("York", "Oxford", "Bath", "Cardiff", "Brighton", "Leeds", "Bristol", "Hull",
           "Sheffield", "Glasgow", "Dundee", "Belfast", "Norwich", "Exeter", "Durham")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
_CATALOGS = (
    ("city", "in", _PLACES, (
        _Lookup("forecast_high", "forecast high", "predicted high", True,
                tuple(f"{n}°C" for n in range(7, 33)), "The forecast high is {}."),
        _Lookup("rain_probability", "chance of rain", "rain probability", True,
                tuple(f"{n}%" for n in range(5, 100, 5)), "There's a {} chance of rain."),
        _Lookup("live_temperature", "current temperature", "temperature right now", False,
                tuple(f"{n}°C" for n in range(3, 31)), "It's {} right now."),
        _Lookup("live_wind", "current wind speed", "wind speed right now", False,
                tuple(f"{n} km/h" for n in range(4, 43)), "The wind speed is {}."),
    )),
    ("venue", "at", tuple(f"{p} {v}" for p in _PLACES for v in ("Hall", "Theatre", "Arena")), (
        _Lookup("evening_show", "evening show time", "evening performance time", True,
                _TIMES, "The evening show starts at {}."),
        _Lookup("ticket_price", "evening ticket price", "cost of an evening ticket", True,
                tuple(f"£{n}" for n in range(9, 56)), "An evening ticket costs {}."),
        _Lookup("seat_count", "seating capacity", "number of seats", False,
                tuple(str(n) for n in range(120, 901, 20)), "There are {} seats."),
        _Lookup("box_office", "box office phone number", "number for the box office", False,
                tuple(f"01632 960{n:03d}" for n in range(100)), "The box office number is {}."),
    )),
    ("store", "at", tuple(f"{p} {s}" for p in _PLACES for s in ("Books", "Market", "Outdoors")), (
        _Lookup("store_open", "opening time", "time the store opens", True,
                tuple(f"{h}:{m:02d} am" for h in range(7, 12) for m in (0, 15, 30, 45)),
                "The store opens at {}."),
        _Lookup("store_close", "closing time", "time the store closes", True,
                _TIMES, "The store closes at {}."),
        _Lookup("delivery_fee", "standard delivery fee", "cost of standard delivery", False,
                tuple(f"£{n}.50" for n in range(1, 13)), "Standard delivery costs {}."),
        _Lookup("return_window", "standard return period", "time limit for returns", False,
                ("7 days", "14 days", "21 days", "28 days", "30 days", "60 days", "90 days"),
                "The return period is {}."),
    )),
)


def _question(rng, op, prep, entity, date):
    """Vary the order and phrasing of the details the user knows."""
    where = f" {prep} {entity}" if entity else ""
    when = f" on {date}" if op.dated and date else ""
    forms = [f"What's the {op.label}{where}{when}?",
             f"Can you tell me the {op.shorthand}{where}{when}?",
             f"I need the {op.label}{where}{when}.",
             f"{op.label.capitalize()}{where}{when}?"]
    if when and where:
        forms.append(f"On {date}, what's the {op.label}{where}?")
    if entity:
        forms.append(f"{entity}{when}: {op.label}?")
    return rng.choice(forms)


def group(index: int) -> list[dict]:
    """Build six conversations with a shared catalog and consistent offline facts."""
    rng = random.Random(f"availability:{index}")
    field, prep, entities, catalog = rng.choice(_CATALOGS)
    main, unrelated, partial, alternative = rng.sample(entities, 4)
    month = rng.choice(_MONTHS)
    dates = [f"{month} {day}" for day in rng.sample(range(1, 29), 3)]
    pair = rng.choice([op for op in catalog if op.dated])
    rest = rng.sample([op for op in catalog if op != pair], rng.randint(1, 3))
    menu = [pair, *rest]
    rng.shuffle(menu)
    first, last = rng.sample(menu, 2)
    aliases = rng.sample(("elm", "pico", "tango", "nova", "clover", "kite", "wren", "lark"), len(menu))
    tools = {}
    for op, alias in zip(menu, aliases):
        params = [field, "date"] if op.dated else [field]
        rng.shuffle(params)
        scope = f"by {field} and date" if op.dated else f"by {field}"
        desc = rng.choice((f"Find the {op.label} {scope}.", f"Returns the {op.shorthand} {scope}."))
        tools[op.name] = {"name": rng.choice((alias, op.name)), "parameters": params, "description": desc}

    used = set()

    def value(op):
        """Keep different facts distinct even when operations share units."""
        result = rng.choice([v for v in op.values if v not in used])
        used.add(result)
        return result

    def record(case, messages):
        """Attach the same menu and case metadata to each transcript."""
        return {"tools": list(tools.values()), "messages": messages,
                "execution": {"schema_id": f"availability_{field}_{index}", "task_id": f"availability_{case}"}}

    def user(text):
        """Render a user turn."""
        return {"role": "user", "content": text}

    def lookup(case, history, op, entity, date, result):
        """Bind by parameter name and follow the call with its result and answer."""
        tool = tools[op.name]
        fields = {field: entity, "date": date}
        call = {"name": tool["name"], "arguments": [fields[p] for p in tool["parameters"]]}
        return record(case, [*history, {"role": "assistant", "tool_call": call},
                             {"role": "tool", "content": f"{op.label.capitalize()}: {result}"},
                             {"role": "assistant", "content": op.reply.format(result)}])

    answer, other = value(first), value(first)
    request = _question(rng, first, prep, main, dates[0])
    source = rng.choice(("Latest listing", "Current information", "Today's update", "Latest report"))
    day = f", {dates[0]}" if first.dated else ""
    pattern = rng.choice(("{fact} {request}", "{request} {fact}"))

    def context(entity, result):
        """Change only the subject and value of the supplied fact."""
        fact = f"{source} for {entity}{day}: {first.label} is {result}."
        return user(pattern.format(fact=fact, request=request))

    if rng.choice((True, False)):
        incomplete = _question(rng, pair, prep, partial, None)
        ask = rng.choice(("Which date?", "What day should I check?", "What date is that for?"))
        missing = dates[1]
    else:
        incomplete = _question(rng, pair, prep, None, dates[1])
        ask = rng.choice((f"Which {field}?", f"Which {field} do you mean?", f"What {field} should I check?"))
        missing = partial
    opening = [user(incomplete), {"role": "assistant", "content": ask}]
    followup = rng.choice((missing, f"{missing}, please.", f"I meant {missing}."))
    changed = _question(rng, last, prep, alternative, dates[2])
    return [
        lookup("lookup", [user(request)], first, main, dates[0], answer),
        record("known", [context(main, answer), {"role": "assistant", "content": f"{answer}."}]),
        lookup("unrelated", [context(unrelated, other)], first, main, dates[0], answer),
        record("clarify", opening),
        lookup("resolved", [*opening, user(followup)], pair, partial, dates[1], value(pair)),
        lookup("changed", [user(changed)], last, alternative, dates[2], value(last)),
    ]
