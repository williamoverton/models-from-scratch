"""Offline paired observations and direct conversations for the assistant probe."""

from collections.abc import Iterator
from random import Random


# A station name is also a destination in the chat tasks. Neither component of
# a held-out name appears in the other splits' name banks.
_PLACES = {
    "train": (
        "Amber Ash Aspen Autumn Birch Black Blue Bright Brook Cedar Cherry Clear "
        "Copper Cotton Crystal Deep East Elm Fair Fern Flint Fox Gold Green "
        "Grey Hazel High Holly Iron Ivy Laurel Long Maple Misty North Oak "
        "Pine Red River Rose Silver South Spring Stone Sunny West White Willow",
        "Bank Bay Beach Bend Bluff Bridge Camp Canyon Cape Center Chase Cliff "
        "Corner Cove Creek Cross Dale Downs Falls Farm Field Ford Forest Fort "
        "Glen Grove Harbor Heights Hill Hollow Island Lake Landing Mill Park Peak "
        "Point Port Ridge Rock Run Shore Springs Square Trail Vale Valley Woods",
    ),
    "validation": ("Alder Coral Falcon Moss Pearl Snow", "Basin Gardens Inlet Pass"),
    "confirmation": ("Beech Eagle Juniper Plum Royal Swan", "Gate Meadow Sound Wharf"),
}

# Every distractor is the right choice for another request. Columns are the
# familiar name and one unseen catalog per held-out split.
_NAMES = {
    "train": ("get_temperature", "get_wind", "get_humidity", "get_visibility"),
    "validation": ("read_temperature", "read_wind", "read_humidity", "read_visibility"),
    "confirmation": ("temperature_now", "wind_now", "humidity_now", "visibility_now"),
}
_READINGS = (
    ("temperature", "air temperature", "C", range(10, 36)),
    ("wind", "wind speed", "km/h", range(10, 66)),
    ("humidity", "relative humidity", "%", range(30, 96)),
    ("visibility", "visibility", "km", range(10, 31)),
)
_QUESTIONS = {
    "train": (
        "What's the current {reading} at {place}?",
        "Check the {reading} at {place} for me.",
        "Tell me the {reading} at {place} right now.",
        "At {place}, what's the latest {reading}?",
    ),
    "validation": ("Can you look up the {reading} at {place}?", "{place}: current {reading}, please."),
    "confirmation": ("How about the latest {reading} for {place}?", "What {reading} is {place} reporting?"),
}


def _catalog(rng: Random, names: tuple[str, ...], target: int | None) -> list[dict]:
    """Draw and shuffle a catalog independently of observation values."""
    count = rng.randint(2, 4)
    choices = [i for i in range(len(names)) if i != target]
    selected = rng.sample(choices, count - int(target is not None))
    if target is not None:
        selected.append(target)
        rng.shuffle(selected)
    return [
        {"name": names[i], "parameters": ["station"], "description": f"Current {_READINGS[i][1]} at a station."}
        for i in selected
    ]


def _observations(split: str, places: list[str], rng: Random, catalogs: Random) -> Iterator[dict]:
    """Balance each reading across familiar and unseen catalogs within a split."""
    cases = [(i, split != "train" and novel) for novel in (False, True) for i in range(len(_READINGS))]
    schedule = cases * (len(places) // len(cases))
    rng.shuffle(schedule)
    for place, (index, novel) in zip(places, schedule, strict=True):
        task, reading, unit, values = _READINGS[index]
        names = _NAMES[split if novel else "train"]
        tools = _catalog(catalogs, names, index)
        question = rng.choice(_QUESTIONS[split]).format(reading=reading, place=place)
        call = {"name": names[index], "arguments": [place]}
        first, second = rng.sample(values, 2)
        for value, other in ((first, second), (second, first)):
            measurement = f"{value}%" if unit == "%" else f"{value} {unit}"
            yield {
                "tools": tools,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "tool_call": call},
                    {"role": "tool", "content": f"{reading}: {measurement}"},
                    {"role": "assistant", "content": f"The {reading} at {place} is {measurement}."},
                ],
                "execution": {
                    "schema_id": "probe/tool",
                    "task_id": task,
                    "pair_id": f"{split}:{place}",
                    "required": [str(value)],
                    "forbidden": [str(other)],
                    "novel_alias": novel,
                },
            }


# Each conversational intent has separate train / validation / confirmation wording.
_CHAT = {
    "remember_destination": {
        "train": ("My next stop is {place}.", "Noted.", "Where am I going next?"),
        "validation": ("I'm headed to {place} next.", "Got it.", "What was my next stop?"),
        "confirmation": ("I'll visit {place} next.", "Okay.", "Remind me where I'm headed."),
    },
    "change_destination": {
        "train": ("I'm going to {old}.", "Okay.", "Actually, make it {place}.", "Got it.", "Where am I going now?"),
        "validation": ("I plan to visit {old}.", "Noted.", "Switch that to {place}.", "Okay.", "What's my new destination?"),
        "confirmation": ("My destination is {old}.", "Got it.", "Change of plans: {place} instead.", "Noted.", "Where to now?"),
    },
    "wish_good_trip": {
        "train": ("I'm leaving for {place}. Wish me a good trip!",),
        "validation": ("Off to {place} soon! Can you wish me a good trip?",),
        "confirmation": ("I'm on my way to {place}. Wish me a good trip before I leave!",),
    },
    "welcome_visitor": {
        "train": ("Please welcome me to {place}!",),
        "validation": ("I just arrived in {place}. Give me a welcome!",),
        "confirmation": ("I've made it to {place}! How about a welcome?",),
    },
}


def _chats(split: str, places: list[str], rng: Random, catalogs: Random) -> Iterator[dict]:
    """Give each place one memory task and one social exchange."""
    for tasks in (("remember_destination", "change_destination"), ("wish_good_trip", "welcome_visitor")):
        rng.shuffle(places)
        for i, place in enumerate(places):
            task = tasks[i % 2]
            old = places[i - 1]
            turns = _CHAT[task][split]
            messages = [
                {"role": "assistant" if j % 2 else "user", "content": text.format(place=place, old=old)}
                for j, text in enumerate(turns)
            ]
            required = [place]
            if task == "wish_good_trip":
                answer = f"Have a good trip to {place}!"
                required.append("good trip")
            elif task == "welcome_visitor":
                answer = f"Welcome to {place}!"
                required.append("Welcome")
            else:
                answer = f"You're going to {place}."
            messages.append({"role": "assistant", "content": answer})
            yield {
                "tools": _catalog(catalogs, _NAMES["train"], None) if i % 4 < 2 else [],
                "messages": messages,
                "execution": {
                    "schema_id": "probe/chat",
                    "task_id": task,
                    "pair_id": None,
                    "required": required,
                    "forbidden": [old] if task == "change_destination" else [],
                    "novel_alias": False,
                },
            }


def rebind_weather(rows: list[dict]) -> None:
    """Make half the training catalogs require matching by description, not name."""
    # Present both readings under exactly the same catalog. Do not expose the
    # read_1/read_2 names or any held-out locations, requests or observations.
    for index, row in enumerate(rows):
        meta = row["execution"]
        if not meta["schema_id"].startswith("probe/") or not row["tools"]:
            continue
        rng = Random(f"catalog-remap:{meta['pair_id'] or index}")
        if not rng.randrange(2):
            continue
        aliases = rng.sample(("measure_3", "measure_4", "measure_5", "measure_6"), len(row["tools"]))
        # The two results from one station share objects in the generator. Replace
        # the dictionaries rather than mutating either the catalog or a shared call.
        names = {tool["name"]: alias for tool, alias in zip(row["tools"], aliases, strict=True)}
        row["tools"] = [{**tool, "name": names[tool["name"]]} for tool in row["tools"]]
        for message in row["messages"]:
            if "tool_call" in message:
                call = message["tool_call"]
                message["tool_call"] = {**call, "name": names[call["name"]]}


def examples(split: str) -> Iterator[dict]:
    """Yield 9,216 training interactions or 96 interactions per held-out split."""
    if split not in _PLACES:
        raise ValueError(f"Unknown assistant split: {split}")
    prefixes, suffixes = _PLACES[split]
    places = [f"{a} {b}" for a in prefixes.split() for b in suffixes.split()]
    rng = Random(f"assistant:{split}")
    catalogs = Random(f"catalog:{split}")
    yield from _observations(split, places, rng, catalogs)
    yield from _chats(split, places, rng, catalogs)
