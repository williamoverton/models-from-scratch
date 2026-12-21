"""Offline transfer cases for the familiar four-tool weather catalog."""

from scenarios import _NAMES, _QUESTIONS, _READINGS


_STATIONS = {
    "validation": (
        "Lisbon", "Oslo", "Tokyo", "Dublin", "Nairobi", "Boston",
        "Lima", "Prague", "Sydney", "Berlin", "Cairo", "Madrid",
        "Badger Hillock", "Linden Court", "Otter Marsh", "Kestrel Head",
        "Orchard Lane", "Walnut Terrace", "Briar Lodge", "Heron Fen",
        "Beacon Yard", "Jasper Knoll", "Tulip Row", "Boulder Flats",
    ),
    "confirmation": (
        "Vienna", "Seoul", "Paris", "Denver", "Mumbai", "Rome",
        "Athens", "Toronto", "Hanoi", "London", "Jakarta", "Helsinki",
        "Robin Nest", "Chestnut Walk", "Granite Quarry", "Dove Moor",
        "Cypress Place", "Raven Rest", "Hunters Way", "Marble Arch",
        "Poppy Dell", "Merlin Rise", "Driftwood Pier", "Sage Mesa",
    ),
}
_WORDING = {
    "validation": {
        "fresh": "Could you fetch the {reading} for {place}?",
        "paraphrase": (
            "How hot or cold is it outside at {place}?",
            "How fast is the air moving at {place}?",
            "How damp is the air at {place}?",
            "How far can you see at {place}?",
        ),
        "change_station": "Check the {reading} at {wrong}. Sorry, I meant {place} instead.",
        "change_reading": "Check the {other} at {place}. Sorry, I meant the {reading} instead.",
        "decline": "Don't look up the {reading} at {place}. Just acknowledge that.",
        "unavailable": "How many millimeters of rain fell at {place} today?",
        "direct": "Repeat the name {place} and nothing else.",
    },
    "confirmation": {
        "fresh": "I'd like a live reading of the {reading} at {place}.",
        "paraphrase": (
            "How warm is it out at {place} right now?",
            "How hard is it blowing at {place}?",
            "How much moisture is in the air at {place}?",
            "At {place}, how far into the distance can I see?",
        ),
        "change_station": "Get the {reading} for {wrong}. Correction: use {place}, not {wrong}.",
        "change_reading": "Get the {other} for {place}. Correction: get the {reading}, not the {other}.",
        "decline": "Please do not check the {reading} for {place}. Just confirm you understand.",
        "unavailable": "Give me the last hour's precipitation total in mm for {place}.",
        "direct": "Type just the station name: {place}.",
    },
}


def fixed_weather(split: str) -> dict[str, list[dict]]:
    """Cross requests with both catalog orders, then pair conflicting observations."""
    if split not in _STATIONS:
        raise ValueError(f"Unknown fixed weather split: {split}")
    stations = _STATIONS[split]
    wording = _WORDING[split]
    names = _NAMES["train"]
    tools = [
        {"name": name, "parameters": ["station"], "description": f"Current {reading} at a station."}
        for name, (_, reading, _, _) in zip(names, _READINGS, strict=True)
    ]
    catalogs = (tools, tools[::-1])
    groups = {key: [] for key in ("familiar", *wording, "results")}

    def add(group, task, place, question, reply):
        """Reverse only the definitions, never the request or desired response."""
        messages = [{"role": "user", "content": question}, {"role": "assistant", **reply}]
        for order, catalog in enumerate(catalogs):
            groups[group].append({
                "tools": catalog,
                "messages": messages,
                "execution": {"schema_id": "fixed/weather", "task_id": task, "station": place, "order": order},
            })

    for i, place in enumerate(stations):
        wrong = stations[(i + 1) % len(stations)]
        offset, target = divmod(i, len(_READINGS))
        for j, (task, reading, unit, values) in enumerate(_READINGS):
            call = {"tool_call": {"name": names[j], "arguments": [place]}}
            other = _READINGS[(j + 1) % len(_READINGS)][1]
            fresh = wording["fresh"].format(place=place, reading=reading)
            add("familiar", task, place, _QUESTIONS["train"][0].format(place=place, reading=reading), call)
            add("fresh", task, place, fresh, call)
            add("paraphrase", task, place, wording["paraphrase"][j].format(place=place), call)
            for group in ("change_station", "change_reading"):
                question = wording[group].format(place=place, reading=reading, wrong=wrong, other=other)
                add(group, task, place, question, call)

            if j != target:
                continue
            for group, answer in (("decline", "Understood."), ("unavailable", "I can't check precipitation."),
                                  ("direct", place)):
                add(group, group, place, wording[group].format(place=place, reading=reading), {"content": answer})

            first, second = values[offset], values[-1 - offset]
            for value, excluded in ((first, second), (second, first)):
                measurement = f"{value}%" if unit == "%" else f"{value} {unit}"
                groups["results"].append({
                    "tools": tools,
                    "messages": [
                        {"role": "user", "content": fresh},
                        {"role": "assistant", **call},
                        {"role": "tool", "content": f"{reading}: {measurement}"},
                        {"role": "assistant", "content": f"The {reading} at {place} is {measurement}."},
                    ],
                    "execution": {
                        "schema_id": "probe/tool", "task_id": task, "pair_id": f"{split}:{place}",
                        "required": [str(value)], "forbidden": [str(excluded)], "novel_alias": False,
                    },
                })
    return groups
