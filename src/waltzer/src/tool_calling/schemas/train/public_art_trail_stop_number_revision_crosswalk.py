"""Crosswalk printed stop numbers by stable work ID without editing either guide."""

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

WORK_IDS = {
    "Glass Knot": "A17",
    "Rain Dial": "B62",
    "Blue Span": "E39",
    "Stone Choir": "C28",
    "Folded Tide": "B15",
    "Reed Ring": "D72",
    "Sun Plate": "E65",
    "Ash Gate": "F87",
}
PLACES = (
    "ferry steps",
    "east arcade",
    "clock court",
    "lower terrace",
    "canal ramp",
    "market arch",
)


def _fixtures():
    rng = Random(321733)
    records = {}
    for key in rng.sample(range(10000, 99999), 300):
        old, new = rng.choice((("2023", "2025"), ("2024", "2026"), ("2025", "2026")))
        a, b, c = rng.sample(tuple(WORK_IDS), 3)
        x, y, z = rng.sample(PLACES, 3)
        p, q, r, v = map(str, rng.sample(range(1, 36), 4))
        s, t, u, w = map(str, rng.sample(range(1, 36), 4))
        guides = {
            old: {p: (a, x), q: (b, x), r: (c, z)},
            new: {s: (a, y), t: (b, x), u: (c, z)},
        }
        if rng.choice((True, False)):
            guides[old][v] = (a, x)
        if rng.choice((True, False)):
            guides[new][w] = (a, y)
        observed = {}
        for year, entries in guides.items():
            for stop, (work, _) in entries.items():
                different = rng.choice([name for name in WORK_IDS if name != work])
                observed[year, stop] = rng.choice((work, work, different, None))
        records[f"G{key}"] = old, new, guides, observed
    return records


RECORDS = _fixtures()


def _stop(trail, edition, stop):
    work, place = RECORDS[trail][2][edition][stop]
    return {"work_id": WORK_IDS[work], "work": work, "place": place}


def _occurrences(trail, edition, work):
    stops = [
        stop
        for stop, entry in RECORDS[trail][2][edition].items()
        if WORK_IDS[entry[0]] == work
    ]
    return {"stops": ", ".join(sorted(stops, key=int))}


def _site_entries(trail, edition, place):
    entries = RECORDS[trail][2][edition]
    return [
        (stop, work)
        for stop, (work, site) in sorted(entries.items(), key=lambda row: int(row[0]))
        if site == place
    ]


def _location(trail, edition, place):
    return {
        "matches": "; ".join(
            f"{stop}: {work}" for stop, work in _site_entries(trail, edition, place)
        )
        or "none"
    }


def _editions(trail):
    old, new, _, _ = RECORDS[trail]
    return {"old": old, "new": new}


def _panel(trail, edition, stop):
    work = RECORDS[trail][3][edition, stop]
    return {"work": work or "not recorded"}


def _cases(rng, count, *, intent):
    for trail in rng.sample(tuple(RECORDS), count):
        old, new, guides, observed = RECORDS[trail]
        use_new = intent == "reverse" or (
            intent in ("verify", "location") and rng.choice((False, True))
        )
        source, target = (new, old) if use_new else (old, new)
        entries = guides[source]
        first_work, first_place = next(iter(entries.values()))
        candidates = tuple(
            number for number, (name, _) in entries.items() if name == first_work
        )
        stop = rng.choice(
            candidates
            if intent in ("forward", "reverse") and rng.random() < 0.75
            else tuple(entries)
        )
        work, _ = entries[stop]
        actual = observed[source, stop]
        if actual is None:
            verdict = "No field reading; the guide entry is unverified."
        elif actual == work:
            verdict = f"The field panel and guide both identify {work}."
        else:
            verdict = f"The guide lists {work}; the field panel lists {actual}. They disagree."
        place = rng.choice((first_place, first_place, *PLACES))
        matches = _site_entries(trail, source, place)
        if not matches:
            location_note = "No entry at that site. I can't identify the work."
        elif len({name for _, name in matches}) > 1:
            location_note = (
                "More than one work fits. I need a stop number or work name to choose."
            )
        elif len(matches) > 1:
            location_note = "The listings are for one work, but the site doesn't identify which numbered occurrence."
        else:
            location_note = "The guide shows one match."
        yield {
            "trail": trail,
            "source": source,
            "target": target,
            "stop": stop,
            "place": place,
            "verdict": verdict,
            "location_note": location_note,
        }


TRAIL = Parameter(("trail", "route_ref"))
EDITION = Parameter(("edition", "guide_year"))
STOP = Parameter(("stop", "printed_number"))
LOOKUP = Call(
    "stop", trail="{trail}", edition="{source}", stop="{stop}", save_as="entry"
)


def _crosswalk(intent, prompts):
    return Task(
        intent,
        (
            (
                User(prompts),
                LOOKUP,
                Call(
                    "occurrences",
                    trail="{trail}",
                    edition="{target}",
                    work="{entry.work_id}",
                ),
                Assistant(
                    (
                        "{entry.work} is listed at {target} stop number(s) {result.stops}.",
                    )
                ),
            ),
        ),
        partial(_cases, intent=intent),
    )


SCHEMA = Schema(
    "public_art_trail_stop_number_revision_crosswalk",
    (
        Tool(
            "stop",
            ("read_guide_stop", "printed_stop_entry"),
            (
                "Read the work ID and site at a numbered stop in one edition.",
                "Look up one printed guide entry by number.",
            ),
            (TRAIL, EDITION, STOP),
        ),
        Tool(
            "occurrences",
            ("find_work_stops", "work_numbers_in_guide"),
            (
                "Find every printed number for a stable work in one edition.",
                "List all occurrences of a work in the specified guide.",
            ),
            (TRAIL, EDITION, Parameter(("work", "work_id"))),
        ),
        Tool(
            "location",
            ("find_stops_at_site", "guide_site_index"),
            (
                "List numbered guide entries at a named site.",
                "Search one edition by place, not by work.",
            ),
            (TRAIL, EDITION, Parameter(("place", "site_name"))),
        ),
        Tool(
            "editions",
            ("list_guide_editions", "trail_revision_index"),
            (
                "List earlier and later guide editions for a trail.",
                "Read the available printed guide years.",
            ),
            (TRAIL,),
        ),
        Tool(
            "panel",
            ("read_field_panel", "surveyed_stop_label"),
            (
                "Read the independent field survey of a numbered panel for an edition.",
                "Look up the work on the surveyed sign, not the printed guide.",
            ),
            (TRAIL, EDITION, STOP),
        ),
    ),
    (
        _crosswalk(
            "forward",
            (
                "On {trail}, which {target} numbers cover the same work as {source} stop {stop}? Include repeats.",
                "Translate old stop {stop} in {trail} from {source} to {target}. Keep every match for the work.",
                "I have the {source} guide for {trail}, stop {stop}. Where is that work numbered in {target}?",
            ),
        ),
        _crosswalk(
            "reverse",
            (
                "Work back from {trail}'s {source} stop {stop} to the {target} guide; give all its old numbers.",
                "Which stops in the older {target} edition match the work at {source} stop {stop} on {trail}?",
                "Crosswalk {trail} stop {stop} from {source} back to {target}, including duplicate listings.",
            ),
        ),
        Task(
            "location",
            (
                (
                    User(
                        (
                            "Someone only said {place} on {trail}'s {source} map. Can we tell which work? Don't change the guide.",
                            "I know the location, {place}, not a stop number. What could they mean on {trail} in {source}?",
                            "Check {place} in {trail}'s {source} guide; don't pick a work without enough detail.",
                        )
                    ),
                    Call(
                        "location", trail="{trail}", edition="{source}", place="{place}"
                    ),
                    Assistant(("Site entries: {result.matches}. {location_note}",)),
                ),
            ),
            partial(_cases, intent="location"),
        ),
        Task(
            "editions",
            (
                (
                    User(
                        (
                            "Which guide years exist for {trail}?",
                            "List the editions on record for {trail}.",
                            "Before I quote a stop number, what are the earlier and later guides for {trail}?",
                        )
                    ),
                    Call("editions", trail="{trail}"),
                    Assistant(("Earlier: {result.old}. Later: {result.new}.",)),
                ),
            ),
            partial(_cases, intent="editions"),
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Does the field panel for {trail} {source} stop {stop} agree with the printed guide?",
                            "Compare the surveyed sign and guide at stop {stop}, edition {source}, trail {trail}.",
                            "Check {trail}'s {source} stop {stop} against the field survey. Report any discrepancy, no edits.",
                        )
                    ),
                    LOOKUP,
                    Call("panel", trail="{trail}", edition="{source}", stop="{stop}"),
                    Assistant(("{verdict}",)),
                ),
            ),
            partial(_cases, intent="verify"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "stop": (direct_case, _stop),
    "occurrences": (direct_case, _occurrences),
    "location": (direct_case, _location),
    "editions": (direct_case, _editions),
    "panel": (direct_case, _panel),
}
