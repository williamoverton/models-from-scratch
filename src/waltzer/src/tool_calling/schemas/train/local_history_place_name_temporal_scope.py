"""Disambiguate a reused historical name before linking a local exhibit draft."""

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


OUTCOMES = ("match", "conflict", "unreadable", "overlap", "wrong_candidate")
CASES_PER_OUTCOME = 200


def _catalog():
    rng = Random(17311)
    refs = iter(rng.sample(range(1000, 99999), 5 * len(OUTCOMES) * CASES_PER_OUTCOME))
    files, registers, maps = {}, {}, {}
    for outcome in OUTCOMES * CASES_PER_OUTCOME:
        entry, register, sheet, first, second = (f"{p}-{next(refs)}" for p in "ERMPP")
        name = rng.choice(
            ("Mill Lane", "Old Wharf", "Market End", "Station Row", "Chapel Green")
        )
        earlier, later = rng.sample(
            ("East Ward", "Riverside", "North Bank", "Lower Town", "West Hill"), 2
        )
        start = rng.randrange(1820, 1900)
        change = start + rng.randint(8, 25)
        end = change + rng.randint(10, 30)
        if outcome == "overlap":
            last_earlier = change + rng.randrange(5)
            year = rng.randint(change, last_earlier)
        else:
            last_earlier = change + rng.choice((-1, -1, 0, 2, 4))
            year = (
                rng.randint(start, change - 1)
                if rng.randrange(2)
                else rng.randint(max(change, last_earlier + 1), end)
            )
        candidates = (
            (start, last_earlier, first, earlier),
            (change, end, second, later),
        )
        indexed = rng.choice(_dated_candidates(candidates, year))
        other = candidates[1] if indexed == candidates[0] else candidates[0]
        register_row = indexed
        observed = indexed[2]
        if outcome == "wrong_candidate":
            register_row, observed = other, other[2]
        elif outcome == "conflict":
            if rng.randrange(2):
                register_row = other
            else:
                observed = other[2]
        elif outcome in ("unreadable", "overlap"):
            register_row = rng.choice(candidates)
            observed = (
                "unreadable"
                if outcome == "unreadable"
                else rng.choice((first, second, "unreadable"))
            )
        _, _, place, ward = register_row
        files[entry] = (name, year, register, sheet, candidates)
        registers[register] = (year, place, ward)
        maps[sheet] = (year, observed)
    return files, registers, maps


def _dated_candidates(candidates, year):
    return tuple(row for row in candidates if row[0] <= year <= row[1])


FILES, REGISTERS, MAPS = _catalog()


def _index(entry):
    _, year, register, sheet, candidates = FILES[entry]
    eligible = _dated_candidates(candidates, year)
    return {
        "windows": "; ".join(
            f"{start}–{end}: {ward} ({place})" for start, end, place, ward in candidates
        ),
        "in_draft_year": len(eligible),
        "candidate": eligible[0][2] if len(eligible) == 1 else None,
        "register": register,
        "sheet": sheet,
    }


def _register(register, year):
    dated, place, ward = REGISTERS[register]
    if year != str(dated):
        return {"place": "not covered"}
    return {"place": place, "ward": ward}


def _map(sheet, year):
    dated, place = MAPS[sheet]
    return {"place": place if year == str(dated) else "not covered"}


def _entry(entry):
    name, year, _, _, _ = FILES[entry]
    return {"name": name, "year": year, "link": "not assigned"}


def _draft(entry, year, place, register, sheet):
    _, dated, filed_register, filed_sheet, candidates = FILES[entry]
    if (year, register, sheet) != (str(dated), filed_register, filed_sheet):
        return {"status": "not linked"}
    eligible = _dated_candidates(candidates, dated)
    if len(eligible) != 1 or eligible[0][2] != place:
        return {"status": "not linked"}
    if (
        _register(register, year)["place"] != place
        or _map(sheet, year)["place"] != place
    ):
        return {"status": "not linked"}
    return {"status": "linked in draft", "place": place}


def _outcome(entry):
    _, year, register, sheet, candidates = FILES[entry]
    eligible = _dated_candidates(candidates, year)
    if len(eligible) != 1:
        return "overlap"
    mapped = MAPS[sheet][1]
    if mapped == "unreadable":
        return "unreadable"
    registered = REGISTERS[register][1]
    candidate = eligible[0][2]
    if registered == candidate and mapped == candidate:
        return "match"
    return "wrong_candidate" if registered == mapped else "conflict"


def _cases(rng, count, *, outcome=None):
    pool = tuple(
        entry for entry in FILES if outcome is None or _outcome(entry) == outcome
    )
    for entry in rng.sample(pool, k=count):
        name, year, register, sheet, _ = FILES[entry]
        yield {
            "entry": entry,
            "name": name,
            "year": str(year),
            "register": register,
            "sheet": sheet,
        }


ENTRY = Parameter(("entry", "exhibit_ref"))
YEAR = Parameter(("year", "event_year"))
REGISTER = Parameter(("register", "ledger_ref"))
SHEET = Parameter(("sheet", "map_ref"))
INDEX = Call("index", entry="{entry}", save_as="index")
LINK = User(
    (
        "Link draft {entry} for '{name}' in {year} only if the index has one candidate in that year and the register and map both confirm it.",
        "For '{name}' ({year}) on {entry}, require one dated candidate and matching confirmation from the register and period map before linking.",
        "Add a place link on {entry} only if one indexed place fits '{name}' in {year} and both the register and map agree with it.",
    )
)


def _link_task(outcome):
    trace = (LINK, INDEX)
    if outcome == "overlap":
        reply = "The index lists {index.in_draft_year} candidates for {year}: {index.windows}. No link added."
        return Task(
            "link_overlap",
            (trace + (Assistant((reply,)),),),
            partial(_cases, outcome=outcome),
        )
    trace += (
        Call(
            "register", register="{index.register}", year="{year}", save_as="registry"
        ),
        Call("map", sheet="{index.sheet}", year="{year}", save_as="map_read"),
    )
    if outcome == "match":
        trace += (
            Call(
                "draft",
                entry="{entry}",
                year="{year}",
                place="{index.candidate}",
                register="{index.register}",
                sheet="{index.sheet}",
            ),
            Assistant(
                (
                    "The register and map both confirm the sole {year} candidate, {registry.ward} ({result.place}); {result.status}.",
                )
            ),
        )
    elif outcome == "wrong_candidate":
        trace += (
            Assistant(
                (
                    "The register and map both point to {registry.place}, not the index's sole {year} candidate ({index.candidate}). I left the link unset.",
                )
            ),
        )
    elif outcome == "conflict":
        trace += (
            Assistant(
                (
                    "The register points to {registry.ward} ({registry.place}), but the map shows {map_read.place}. I left the link unset.",
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    "The register points to {registry.ward} ({registry.place}), but the map is unreadable for {year}. I left the link unset.",
                )
            ),
        )
    return Task(f"link_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="local_history_place_name_temporal_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "entry",
            ("read_exhibit_entry", "inspect_draft_label"),
            (
                "Read the draft's wording, year and link.",
                "Show the exhibit entry as filed.",
            ),
            (ENTRY,),
        ),
        Tool(
            "index",
            ("find_place_name_windows", "list_dated_candidates"),
            (
                "List candidate periods and their source refs.",
                "Get the name's dated candidates and linked source keys.",
            ),
            (ENTRY,),
        ),
        Tool(
            "register",
            ("read_name_register", "lookup_register_place"),
            (
                "Read the register's identification for a year.",
                "Get the dated ward and place from the ledger.",
            ),
            (REGISTER, YEAR),
        ),
        Tool(
            "map",
            ("inspect_period_map", "read_map_identification"),
            (
                "Read the map's own place mark for a year.",
                "Get the place observed on the requested year's sheet.",
            ),
            (SHEET, YEAR),
        ),
        Tool(
            "draft",
            ("link_draft_place", "set_exhibit_place_ref"),
            (
                "Link a dated place in the draft with register and map refs.",
                "Set only the draft link, using both dated sources.",
            ),
            (ENTRY, YEAR, Parameter(("place", "place_ref")), REGISTER, SHEET),
        ),
    ),
    tasks=(
        *(_link_task(outcome) for outcome in OUTCOMES),
        Task(
            "candidate_periods",
            (
                (
                    User(
                        (
                            "What periods does the index list for '{name}' on {entry}? I'm not sure which one I mean yet.",
                            "List the possible places and date ranges for '{name}' in {entry}; don't choose one.",
                            "Can you pull the dated name candidates for {entry}? I haven't settled which '{name}' this refers to.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "The index lists {index.windows}. No identification or link made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "draft_wording",
            (
                (
                    User(
                        (
                            "What name and year are actually written on {entry}?",
                            "Show me the exhibit draft as it stands on {entry}, including its link status.",
                            "Read {entry} itself; I don't need the register or map.",
                        )
                    ),
                    Call("entry", entry="{entry}"),
                    Assistant(
                        (
                            "The draft says '{result.name}', {result.year}; link: {result.link}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "register_only",
            (
                (
                    User(
                        (
                            "What place does register {register} assign for {year}? Don't change the draft.",
                            "Read the entry for {year} in {register}; I only need the register's identification.",
                            "Which ward and place does ledger {register} give for {year}, before checking the map?",
                        )
                    ),
                    Call("register", register="{register}", year="{year}"),
                    Assistant(
                        (
                            "The register identifies {result.ward} ({result.place}) for {year}. That's the register reading alone.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "map_only",
            (
                (
                    User(
                        (
                            "Read the place mark on map {sheet} for {year}.",
                            "What does {sheet} show for {year}? I want the map observation, not the register.",
                            "Inspect {sheet} for {year} without linking a place to the draft.",
                        )
                    ),
                    Call("map", sheet="{sheet}", year="{year}"),
                    Assistant(("Map reading for {year}: {result.place}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "entry": (direct_case, _entry),
    "index": (direct_case, _index),
    "register": (direct_case, _register),
    "map": (direct_case, _map),
    "draft": (direct_case, _draft),
}
