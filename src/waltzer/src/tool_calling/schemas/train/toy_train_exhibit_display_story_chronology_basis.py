"""Use the explicitly chosen chronology rather than conflating three date bases."""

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


BASES = ("depicted", "manufacturing", "acquisition")
YEAR_RANGES = {
    "depicted": range(1840, 1980),
    "manufacturing": range(1950, 2005),
    "acquisition": range(2006, 2026),
}


def _build():
    rng = Random(91528)
    refs = iter(
        f"{n:07x}" for n in rng.sample(range(0x1000000, 0x10000000), 220 * 6 * 7)
    )
    briefs, dates, notes, installed, by_proof = {}, {}, {}, {}, {}
    pools = {
        key: [] for key in ("ready", "basis", "missing", "tie", "subject", "draft")
    }
    for outcome, pool in pools.items():
        for _ in range(220):
            story, a, b, other = (next(refs) for _ in range(4))
            basis = rng.choice(BASES)
            filings = {}
            for kind in BASES:
                proof = next(refs)
                filings[kind] = {
                    "extract": proof,
                    "basis": kind,
                    "years": dict(zip((a, b), rng.sample(YEAR_RANGES[kind], 2))),
                }
                dates[story, kind] = filings[kind]
                by_proof[proof] = filings[kind]
            years = filings[basis]["years"]
            older, newer = sorted(years, key=years.__getitem__)
            briefs[story] = {
                "members": rng.sample([a, b], 2),
                "status": "draft" if outcome == "draft" else "cleared",
            }
            if outcome == "basis":
                alternate = rng.choice([value for value in BASES if value != basis])
                dates[story, basis] = filings[alternate]
            elif outcome == "subject":
                years[other] = years.pop(rng.choice([a, b]))
            elif outcome == "missing":
                years[rng.choice([a, b])] = None
            elif outcome == "tie":
                years[newer] = years[older]
            installed[story] = {"displayed": f"{newer} then {older}"}
            notes[story] = {
                "purpose": rng.choice(
                    (
                        "show the era represented",
                        "show the history of toy production",
                        "show how the collection grew",
                    )
                ),
                "changeover": rng.choice(
                    ("summer gallery refresh", "family weekend", "volunteer preview")
                ),
            }
            pool.append(
                {"story": story, "basis": basis, "order": f"{older} then {newer}"}
            )
    return briefs, dates, notes, installed, by_proof, pools


BRIEFS, DATES, NOTES, INSTALLED, BY_PROOF, POOLS = _build()
ALL = tuple(case for pool in POOLS.values() for case in pool)


def _brief(story):
    return BRIEFS[story]


def _dates(story, basis):
    return DATES[story, basis]


def _notes(story):
    return NOTES[story]


def _installed(story):
    return INSTALLED[story]


def _set_order(story, basis, extract, order):
    brief, filing = BRIEFS[story], BY_PROOF[extract]
    years = filing["years"]
    if (
        brief["status"] != "cleared"
        or filing["basis"] != basis
        or set(years) != set(brief["members"])
        or None in years.values()
        or len(set(years.values())) != 2
        or " then ".join(sorted(years, key=years.__getitem__)) != order
    ):
        return {"updated": False}
    return {"order": order}


def _cases(rng, count, *, outcome=None):
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, calls, reply, outcome=None):
    return Task(
        key, ((request, *calls, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


STORY = Parameter(("story", "panel_ref"))
BASIS = Parameter(("basis", "date_kind"))
BRIEF = Call("brief", story="{story}", save_as="briefing")
DATING = Call("dates", story="{story}", basis="{basis}", save_as="dating")
NOTE = Call("notes", story="{story}")
INSTALLED_ORDER = Call("installed", story="{story}")
SORT = Call(
    "set_order",
    story="{story}",
    basis="{basis}",
    extract="{dating.extract}",
    order="{order}",
)
CHANGE = User(
    (
        "Reorder story {story} oldest first by {basis} year, only if the brief is cleared and the extract covers the exact pair with distinct years on that basis.",
        "At {story}, use {basis} year for earliest-to-latest order. Change it only with a cleared brief and matching-basis dates that distinguish both listed models.",
        "Put {story} in ascending {basis} year order if cleared and the extract matches the basis and both models, each with a different known year.",
    )
)

SCHEMA = Schema(
    "toy_train_exhibit_display_story_chronology_basis",
    (
        Tool(
            "brief",
            ("read_story_brief", "get_panel_clearance"),
            (
                "Read the cleared or draft brief and its model pair.",
                "Get approved display membership and clearance status.",
            ),
            (STORY,),
        ),
        Tool(
            "dates",
            ("read_dating_extract", "find_story_years"),
            (
                "Get the dating extract filed for a requested basis.",
                "Read the returned basis and dated models from the year ledger.",
            ),
            (STORY, BASIS),
        ),
        Tool(
            "notes",
            ("read_interpretive_notes", "get_story_purpose"),
            (
                "Read the story's curatorial purpose and changeover notes.",
                "Get the intended message for visitors.",
            ),
            (STORY,),
        ),
        Tool(
            "installed",
            ("read_installed_order", "get_current_sequence"),
            (
                "Read the sequence currently installed.",
                "List the pair in its present display order.",
            ),
            (STORY,),
        ),
        Tool(
            "set_order",
            ("set_story_sequence", "publish_panel_order"),
            (
                "Set the cleared panel's order using a dating extract; give earlier ref then later ref.",
                "Publish an oldest-first sequence as 'ref then ref' using the cited date extract and basis.",
            ),
            (
                STORY,
                BASIS,
                Parameter(("extract", "ledger_ref")),
                Parameter(("order", "earliest_first")),
            ),
        ),
    ),
    (
        _task(
            "curatorial_intent",
            User(
                (
                    "What is {story} meant to teach visitors? Leave the order alone.",
                    "Before we choose a chronology for {story}, tell me its interpretive purpose.",
                    "Why is {story} part of the exhibit? I haven't picked a date basis.",
                )
            ),
            (NOTE,),
            "The curatorial purpose is to {result.purpose}. I left the order unchanged.",
        ),
        _task(
            "current_sequence",
            User(
                (
                    "What is the actual left-to-right order at {story} now?",
                    "Read the installed sequence for {story}, not a date sort.",
                    "Which models come first and second as displayed at {story}?",
                )
            ),
            (INSTALLED_ORDER,),
            "The displayed order is {result.displayed}.",
        ),
        _task(
            "read_extract",
            User(
                (
                    "Read the years filed under the {basis} basis for {story}, including the returned basis.",
                    "For {story}, show the basis and years returned for {basis}; don't reorder anything.",
                    "What dates does the ledger return when requesting {basis} for {story}?",
                )
            ),
            (DATING,),
            "The extract reports {dating.basis} years: {dating.years}.",
        ),
        _task(
            "ready_to_publish",
            User(
                (
                    "Is {story} cleared for edits, or is the brief still a draft?",
                    "Read sign-off status for {story} without changing the sequence.",
                    "Check whether the story brief at {story} is cleared.",
                )
            ),
            (BRIEF,),
            "The story brief is {briefing.status}.",
        ),
        _task(
            "reorder",
            CHANGE,
            (BRIEF, DATING, SORT),
            "I set the {basis} sequence to {result.order}.",
            "ready",
        ),
        _task(
            "hold_wrong_basis",
            CHANGE,
            (BRIEF, DATING),
            "No change: the extract gives {dating.basis} years, not {basis} years.",
            "basis",
        ),
        _task(
            "hold_undated",
            CHANGE,
            (BRIEF, DATING),
            "No change: one of the listed models lacks a year on the chosen basis.",
            "missing",
        ),
        _task(
            "hold_tied_years",
            CHANGE,
            (BRIEF, DATING),
            "No change: both models have the same year on the chosen basis.",
            "tie",
        ),
        _task(
            "hold_other_pair",
            CHANGE,
            (BRIEF, DATING),
            "No change: the dating extract does not cover the exact cleared pair.",
            "subject",
        ),
        _task(
            "hold_uncleared",
            CHANGE,
            (BRIEF, DATING),
            "No change: the story brief is still a draft.",
            "draft",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("brief", _brief),
        ("dates", _dates),
        ("notes", _notes),
        ("installed", _installed),
        ("set_order", _set_order),
    )
}
