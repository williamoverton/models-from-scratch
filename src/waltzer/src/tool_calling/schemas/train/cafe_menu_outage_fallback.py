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


ITEMS = ("chai", "cold brew", "oat latte", "mint tea", "cocoa", "lemon soda")
STATES = ("available", "unavailable")


def _menu_records():
    refs, data = Random(31), Random(913)
    for number in refs.sample(range(10000, 100000), 4096):
        yield (
            f"M{number}",
            (
                data.choice(ITEMS),
                data.choice((*STATES, "timeout", "timeout", "missing item")),
                data.choice(("current", "current", "stale", "missing")),
                data.choice(STATES),
                data.choice(("signed", "unsigned")),
                data.choice(STATES),
            ),
        )


RECORDS = dict(_menu_records())


def _live(check):
    return {"status": RECORDS[check][1]}


def _cache(check):
    _, _, age, state, _, _ = RECORDS[check]
    return {"age": age, "status": state if age != "missing" else "unknown"}


def _handoff(check):
    _, _, _, _, signoff, state = RECORDS[check]
    return {
        "signoff": signoff,
        "status": state,
        "usable": state if signoff == "signed" else "unknown",
    }


def _compare(age, cached, counter):
    if age != "current":
        return {
            "finding": f"Cache is {age}; the counter reports {counter}. No usable cache verification"
        }
    if cached != counter:
        return {
            "finding": f"Cache says {cached}, but the counter says {counter}. Resolve the discrepancy"
        }
    return {"finding": f"The cache and the counter agree: {cached}"}


def _stage(item, check):
    return {
        "record": check,
        "draft": f"{item.capitalize()} is currently unavailable.",
        "publication": "not published",
    }


def _cases(rng, count, *, branch=None):
    candidates = []
    for check, (item, live, age, cache, signoff, handoff) in RECORDS.items():
        if live in STATES:
            path = "live"
        elif age == "current":
            path = "cache_out" if cache == "unavailable" else "cache_in"
        elif signoff == "signed":
            path = "handoff_out" if handoff == "unavailable" else "handoff_in"
        else:
            path = "unresolved"
        if branch is None or path in branch:
            candidates.append((check, item))
    for check, item in rng.sample(candidates, count):
        yield {"check": check, "item": item, "counter": rng.choice(STATES)}


CHECK = Parameter(("check", "menu_record"))
LIVE_ONLY = User(
    (
        "Check the live menu response for {item} on {check}. If the feed didn't answer for it, say so; don't substitute another source.",
        "For {check}, tell me what the live feed alone returned for {item}. Keep timeout or missing-entry errors visible.",
        "I need the live lookup for {item}, ref {check}, without fallback. Did it return a status?",
    )
)
HANDOFF_ONLY = User(
    (
        "Read the shift handoff for {item} on {check}. Tell me the status it claims and whether it was signed.",
        "What did the shift note at {check} say about {item}? Include the sign-off, no changes.",
        "On {check} I want the shift handoff, not the live menu. Was the entry for {item} signed and what did it say?",
    )
)
COMPARE = User(
    (
        "I checked with the counter: {item} is {counter}. Compare that with the cache for {check}. Only a current cache can verify; report any disagreement. No changes.",
        "For {item} ({check}), staff at the counter confirmed {counter}. Does a current cache agree? Don't stage or publish a notice.",
        "Our counter check found {item} {counter}. Verify against the cache on {check} if current; tell me if it disagrees or can't be used. Read only.",
    )
)
LOOKUP = User(
    (
        "Can we serve {item} on {check}? Use live first, then current cache on error or omission, then signed handoff. If none works, say unknown. Don't draft anything.",
        "For {check}, report {item}'s availability: live if usable, else current cache, else signed shift note. No notice.",
        "Find {item}'s status for {check}. Prefer the live entry; if it fails or omits the item, try current cache, then signed handoff. Report only.",
    )
)
DRAFT = User(
    (
        "On {check}, stage an unavailable notice for {item} only if a current cache or signed handoff confirms it after the live feed fails or omits it. Try live, then current cache, then signed handoff. Never publish.",
        "For {item} ({check}), use live, then current cache, then signed handoff. Only on live failure or omission and authoritative fallback saying unavailable, leave an unpublished draft.",
        "Check {item} on {check}. Use live first. On missing entry or timeout, prefer current cache to signed handoff. If fallback confirms unavailable, draft a notice but don't publish; otherwise no draft.",
    )
)
LIVE = Call("live", save_as="feed", check="{check}")
CACHE = Call("cache", save_as="saved", check="{check}")
HANDOFF = Call("handoff", save_as="note", check="{check}")
STAGE = Call("stage", item="{item}", check="{check}")
STAGED = Assistant(
    ("Staged for {result.record}: '{result.draft}' {result.publication}.",)
)


SCHEMA = Schema(
    id="cafe_menu_outage_fallback",
    offer_all_tools=True,
    tools=(
        Tool(
            "live",
            ("read_live_menu_entry", "live_item_lookup"),
            (
                "Read the live menu result, including errors and missing items.",
                "Fetch live availability; report transport or entry failure.",
            ),
            (CHECK,),
        ),
        Tool(
            "cache",
            ("read_cached_menu_entry", "cached_item_snapshot"),
            (
                "Fetch cached availability and whether it is current.",
                "Inspect the saved menu entry's status and freshness.",
            ),
            (CHECK,),
        ),
        Tool(
            "handoff",
            ("read_shift_menu_note", "handoff_availability"),
            (
                "Read the shift note's availability and sign-off.",
                "Get the staff handoff entry and signature status.",
            ),
            (CHECK,),
        ),
        Tool(
            "compare",
            ("reconcile_counter_and_cache", "check_menu_snapshot"),
            (
                "Compare a current cache entry to an independent counter observation.",
                "Report cache/counter agreement or disagreement; stale cache cannot verify.",
            ),
            (
                Parameter(("age", "freshness")),
                Parameter(("cached", "snapshot_status")),
                Parameter(("counter", "observed_status")),
            ),
        ),
        Tool(
            "stage",
            ("stage_menu_notice", "draft_item_unavailable"),
            (
                "Stage an unpublished item-unavailable notice.",
                "Save a draft outage notice without publishing it.",
            ),
            (Parameter(("item", "menu_item")), CHECK),
        ),
    ),
    tasks=(
        Task(
            "feed_response",
            (
                (
                    LIVE_ONLY,
                    LIVE,
                    Assistant(("The live result for {item}: {feed.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "shift_note",
            (
                (
                    HANDOFF_ONLY,
                    HANDOFF,
                    Assistant(
                        (
                            "Handoff: {item} is marked {note.status}; note is {note.signoff}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "counter_audit",
            (
                (
                    COMPARE,
                    CACHE,
                    Call(
                        "compare",
                        age="{saved.age}",
                        cached="{saved.status}",
                        counter="{counter}",
                    ),
                    Assistant(("{result.finding}. I made no changes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_live",
            (
                (LOOKUP, LIVE, Assistant(("Live menu: {item} is {feed.status}.",))),
                (
                    DRAFT,
                    LIVE,
                    Assistant(
                        (
                            "Live menu: {item} is {feed.status}. No feed failure or omission, so no draft staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("live",)),
        ),
        Task(
            "lookup_cache",
            (
                (
                    LOOKUP,
                    LIVE,
                    CACHE,
                    Assistant(
                        (
                            "Live lookup: {feed.status}. Current cache says {item} is {saved.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("cache_out", "cache_in")),
        ),
        Task(
            "lookup_handoff",
            (
                (
                    LOOKUP,
                    LIVE,
                    CACHE,
                    HANDOFF,
                    Assistant(
                        (
                            "Live: {feed.status}; cache: {saved.age}; handoff: {note.signoff}. {item} status: {note.usable}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("handoff_out", "handoff_in", "unresolved")),
        ),
        Task(
            "draft_from_cache",
            ((DRAFT, LIVE, CACHE, STAGE, STAGED),),
            partial(_cases, branch=("cache_out",)),
        ),
        Task(
            "draft_from_handoff",
            ((DRAFT, LIVE, CACHE, HANDOFF, STAGE, STAGED),),
            partial(_cases, branch=("handoff_out",)),
        ),
        Task(
            "draft_held_after_handoff",
            (
                (
                    DRAFT,
                    LIVE,
                    CACHE,
                    HANDOFF,
                    Assistant(
                        (
                            "No notice staged. Live: {feed.status}; cache: {saved.age}; handoff: {note.signoff}. {item} status: {note.usable}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("handoff_in", "unresolved")),
        ),
        Task(
            "draft_held_after_cache",
            (
                (
                    DRAFT,
                    LIVE,
                    CACHE,
                    Assistant(
                        (
                            "Live lookup: {feed.status}. Current cache says {item} is {saved.status}, so no draft was staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("cache_in",)),
        ),
    ),
)

SIMULATIONS = {
    "live": (direct_case, _live),
    "cache": (direct_case, _cache),
    "handoff": (direct_case, _handoff),
    "compare": (direct_case, _compare),
    "stage": (direct_case, _stage),
}
