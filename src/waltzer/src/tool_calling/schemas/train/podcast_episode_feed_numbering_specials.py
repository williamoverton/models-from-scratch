"""Separate a podcast's numbered catalog from its chronological release list."""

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


_POLICIES = {
    "bonus": "Episodes and bonuses are numbered; specials are not.",
    "special": "Episodes and specials are numbered; bonuses are not.",
    "neither": "Only regular episodes are numbered; bonuses and specials are not.",
}
_APPENDIX = "List unnumbered entries after numbered ones, in release order."


def _manifest(feed):
    rows, _, _, _ = _FEEDS[feed]
    return {
        "entries": " ".join(
            f"{key}/{kind or '?'}/{number if number is not None else '-'}/d{day}"
            for key, kind, number, day in rows
        )
    }


def _policy(feed):
    _, policy, _, _ = _FEEDS[feed]
    return {"rule": f"{_POLICIES[policy]} {_APPENDIX}"}


def _release(rows):
    return sorted(rows, key=lambda row: row[3])


def _order(rows):
    release = _release(rows)
    numbered = sorted(
        (row for row in rows if row[2] is not None), key=lambda row: row[2]
    )
    catalog = [f"{key}#{number}" for key, _, number, _ in numbered]
    catalog.extend(f"{key}(-)" for key, _, number, _ in release if number is None)
    return f"{' '.join(catalog)} | {' '.join(row[0] for row in release)}"


def _problem(rows, policy):
    missing = [key for key, kind, _, _ in rows if not kind]
    if missing:
        return "Missing classification: " + ", ".join(missing) + "."
    numbers = {}
    for key, kind, number, _ in rows:
        if (number is not None) != (kind in ("episode", policy)):
            return f"{key}'s number conflicts with the policy."
        if number is not None:
            if number in numbers:
                return f"Duplicate #{number}: {numbers[number]} and {key}."
            numbers[number] = key
    return None


_rng = Random(26403)
_ids = _rng.sample(range(0x1000, 0xFFFF), 1600)
_refs = _rng.sample(range(0x1000, 0xFFFF), 3200)
_FEEDS, _SAVED, _ARCHIVE = {}, {}, {}
for _i, _token in enumerate(_ids):
    _feed = f"f{_token:x}"
    _keys = list("KLMN")
    _rng.shuffle(_keys)
    _policy_key = _rng.choice(tuple(_POLICIES))
    _kinds = ["episode", "bonus", "special", "episode"]
    _nums = iter(range(_rng.randrange(1, 80), 100))
    _numbering = [
        next(_nums) if kind in ("episode", _policy_key) else None for kind in _kinds
    ]
    _days = _rng.sample(range(2, 90), 4)
    _mode = _rng.choice(("clear", "clear", "unclassified", "collision"))
    if _mode == "unclassified":
        _kinds[_rng.randrange(len(_kinds))] = None
    elif _mode == "collision":
        _numbering[3] = _numbering[0]
    _rows = list(zip(_keys, _kinds, _numbering, _days, strict=True))
    _rng.shuffle(_rows)
    _draft = f"d{_refs[2 * _i]:x}" if not _problem(_rows, _policy_key) else None
    _FEEDS[_feed] = (_rows, _policy_key, _mode, _draft)
    if _draft:
        _receipt = f"r{_refs[2 * _i + 1]:x}"
        _SAVED[_draft] = _receipt
        # Detached archive inventory can carry an obsolete catalog or release index.
        _catalog = [
            f"{key}#{number}"
            for key, _, number, _ in sorted(
                (row for row in _rows if row[2] is not None), key=lambda row: row[2]
            )
        ]
        _catalog += [
            f"{key}(-)" for key, _, number, _ in _release(_rows) if number is None
        ]
        _released = [row[0] for row in _release(_rows)]
        _fault = _rng.randrange(5)
        if _fault == 0:
            _catalog[0], _catalog[1] = _catalog[1], _catalog[0]
        elif _fault == 1:
            _released[0], _released[1] = _released[1], _released[0]
        _ARCHIVE[_receipt] = (" ".join(_catalog), " ".join(_released))


def _plan(feed):
    rows, policy, _, draft = _FEEDS[feed]
    evidence = (
        f"key/class/no/day: {_manifest(feed)['entries']}. {_policy(feed)['rule']}"
    )
    issue = _problem(rows, policy)
    if issue:
        return {
            "evidence": evidence,
            "issue": issue,
            "release": " ".join(row[0] for row in _release(rows)),
        }
    return {"evidence": evidence, "orders": _order(rows), "draft": draft}


def _store(draft):
    return {"receipt": _SAVED[draft]}


def _compare(receipt, expected):
    catalog, release = _ARCHIVE[receipt]
    expected_catalog, expected_release = expected.split(" | ")
    catalog_check = (
        "Catalog matches."
        if catalog == expected_catalog
        else f"Catalog mismatch: {catalog}."
    )
    release_check = (
        "Release matches."
        if release == expected_release
        else f"Release mismatch: {release}."
    )
    return {"finding": f"{catalog_check} {release_check}"}


def _cases(rng, count, *, mode=None):
    population = [
        feed
        for feed, (_, _, status, _) in _FEEDS.items()
        if mode is None or status == mode
    ]
    for feed in rng.sample(population, count):
        yield {"feed": feed}


def _audit_cases(rng, count):
    receipts = {
        _order(rows): _SAVED[draft] for rows, _, _, draft in _FEEDS.values() if draft
    }
    for expected in rng.sample(tuple(receipts), count):
        yield {"receipt": receipts[expected], "expected": expected}


_PLAN = User(
    (
        "Show {feed}'s catalog order and release order separately. Flag anything that blocks either list; don't save.",
        "What order should I file {feed} in, and what order did the items come out? Just preview under the written rules.",
        "Read only: work out both orderings for {feed}, without guessing at classes or numbers.",
    )
)
_SAVE = User(
    (
        "If {feed} has an unambiguous catalog, save both orders to a local worksheet and verify them. Nothing goes live.",
        "Build and check a local index for {feed} only if both orders are settled by the records. Don't broadcast.",
        "For {feed}, file the catalog and release lists on disk only if the catalog checks out. Verify the worksheet; don't publish.",
    )
)
_HOLD = Assistant(
    ("{result.issue} Release order: {result.release}. No worksheet saved.",)
)
_FEED = Parameter(("feed", "series_ref"))

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("manifest", _manifest),
        ("policy", _policy),
        ("plan", _plan),
        ("store", _store),
        ("compare", _compare),
    )
}

SCHEMA = Schema(
    "podcast_episode_feed_numbering_specials",
    (
        Tool(
            "manifest",
            ("read_episode_manifest", "list_release_rows"),
            (
                "Read entry key, type, number and release day.",
                "Fetch stored metadata, without ordering or fixing it.",
            ),
            (_FEED,),
        ),
        Tool(
            "policy",
            ("read_numbering_policy", "lookup_catalog_rules"),
            (
                "Read the documented numbering and appendix rules.",
                "Find which classes get numbers and where unnumbered items go.",
            ),
            (_FEED,),
        ),
        Tool(
            "plan",
            ("preview_feed_orders", "reconcile_episode_indexes"),
            (
                "Compute both orders from metadata and policy; report blockers.",
                "Preview release chronology and catalog numbering.",
            ),
            (_FEED,),
        ),
        Tool(
            "store",
            ("save_local_feed_index", "write_order_worksheet"),
            (
                "Save a validated draft to a local worksheet only.",
                "Store both draft lists without publishing.",
            ),
            (Parameter(("draft", "order_plan")),),
        ),
        Tool(
            "compare",
            ("verify_feed_worksheet", "compare_saved_orders"),
            (
                "Check both stored orders against catalog | release.",
                "Compare independent worksheet readback with both expected lists, separated by |.",
            ),
            (
                Parameter(("receipt", "worksheet_ref")),
                Parameter(("expected", "expected_orders")),
            ),
        ),
    ),
    (
        Task(
            "raw_manifest",
            (
                (
                    User(
                        (
                            "Read the raw class, number and release day rows for {feed}.",
                            "Show what is actually recorded for {feed}'s items, including blanks.",
                            "Get the unsorted entry metadata for {feed}, not recommended order.",
                        )
                    ),
                    Call("manifest", feed="{feed}"),
                    Assistant(("Key/class/number/day: {result.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_lookup",
            (
                (
                    User(
                        (
                            "Which classes are meant to get numbers in {feed}?",
                            "Read {feed}'s numbering and appendix rules, not the entry list.",
                            "Show how {feed} documents treatment of bonuses and specials.",
                        )
                    ),
                    Call("policy", feed="{feed}"),
                    Assistant(("{result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "order_preview",
            (
                (
                    _PLAN,
                    Call("plan", feed="{feed}"),
                    Assistant(("Catalog | release: {result.orders}. Nothing saved.",)),
                ),
            ),
            partial(_cases, mode="clear"),
        ),
        Task(
            "preview_unclassified",
            ((_PLAN, Call("plan", feed="{feed}"), _HOLD),),
            partial(_cases, mode="unclassified"),
        ),
        Task(
            "preview_duplicate",
            ((_PLAN, Call("plan", feed="{feed}"), _HOLD),),
            partial(_cases, mode="collision"),
        ),
        Task(
            "save_orders",
            (
                (
                    _SAVE,
                    Call("plan", feed="{feed}", save_as="plan"),
                    Call("store", draft="{plan.draft}", save_as="saved"),
                    Call(
                        "compare", receipt="{saved.receipt}", expected="{plan.orders}"
                    ),
                    Assistant(
                        (
                            "Local worksheet {saved.receipt}. {result.finding} Nothing published.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="clear"),
        ),
        Task(
            "hold_unclassified",
            ((_SAVE, Call("plan", feed="{feed}"), _HOLD),),
            partial(_cases, mode="unclassified"),
        ),
        Task(
            "hold_duplicate",
            ((_SAVE, Call("plan", feed="{feed}"), _HOLD),),
            partial(_cases, mode="collision"),
        ),
        Task(
            "check_saved_orders",
            (
                (
                    User(
                        (
                            "Check worksheet {receipt} against '{expected}' in catalog | release order.",
                            "For local {receipt}, I expect catalog | release to be '{expected}'; verify only.",
                            "Read {receipt} back and compare both lists with '{expected}' (catalog | release).",
                        )
                    ),
                    Call("compare", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _audit_cases,
        ),
    ),
    offer_all_tools=True,
)
