"""Audit a map text alternative by canonical feature identity, not display name."""

from functools import partial
from itertools import permutations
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


_COHORTS = (
    "matches",
    "swap",
    "unresolved_id",
    "blank_id",
    "shared_name",
    "repeated_id",
    "omitted",
)
_NAMES = (
    "Pump House",
    "North Gate",
    "Ferry Slip",
    "Bike Hub",
    "Clock Court",
    "Boat Shed",
    "Fountain",
    "Glasshouse",
    "South Lawn",
    "Play Court",
    "Lift",
    "Bell Tower",
    "Viewpoint",
    "Cedar Steps",
    "East Portal",
    "Market Arch",
    "Ramp",
    "Picnic Lawn",
)


def _fixtures():
    rng = Random(56724)
    size = 200
    maps = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    alternatives = iter(rng.sample(range(1000, 9999), size * len(_COHORTS)))
    anchors = tuple(permutations(_NAMES, 2))
    for cohort in _COHORTS:
        # Stable first and last feature names make each fixture semantically distinct.
        for first, last in rng.sample(anchors, size):
            middle = rng.sample(
                [name for name in _NAMES if name not in (first, last)],
                rng.randint(2, 4),
            )
            names = [first, *middle, last]
            left, right = sorted(rng.sample(range(1, len(names) - 1), 2))
            if cohort == "shared_name" or (
                cohort in ("swap", "repeated_id") and rng.randrange(2) == 0
            ):
                names[right] = names[left]
            *ids, unlisted = [
                f"F{value}" for value in rng.sample(range(10, 100), len(names) + 1)
            ]
            entries = [
                [feature, name] for feature, name in zip(ids, names, strict=True)
            ]
            if cohort == "swap":
                entries[left], entries[right] = entries[right], entries[left]
            elif cohort == "unresolved_id":
                entries[left][0] = (
                    unlisted  # Exact name, but no such canonical feature ID.
                )
            elif cohort == "blank_id":
                entries[left][0] = None
            elif cohort == "repeated_id":
                entries[right][0] = ids[left]
            elif cohort == "omitted":
                entries.pop(left)
            index = {"alt": f"T{next(alternatives)}", "ordered_ids": ids}
            alternative = {"entries": entries}
            details = {
                "a": ids[left],
                "b": ids[right],
                "name": names[left],
                "unknown": unlisted,
                "a_pos": left + 1,
                "b_pos": right + 1,
            }
            placement = rng.choice(
                ("station map panel", "PDF appendix", "route overview", "visitor kiosk")
            )
            language = rng.choice(
                (
                    "English (UK)",
                    "English (US)",
                    "English (Ireland)",
                    "English (Canada)",
                )
            )
            edition = rng.choice(
                ("weekly proof", "winter print", "outreach draft", "kiosk refresh")
            )
            yield (
                _outcome(index, alternative),
                f"K{next(maps)}",
                index,
                alternative,
                details,
                placement,
                language,
                edition,
            )


def _outcome(index, alternative):
    canonical = index["ordered_ids"]
    ids = [feature for feature, _ in alternative["entries"]]
    if None in ids:
        return "blank_id"
    if set(ids) - set(canonical):
        return "unresolved_id"
    if len(set(ids)) != len(ids):
        return "repeated_id"
    if len(ids) < len(canonical):
        return "omitted"
    if ids != canonical:
        return "swap"
    names = [name for _, name in alternative["entries"]]
    return "shared_name" if len(set(names)) != len(names) else "matches"


_ROWS = {row[1]: row for row in _fixtures()}
_ALT_ROWS = {row[2]["alt"]: row for row in _ROWS.values()}


def _order(map_ref):
    return _ROWS[map_ref][2]


def _alternative(alt):
    return _ALT_ROWS[alt][3]


def _placement(map_ref):
    return {"placement": _ROWS[map_ref][5]}


def _language(alt):
    return {"language": _ALT_ROWS[alt][6]}


def _edition(map_ref):
    return {"edition": _ROWS[map_ref][7]}


def _cases(rng, count, *, cohort=None):
    pool = [row for row in _ROWS.values() if cohort is None or row[0] == cohort]
    for _, map_ref, index, _, details, *_ in rng.sample(pool, count):
        yield {"map_ref": map_ref, "alt": index["alt"], **details}


_MAP = Parameter(("map_ref", "map_key"))
_ALT = Parameter(("alt", "text_ref"))
_CHECK = User(
    (
        "Check the text alternative for {map_ref} against the canonical order of feature IDs. Report what you find, without editing.",
        "Does {map_ref}'s accessible text follow the reference reading order? Compare IDs, and only report the result.",
        "Audit the feature sequence in the text for {map_ref}. Use the canonical IDs rather than names; don't change the text.",
    )
)
_FINDINGS = {
    "matches": "The text alternative resolves to the canonical IDs in order, with no missing or extra features.",
    "swap": "The text alternative swaps {a} and {b}: canonically they're at positions {a_pos} and {b_pos}, respectively.",
    "unresolved_id": "At position {a_pos}, {unknown} isn't in the canonical feature list. I can't resolve that entry to {a} on name alone.",
    "blank_id": "Position {a_pos} has no feature ID. The name doesn't establish that it is the canonical {a}, so I can't verify the order.",
    "shared_name": "Both {a} and {b} display as {name}, but they're distinct features. Their IDs appear in the correct order.",
    "repeated_id": "The text uses {a} again at position {b_pos}, where the canonical order has {b}. That's a repeated ID, not merely a shared display name.",
    "omitted": "The text omits {a}, which belongs at position {a_pos}. The remaining IDs are in relative order, but the sequence is incomplete.",
}

SIMULATIONS = {
    "order": (direct_case, _order),
    "alternative": (direct_case, _alternative),
    "placement": (direct_case, _placement),
    "language": (direct_case, _language),
    "edition": (direct_case, _edition),
}

SCHEMA = Schema(
    id="map_access_label_reading_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "order",
            ("canonical_feature_order", "map_reading_index"),
            (
                "Read ordered canonical IDs and the linked text ref.",
                "Get the reference feature sequence for a map.",
            ),
            (_MAP,),
        ),
        Tool(
            "alternative",
            ("read_accessible_text", "alt_feature_list"),
            (
                "Read alt entries as ordered ID and display-name pairs.",
                "Get the text alternative's drafted feature sequence.",
            ),
            (_ALT,),
        ),
        Tool(
            "placement",
            ("text_placement", "alt_output_slot"),
            (
                "Find where the map alternative is meant to appear.",
                "Read the intended output location for the text.",
            ),
            (_MAP,),
        ),
        Tool(
            "language",
            ("text_locale", "alt_language_setting"),
            (
                "Read the locale configured on a text alternative.",
                "Get the language and regional setting of the alt text.",
            ),
            (_ALT,),
        ),
        Tool(
            "edition",
            ("map_edition", "map_proof_name"),
            (
                "Read the proof edition for a map.",
                "Get the map's recorded edition name.",
            ),
            (_MAP,),
        ),
    ),
    tasks=(
        *(
            Task(
                cohort,
                (
                    (
                        _CHECK,
                        Call("order", map_ref="{map_ref}", save_as="index"),
                        Call("alternative", alt="{index.alt}"),
                        Assistant((_FINDINGS[cohort],)),
                    ),
                ),
                partial(_cases, cohort=cohort),
            )
            for cohort in _COHORTS
        ),
        Task(
            "output_placement",
            (
                (
                    User(
                        (
                            "Where is the text alternative for {map_ref} supposed to appear?",
                            "Check the output location for {map_ref}'s accessible description, not its contents.",
                            "Which map panel or publication slot is the text for {map_ref} assigned to?",
                        )
                    ),
                    Call("placement", map_ref="{map_ref}"),
                    Assistant(("The assigned location is the {result.placement}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "configured_locale",
            (
                (
                    User(
                        (
                            "What locale is configured for text alternative {alt}?",
                            "Read the regional language setting for {alt}, not the feature names.",
                            "Find the configured language and region of the alternative {alt}.",
                        )
                    ),
                    Call("language", alt="{alt}"),
                    Assistant(("The locale is {result.language}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_name",
            (
                (
                    User(
                        (
                            "Which proof edition is map {map_ref} recorded under?",
                            "Look up the edition name for {map_ref}.",
                            "Can you check which edition {map_ref} belongs to? Just the edition, not the alt.",
                        )
                    ),
                    Call("edition", map_ref="{map_ref}"),
                    Assistant(("The recorded edition is {result.edition}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
