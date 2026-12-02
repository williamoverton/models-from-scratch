"""Attribute an exact scanned copy, not just its title or an old shelf tally."""

from itertools import product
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


def _records():
    rng = Random(71622)
    adjectives = (
        "Ashen",
        "Blue",
        "Borrowed",
        "Bright",
        "Crooked",
        "Distant",
        "Fallow",
        "Hidden",
        "Hollow",
        "Quiet",
        "Rainy",
        "Silver",
        "Still",
        "Summer",
        "Tidal",
        "Winter",
    )
    nouns = (
        "Atlas",
        "Barn",
        "Bell",
        "Bridge",
        "Cairn",
        "Canal",
        "Chimney",
        "Clock",
        "Door",
        "Field",
        "Garden",
        "Gate",
        "Grove",
        "Harbor",
        "Hill",
        "House",
        "Island",
        "Lantern",
        "Lane",
        "Ledger",
        "Letter",
        "Library",
        "Map",
        "Mile",
        "Mill",
        "Orchard",
        "Path",
        "Pier",
        "Press",
        "River",
        "Road",
        "Roof",
        "Room",
        "Shore",
        "Station",
        "Stone",
        "Tower",
        "Trail",
        "Vale",
        "Wall",
    )
    titles = list(product(adjectives, nouns))
    rng.shuffle(titles)
    refs = iter(
        f"{n:05x}" for n in rng.sample(range(0x10000, 0xFFFFF), len(titles) * 5)
    )
    editions = (
        "trade",
        "large print",
        "illustrated",
        "revised",
        "numbered",
        "clothbound",
        "school",
        "pocket",
    )
    consignors = (
        "Leah Moss",
        "Mira Rowe",
        "Jules Wade",
        "Nico Finn",
        "Inez Penn",
        "Alex Cade",
        "Omar Reed",
        "Ruth Snow",
    )
    outcomes = [0, 0, 0, 1, 2, 3, 4, 5] * (len(titles) // 8)
    rng.shuffle(outcomes)
    for (adjective, noun), outcome in zip(titles, outcomes):
        copy, other_copy, slip, movement, shelf = (next(refs) for _ in range(5))
        edition, other_edition = rng.sample(editions, 2)
        owner, other_owner = rng.sample(consignors, 2)
        variants = [edition, other_edition]
        rng.shuffle(variants)
        yield {
            "copy": copy,
            "title": f"{adjective} {noun}",
            "edition": edition,
            "slip": slip,
            "shelf": shelf,
            "posted_units": rng.randrange(1, 15),
            "tally_day": rng.randrange(1, 29),
            "movement": movement,
            "intake_copy": other_copy if outcome == 1 else copy,
            "intake_edition": other_edition if outcome == 2 else edition,
            "owner": owner,
            "movement_copy": other_copy if outcome == 5 else copy,
            "movement_owner": other_owner if outcome == 3 else owner,
            "movement_state": "released" if outcome == 4 else "held",
            "variants": ", ".join(variants),
        }


_ROWS = {row["copy"]: row for row in _records()}
_SLIPS = {row["slip"]: row for row in _ROWS.values()}
_MOVEMENTS = {row["movement"]: row for row in _ROWS.values()}
_SHELVES = {row["shelf"]: row for row in _ROWS.values()}
_TITLES = {row["title"]: row for row in _ROWS.values()}


def _scan(copy):
    row = _ROWS[copy]
    return {
        "title": row["title"],
        "edition": row["edition"],
        "intake_ref": row["slip"],
        "log_ref": row["movement"],
    }


def _intake(slip):
    row = _SLIPS[slip]
    return {
        "copy": row["intake_copy"],
        "edition": row["intake_edition"],
        "consignor": row["owner"],
    }


def _movement(log):
    row = _MOVEMENTS[log]
    return {
        "copy": row["movement_copy"],
        "consignor": row["movement_owner"],
        "state": row["movement_state"],
    }


def _tally(shelf):
    row = _SHELVES[shelf]
    return {
        "title": row["title"],
        "counted_day": row["tally_day"],
        "posted_units": row["posted_units"],
    }


def _editions(title):
    return {"editions": _TITLES[title]["variants"]}


def _cases(rng, count):
    for row in rng.sample(tuple(_ROWS.values()), count):
        copy, slip = row["copy"], row["slip"]
        scanned, signed, logged = _scan(copy), _intake(slip), _movement(row["movement"])
        if (copy, scanned["edition"]) != (signed["copy"], signed["edition"]):
            result = "The intake tag or edition does not match the scan; no custody attribution."
        elif (copy, signed["consignor"]) != (logged["copy"], logged["consignor"]):
            result = "The movement log disagrees with intake; no custody attribution."
        elif logged["state"] != "held":
            result = "The copy was released; do not count it as held for the consignor."
        else:
            result = f"Confirmed in custody for {signed['consignor']}."
        yield {
            "copy": copy,
            "slip": slip,
            "shelf": row["shelf"],
            "title": row["title"],
            "conclusion": result,
        }


SCAN = Call("scan", copy="{copy}", save_as="scanned")
SIMULATIONS = {
    "scan": (direct_case, _scan),
    "intake": (direct_case, _intake),
    "movement": (direct_case, _movement),
    "tally": (direct_case, _tally),
    "editions": (direct_case, _editions),
}

SCHEMA = Schema(
    id="bookshop_consignment_edition_custody",
    offer_all_tools=True,
    tools=(
        Tool(
            "scan",
            ("read_scanned_copy", "copy_tag_details"),
            (
                "Read a copy's title, edition and evidence pointers.",
                "Find the scanner observation by exact tag.",
            ),
            (Parameter(("copy", "copy_tag")),),
        ),
        Tool(
            "intake",
            ("read_signed_intake", "intake_slip_details"),
            (
                "Read the tag, edition and consignor on signed intake.",
                "Get the original consignment intake record by slip.",
            ),
            (Parameter(("slip", "intake_ref")),),
        ),
        Tool(
            "movement",
            ("read_custody_log", "copy_movement_record"),
            (
                "Read the current custody observation from the movement log.",
                "Look up held or released status and the credited consignor.",
            ),
            (Parameter(("log", "log_ref")),),
        ),
        Tool(
            "tally",
            ("read_posted_shelf_tally", "shelf_count_snapshot"),
            (
                "Read a dated aggregate shelf count, not copy ownership.",
                "Get the posted title tally and its count date.",
            ),
            (Parameter(("shelf", "tally_ref")),),
        ),
        Tool(
            "editions",
            ("list_catalog_editions", "find_title_variants"),
            (
                "List catalog variants for an exact title.",
                "Read the editions filed under a title.",
            ),
            (Parameter(("title", "book_title")),),
        ),
    ),
    tasks=(
        Task(
            "reconcile_exact_custody",
            (
                (
                    User(
                        (
                            "Who, if anyone, should get custody credit for copy {copy}? Cross-check scan, signed intake and movement; ignore title tallies.",
                            "Reconcile scanned copy {copy}. Credit a consignor only when the intake matches tag and edition and the movement record confirms it's held for them.",
                            "Before attributing {copy}, verify its exact edition and tag against intake and check current custody independently. Report disagreements; don't change inventory.",
                        )
                    ),
                    SCAN,
                    Call("intake", slip="{scanned.intake_ref}", save_as="signed"),
                    Call("movement", log="{scanned.log_ref}", save_as="logged"),
                    Assistant(
                        (
                            "Scan: {copy}, {scanned.title} ({scanned.edition}). Intake: {signed.copy}, {signed.edition}, {signed.consignor}. Movement: {logged.copy}, {logged.state} for {logged.consignor}. {conclusion}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_copy_label",
            (
                (
                    User(
                        (
                            "Read the scanned label for {copy}, not the ownership record.",
                            "Which title and edition did tag {copy} scan as?",
                            "Identify the book from scan {copy}; no custody check.",
                        )
                    ),
                    SCAN,
                    Assistant(
                        (
                            "{copy} scanned as {scanned.title}, {scanned.edition} edition.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_deposit",
            (
                (
                    User(
                        (
                            "What did the consignor sign in on intake slip {slip}?",
                            "Read the original signed tag, edition and consignor from {slip}.",
                            "Pull intake slip {slip}, not the current movement log.",
                        )
                    ),
                    Call("intake", slip="{slip}"),
                    Assistant(
                        (
                            "Slip {slip}: copy {result.copy}, {result.edition} edition, signed in for {result.consignor}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_historical_tally",
            (
                (
                    User(
                        (
                            "Show the dated title tally {shelf}, without attributing copies.",
                            "When was {shelf} counted and how many units did it show?",
                            "Get the posted shelf figure for {shelf}; don't treat it as current custody.",
                        )
                    ),
                    Call("tally", shelf="{shelf}"),
                    Assistant(
                        (
                            "{result.title}: {result.posted_units} units on day {result.counted_day}; this is a title tally.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "list_title_variants",
            (
                (
                    User(
                        (
                            "Which editions of {title} does our catalog list?",
                            "Show the variants filed under {title}, not available copies.",
                            "Look up {title}'s edition options. No ownership or stock count.",
                        )
                    ),
                    Call("editions", title="{title}"),
                    Assistant(("Catalog editions for {title}: {result.editions}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
