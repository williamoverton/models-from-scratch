"""Require independent evidence for each detached cover and score block pair."""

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


def _match(a, b):
    return "unknown" if "unrecorded" in (a, b) else "matches" if a == b else "conflicts"


def _archive():
    rng = Random(98467)
    ids = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0x100000), 7200))
    accessions = iter(rng.sample(range(1000, 9999), 3600))
    trays, covers, blocks, drafts = {}, {}, {}, {}
    for _ in range(1200):
        tray, cover, block, paired_cover, paired_block, draft = (
            next(ids) for _ in range(6)
        )
        shelf = f"{rng.choice(('North', 'West', 'Annex'))} {rng.randrange(10, 90)}"
        entry = f"{rng.choice(('Ives', 'Mercer', 'Voss', 'Rowan'))} {next(accessions)}"
        other_shelf = rng.choice(
            (shelf, shelf, f"Tower {rng.randrange(10, 90)}", "unrecorded")
        )
        other_entry = rng.choice(
            (entry, entry, f"Lowe {next(accessions)}", "unrecorded")
        )
        covers[cover] = {"shelf": shelf, "entry": entry}
        blocks[block] = {"shelf": other_shelf, "entry": other_entry}
        prior_shelf = f"East {rng.randrange(10, 90)}"
        prior_entry = f"Lane {next(accessions)}"
        covers[paired_cover] = {"shelf": prior_shelf, "entry": prior_entry}
        blocks[paired_block] = {"shelf": prior_shelf, "entry": prior_entry}
        trays[tray] = {
            "cover": cover,
            "block": block,
            "confirmed": f"{paired_cover} / {paired_block}",
        }
        if _match(shelf, other_shelf) == _match(entry, other_entry) == "matches":
            drafts[cover, block] = draft
    return trays, covers, blocks, drafts


_TRAYS, _COVERS, _BLOCKS, _DRAFTS = _archive()
_BY_DRAFT = {draft: pair for pair, draft in _DRAFTS.items()}


def _cover(cover):
    return _COVERS[cover]


def _block(block):
    return _BLOCKS[block]


def _tray(tray):
    return _TRAYS[tray]


def _compare(cover, block):
    a, b = _COVERS[cover], _BLOCKS[block]
    shelf = _match(a["shelf"], b["shelf"])
    provenance = _match(a["entry"], b["entry"])
    result = {
        "shelf": f"{a['shelf']} / {b['shelf']}: {shelf}",
        "provenance": f"{a['entry']} / {b['entry']}: {provenance}",
    }
    if (cover, block) in _DRAFTS:
        result["draft"] = _DRAFTS[cover, block]
    return result


def _file(draft):
    cover, block = _BY_DRAFT[draft]
    return {"filed": f"Cover {cover} paired to score block {block}."}


def _cases(rng, count, *, eligible=None):
    pool = tuple(
        tray
        for tray, row in _TRAYS.items()
        if eligible is None or ((row["cover"], row["block"]) in _DRAFTS) == eligible
    )
    for _ in range(count):
        tray = rng.choice(pool)
        row = _TRAYS[tray]
        yield {"tray": tray, "cover": row["cover"], "block": row["block"]}


def _confirmed(rng, count):
    return _cases(rng, count, eligible=True)


def _unconfirmed(rng, count):
    return _cases(rng, count, eligible=False)


_FILE = User(
    (
        "On tray {tray}, file the remaining cover and score as a pair only if the old shelf and provenance entry both match. Don't pair by elimination.",
        "For {tray}, check the unpaired pieces. Record their pairing only if both the independent shelf and provenance records support that exact pair.",
        "One pair on {tray} is already accounted for. Pair the remaining cover and block only with a match in both source records, shelf and provenance.",
    )
)
_FRONTIER = (
    Call("tray", save_as="inventory", tray="{tray}"),
    Call("compare", cover="{inventory.cover}", block="{inventory.block}"),
)
COVER = Parameter(("cover", "wrapper_ref"))
BLOCK = Parameter(("block", "score_ref"))
SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("cover", _cover),
        ("block", _block),
        ("tray", _tray),
        ("compare", _compare),
        ("file", _file),
    )
}

SCHEMA = Schema(
    id="sheet_cover_bindery_detached_cover_pairing_frontier",
    offer_all_tools=True,
    tools=(
        Tool(
            "cover",
            ("read_detached_cover", "cover_accession_evidence"),
            (
                "Read original shelf and accession evidence for a cover.",
                "Inspect a detached cover's own record.",
            ),
            (COVER,),
        ),
        Tool(
            "block",
            ("read_score_block", "block_accession_evidence"),
            (
                "Read shelf and provenance records for a score block.",
                "Inspect the score block's separate accession record.",
            ),
            (BLOCK,),
        ),
        Tool(
            "tray",
            ("list_tray_frontier", "read_open_pairing_inventory"),
            (
                "List the tray's confirmed pair and unmatched pieces.",
                "Find the exact remaining cover and block without pairing them.",
            ),
            (Parameter(("tray", "tray_ref")),),
        ),
        Tool(
            "compare",
            ("check_exact_pair", "compare_pair_evidence"),
            (
                "Check shelf and provenance agreement for two exact items.",
                "Compare the cover and block's independent records.",
            ),
            (COVER, BLOCK),
        ),
        Tool(
            "file",
            ("file_detached_pair", "record_cover_block_link"),
            (
                "Record a pair using its verified draft ID.",
                "File a cover-block link supported by both witnesses.",
            ),
            (Parameter(("draft", "pair_token")),),
        ),
    ),
    tasks=(
        Task(
            "cover_evidence",
            (
                (
                    User(
                        (
                            "Read the old shelf label and provenance entry for detached cover {cover} only.",
                            "What does the cover archive say about {cover}'s shelf and accession?",
                            "Give the record for wrapper {cover}, not for a candidate score block.",
                        )
                    ),
                    Call("cover", cover="{cover}"),
                    Assistant(
                        (
                            "Cover {cover}: former shelf {result.shelf}; provenance entry {result.entry}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "block_evidence",
            (
                (
                    User(
                        (
                            "Which old shelf and provenance entry are recorded for score block {block}?",
                            "For {block}, look up the block's own accession evidence.",
                            "Read the shelf and provenance records of the score block {block}, not any cover.",
                        )
                    ),
                    Call("block", block="{block}"),
                    Assistant(
                        (
                            "Block {block}: former shelf {result.shelf}; provenance entry {result.entry}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory_only",
            (
                (
                    User(
                        (
                            "Inventory tray {tray}: what is already paired, and what is left unmatched? Don't make new links.",
                            "Which exact pieces on {tray} are still unpaired? Include the existing pair for context.",
                            "Read the pairing status of tray {tray}; no evidence check or changes, just the current inventory.",
                        )
                    ),
                    Call("tray", tray="{tray}"),
                    Assistant(
                        (
                            "Confirmed cover/block: {result.confirmed}. Unmatched: cover {result.cover}, block {result.block}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_pair_only",
            (
                (
                    User(
                        (
                            "Compare cover {cover} and score block {block} on shelf and provenance. Report only.",
                            "Do the old shelf and accession records for cover {cover} and block {block} separately match? Don't file a link.",
                            "Check both witnesses for the exact pair {cover} (cover) and {block} (block); leave the records untouched.",
                        )
                    ),
                    Call("compare", cover="{cover}", block="{block}"),
                    Assistant(
                        ("Shelf: {result.shelf}. Provenance: {result.provenance}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_confirmed",
            (
                (
                    _FILE,
                    *_FRONTIER,
                    Call("file", save_as="receipt", draft="{result.draft}"),
                    Assistant(("Filed: {receipt.filed}",)),
                ),
            ),
            _confirmed,
        ),
        Task(
            "hold_unconfirmed",
            (
                (
                    _FILE,
                    *_FRONTIER,
                    Assistant(
                        (
                            "No pair filed. Shelf {result.shelf}; provenance {result.provenance}. Being the only pieces left isn't evidence.",
                        )
                    ),
                ),
            ),
            _unconfirmed,
        ),
    ),
)
