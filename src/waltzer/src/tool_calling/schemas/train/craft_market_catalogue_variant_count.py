"""Count stall designs and variants against a separate maker manifest."""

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


def _fixtures():
    rng = Random(50308)
    refs = iter(rng.sample(range(0x10000, 0xFFFFF), 6144))
    styles = ("Petal", "Ledge", "Curl", "Delta", "Spindle", "Feather")
    for index in range(3072):
        booth = f"{('Loft', 'Hall', 'Pier')[index // 1024]} {index % 1024 + 1}"
        sheet, manifest = (f"{next(refs):x}" for _ in range(2))
        sku = rng.sample(
            ("QT", "NX", "DB", "PK", "ZR", "TF", "WL", "HS", "GV", "MN"), 6
        )
        one, two, three = rng.sample(styles, 3)
        mapping = dict(zip(sku[:5], (one, one, two, two, three)))
        counted = rng.sample(sku[:5], rng.randint(2, 5))
        posted = {
            "designs": len({mapping[code] for code in counted}),
            "variants": len(counted),
        }
        # The board retains a prior stock count even when submitted stock changes.
        rows = (
            counted.copy()
            if rng.random() < 0.55
            else rng.sample(sku[:5], rng.randint(2, 5))
        )
        if rng.random() < 0.7:
            rows.append(rng.choice(rows))
        if rng.random() < 0.4:
            rows.append(rng.choice(("blank", sku[5])))
        if rng.random() < 0.2:
            rows.append(rng.choice(("blank", sku[5])))
        rng.shuffle(rows)
        yield booth, sheet, manifest, rows, mapping, posted


def _counts(rows, mapping):
    seen, duplicate, unassigned = set(), [], []
    for number, sku in enumerate(rows, 1):
        if sku != "blank":
            if sku in seen:
                duplicate.append(f"{number} ({sku})")
            seen.add(sku)
        if sku not in mapping:
            unassigned.append(f"{number} ({sku})")
    assigned = seen.intersection(mapping)
    return (
        len({mapping[sku] for sku in assigned}),
        len(assigned),
        ", ".join(duplicate) or "none",
        ", ".join(unassigned) or "none",
    )


_STALLS = {}
_SHEETS = {}
_MAKERS = {}
_POSTED = {}
for booth, sheet, manifest, rows, mapping, posted in _fixtures():
    _STALLS[booth] = sheet
    _SHEETS[sheet] = {"sheet": sheet, "manifest": manifest, "skus_in_row_order": rows}
    _MAKERS[manifest] = mapping
    _POSTED[booth] = posted


def _stall(booth):
    return _SHEETS[_STALLS[booth]]


def _manifest(manifest):
    return {"design_by_sku": _MAKERS[manifest]}


def _posted(booth):
    return _POSTED[booth]


def _preview(sheet, manifest):
    stall = _SHEETS[sheet]
    if stall["manifest"] != manifest:
        return {"summary": "Ineligible: wrong maker manifest"}
    designs, variants, duplicate, unassigned = _counts(
        stall["skus_in_row_order"], _MAKERS[manifest]
    )
    coverage = (
        f"Ineligible: unmapped rows {unassigned}"
        if unassigned != "none"
        else "Eligible"
    )
    return {
        "summary": f"{coverage}; {designs} designs, {variants} variants; duplicate rows: {duplicate}"
    }


def _stage(sheet, manifest):
    stall = _SHEETS[sheet]
    if stall["manifest"] != manifest:
        return {"blocked": "wrong maker manifest"}
    designs, variants, _, unassigned = _counts(
        stall["skus_in_row_order"], _MAKERS[manifest]
    )
    if unassigned != "none":
        return {"blocked": "unmapped stall rows"}
    return {"draft_designs": designs, "draft_variants": variants}


def _cases(rng, count, *, eligible=None):
    fixtures = []
    for booth, ref in _STALLS.items():
        stall = _SHEETS[ref]
        manifest = stall["manifest"]
        mapping = _MAKERS[manifest]
        designs, variants, duplicate, unassigned = _counts(
            stall["skus_in_row_order"], mapping
        )
        if eligible is not None and eligible != (unassigned == "none"):
            continue
        posted = _POSTED[booth]
        discrepancies = [
            label
            for label, computed in (("designs", designs), ("variants", variants))
            if posted[label] != computed
        ]
        verdict = (
            f"Mismatch in {' and '.join(discrepancies)}"
            if discrepancies
            else "Both counts match"
        )
        query = rng.choice(tuple(mapping))
        fixtures.append(
            dict(
                booth=booth,
                manifest=manifest,
                designs=designs,
                variants=variants,
                duplicate=duplicate,
                unassigned=unassigned,
                verdict=verdict,
                query=query,
                design=mapping[query],
            )
        )
    return rng.sample(fixtures, count)


BOOTH = Parameter(("booth", "stall"))
SHEET = Parameter(("sheet", "inventory_ref"))
MANIFEST = Parameter(("manifest", "maker_file"))
STALL = Call("stall", booth="{booth}", save_as="stall")
MAKER = Call("manifest", manifest="{stall.manifest}", save_as="maker")
ARGS = {"sheet": "{stall.sheet}", "manifest": "{stall.manifest}"}
ISSUES = "Duplicate rows: {duplicate}. Unassigned rows: {unassigned}."
COUNTS = "Assigned tally: {designs} designs and {variants} variants. " + ISSUES
SAVE = User(
    (
        "Correct the {booth} catalogue counts using the maker manifest, counting each SKU once. Save only if every stall row maps to the manifest; flag duplicates or unassigned rows.",
        "Update the count draft for {booth} only if the maker file accounts for every row. Deduplicate SKUs and report duplicates and unmapped rows.",
        "At {booth}, save distinct design and SKU counts if all the rows have maker assignments. Either way, flag repeats or rows without an assignment.",
    )
)


def _save(ok):
    if not ok:
        return (SAVE, STALL, MAKER, Assistant(("No counts saved. " + COUNTS,)))
    return (
        SAVE,
        STALL,
        MAKER,
        Call("stage", **ARGS),
        Assistant(
            (
                "Saved {result.draft_designs} designs and {result.draft_variants} variants in the draft. "
                + ISSUES,
            )
        ),
    )


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("stall", _stall),
        ("manifest", _manifest),
        ("posted", _posted),
        ("preview", _preview),
        ("stage", _stage),
    )
}
SCHEMA = Schema(
    id="craft_market_catalogue_variant_count",
    tools=(
        Tool(
            "stall",
            ("stall_stock_sheet", "booth_inventory_rows"),
            (
                "Read booth SKUs in stall row order and find the maker manifest ref.",
                "Open submitted stall inventory and its linked maker file.",
            ),
            (BOOTH,),
        ),
        Tool(
            "manifest",
            ("maker_sku_manifest", "approved_design_map"),
            (
                "Map each listed SKU to its maker's design.",
                "Read the maker's approved SKU-to-design assignments.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "posted",
            ("posted_catalogue_tally", "public_booth_counts"),
            (
                "Read design and variant counts currently posted for a booth.",
                "Get the separately published booth totals.",
            ),
            (BOOTH,),
        ),
        Tool(
            "preview",
            ("preview_count_correction", "dry_run_booth_tally"),
            (
                "Preview a count correction or list blockers without writing.",
                "Dry-run design and variant counts for a sheet and maker manifest.",
            ),
            (SHEET, MANIFEST),
        ),
        Tool(
            "stage",
            ("save_catalogue_tally", "stage_design_counts"),
            (
                "Save distinct counts to the booth draft when no row is unassigned.",
                "Stage corrected design and SKU totals for fully assigned stock.",
            ),
            (SHEET, MANIFEST),
        ),
    ),
    tasks=(
        *(
            Task(f"save_{ok}", (_save(ok),), partial(_cases, eligible=ok))
            for ok in (True, False)
        ),
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "Are the posted counts for {booth} right? Recount from the stall sheet and maker file, flag any duplicate or unmapped rows, and don't edit.",
                            "Verify the public design and variant totals at {booth} against the inventory and maker assignments. Report row issues too.",
                            "Compare the displayed {booth} tally with counts of distinct mapped designs and SKUs. Note repeats and missing assignments; no edits.",
                        )
                    ),
                    Call("posted", booth="{booth}", save_as="posted"),
                    STALL,
                    MAKER,
                    Assistant(
                        (
                            "{verdict}. Posted: {posted.designs} designs, {posted.variants} variants. "
                            + COUNTS,
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Preview a count correction for {booth} and flag repeats or missing maker assignments. Don't save.",
                            "Dry-run the draft tally update for {booth}; I need eligibility, both counts and row problems only.",
                            "Show what the count correction at {booth} would do, including any blockers and duplicate SKUs. No edits.",
                        )
                    ),
                    STALL,
                    Call("preview", **ARGS),
                    Assistant(("{result.summary}. Nothing saved.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "manifest",
            (
                (
                    User(
                        (
                            "Which design does SKU {query} belong to in maker manifest {manifest}?",
                            "Check maker file {manifest} for the design assigned to {query}, not the booth count.",
                            "I need the design name for {query} as recorded in {manifest}.",
                        )
                    ),
                    Call("manifest", manifest="{manifest}"),
                    Assistant(("{query} is assigned to {design}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
