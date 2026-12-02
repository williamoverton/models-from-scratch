"""Read composite-region declarations without inferring hierarchy or measurements."""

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


_SHEETS = tuple(f"W{n}" for n in range(7, 87))
_REGIONS = ("shaded", "unshaded", "inset")
_PIECES = ("cap", "strip", "wedge", "notch", "panel", "band")
_EDGES = ("seam", "arc", "divider", "outer edge")
_rng = Random(64157)
_FIGURES = {}
_MANUSCRIPT = {}
_SOURCE_IDS = {}
_INDEX = {}

_fig_ids = iter(_rng.sample(range(4096, 65536), len(_SHEETS) * 3))
_record_ids = iter(_rng.sample(range(4096, 65536), len(_SHEETS) * 3 * len(_REGIONS)))
for _sheet in _SHEETS:
    _FIGURES[_sheet] = tuple(f"F{next(_fig_ids):x}" for _ in range(3))
    _partial_figure = _rng.choice(_FIGURES[_sheet])
    _omitted = _rng.choice(_REGIONS)
    _partial_regions = tuple(region for region in _REGIONS if region != _omitted)
    for _figure in _FIGURES[_sheet]:
        _present = _partial_regions if _figure == _partial_figure else _REGIONS
        for _region in _present:
            _others = tuple(region for region in _present if region != _region)
            _members = tuple(sorted(_rng.sample(_PIECES, _rng.choice((1, 2, 3)))))
            _boundary = _rng.choice(
                (
                    "no link declared",
                    "not documented",
                    *(
                        f"{edge} to {neighbor}"
                        for edge, neighbor in product(_EDGES, _others)
                    ),
                )
            )
            # An earlier named region can be an exact parent; a boundary link is not one.
            _earlier = _present[: _present.index(_region)]
            _parent = _rng.choice(
                (
                    "figure level (no parent)",
                    "parent not stated",
                    "parent disputed",
                    *_earlier,
                )
            )
            _source_id = f"m{next(_record_ids):x}"
            _SOURCE_IDS[_sheet, _figure, _region] = _source_id
            _MANUSCRIPT[_source_id] = (_members, _boundary, _parent)
            _fault = _rng.choice((None, None, None, "members", "boundary", "hierarchy"))
            _INDEX[_source_id] = (
                _members[1:] if _fault == "members" else _members,
                (
                    "not documented"
                    if _boundary != "not documented"
                    else "no link declared"
                )
                if _fault == "boundary"
                else _boundary,
                (
                    "figure level (no parent)"
                    if _parent == "parent not stated"
                    else "parent not stated"
                )
                if _fault == "hierarchy"
                else _parent,
            )
_SCOPES = tuple(_SOURCE_IDS)


def _mapping(sheet, figure, region):
    ref = _SOURCE_IDS[sheet, figure, region]
    members, boundary, parent = _MANUSCRIPT[ref]
    return {
        "ref": ref,
        "members": ", ".join(members),
        "boundary": boundary,
        "hierarchy": parent,
    }


def _boundary(sheet, figure, region):
    return {"link": _MANUSCRIPT[_SOURCE_IDS[sheet, figure, region]][1]}


def _hierarchy(sheet, figure, region):
    return {"parent": _MANUSCRIPT[_SOURCE_IDS[sheet, figure, region]][2]}


def _figures(sheet, region):
    matches = [
        figure for figure in _FIGURES[sheet] if (sheet, figure, region) in _SOURCE_IDS
    ]
    return {"figures": ", ".join(matches)}


def _audit(ref):
    source = _MANUSCRIPT[ref]
    indexed = _INDEX[ref]
    mismatches = [
        name
        for name, expected, actual in zip(
            ("membership", "boundary link", "hierarchy"), source, indexed, strict=True
        )
        if expected != actual
    ]
    return {
        "finding": f"Index disagrees on {', '.join(mismatches)}."
        if mismatches
        else "Index matches all three fields."
    }


def _cases(rng, count):
    for sheet, figure, region in rng.choices(_SCOPES, k=count):
        yield dict(sheet=sheet, figure=figure, region=region)


_SHEET = Parameter(("sheet", "worksheet"))
_FIGURE = Parameter(("figure", "figure_id"))
_REGION = Parameter(("region", "region_label"))
_SCOPE = (_SHEET, _FIGURE, _REGION)
_EXACT = dict(sheet="{sheet}", figure="{figure}", region="{region}")
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("mapping", _mapping),
        ("boundary", _boundary),
        ("hierarchy", _hierarchy),
        ("figures", _figures),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "geometry_worksheet_composite_figure_region_index",
    (
        Tool(
            "mapping",
            ("source_region_map", "read_member_declarations"),
            (
                "Read declared members, boundary and hierarchy from the manuscript.",
                "Get the source mapping for one figure's region.",
            ),
            _SCOPE,
        ),
        Tool(
            "boundary",
            ("region_boundary_link", "lookup_region_seam"),
            (
                "Read the region's declared boundary link.",
                "Find the documented neighbor at a boundary.",
            ),
            _SCOPE,
        ),
        Tool(
            "hierarchy",
            ("read_region_parent", "get_hierarchy_entry"),
            (
                "Read the declared hierarchy status only.",
                "Look up the parent entry without inferring nesting.",
            ),
            _SCOPE,
        ),
        Tool(
            "figures",
            ("figures_with_region", "find_region_figures"),
            (
                "List figure IDs carrying a region label on this sheet.",
                "Find figure scopes for a region name that may repeat.",
            ),
            (_SHEET, _REGION),
        ),
        Tool(
            "audit",
            ("audit_composite_index", "check_region_readback"),
            (
                "Compare the independent index readback against a source mapping ref.",
                "Check indexed fields against a manuscript region record.",
            ),
            (Parameter(("ref", "source_map_ref")),),
        ),
    ),
    (
        Task(
            "map_declarations",
            (
                (
                    User(
                        (
                            "For {region} in figure {figure} on {sheet}, map only the declared pieces, boundary link and parent status.",
                            "Read the manuscript mapping for {sheet} / {figure} / {region}. Keep the parent unresolved if it's unclear.",
                            "I need the recorded membership, boundary and hierarchy of {region} in {sheet} figure {figure}; no measurements.",
                        )
                    ),
                    Call("mapping", **_EXACT),
                    Assistant(
                        (
                            "Members: {result.members}. Boundary: {result.boundary}. Hierarchy: {result.hierarchy}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "boundary_only",
            (
                (
                    User(
                        (
                            "What boundary link is declared for {region} on {sheet}, figure {figure}?",
                            "Read the seam or neighbor entry only: {sheet}, {figure}, region {region}.",
                            "Find the recorded boundary link for figure {figure}'s {region} region on {sheet}; don't infer a link.",
                        )
                    ),
                    Call("boundary", **_EXACT),
                    Assistant(("Boundary record: {result.link}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hierarchy_only",
            (
                (
                    User(
                        (
                            "Check the declared parent of {region} in {sheet} figure {figure}; don't use its neighbors to guess.",
                            "For {sheet}, figure {figure}, is the {region} region's hierarchy documented or unresolved?",
                            "Read only the parent entry for the {region} region in figure {figure} on {sheet}.",
                        )
                    ),
                    Call("hierarchy", **_EXACT),
                    Assistant(("Hierarchy: {result.parent}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_index",
            (
                (
                    User(
                        (
                            "Audit index readback for {region} on {sheet}, figure {figure}, against the manuscript. Don't fix it.",
                            "In {sheet} figure {figure}, does the indexed mapping of {region} agree with source on membership, boundary and parent?",
                            "Cross-check the manuscript and index for {sheet} / {figure} / {region}; tell me which fields differ.",
                        )
                    ),
                    Call("mapping", save_as="source_map", **_EXACT),
                    Call("audit", ref="{source_map.ref}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scope_repeated_label",
            (
                (
                    User(
                        (
                            "I need the mapping for {region} on {sheet}, but don't have its figure ID. Which figures use that label?",
                            "Before looking up {region} on {sheet}, list possible figure IDs. Don't assume a figure.",
                            "What figure could {region} on {sheet} refer to? Give me the matching IDs so I can pick one.",
                        )
                    ),
                    Call("figures", sheet="{sheet}", region="{region}"),
                    Assistant(
                        (
                            "{region} appears under {result.figures}. Which figure should I use?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
