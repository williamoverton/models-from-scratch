"""Plan virtual spread placements under pocket fit and panorama constraints."""

from itertools import pairwise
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


_SLOTS = ("L1", "L2", "L3", "R1", "R2")
_PAIRS = tuple((a, b) for a, b in pairwise(_SLOTS) if a[0] == b[0])


def _records():
    rng = Random(192719)
    pages, cards, maps = (rng.sample(range(1000, 9999), 640) for _ in range(3))
    for page, card, layout in zip(pages, cards, maps, strict=True):
        baseline = {
            slot: (rng.choice(("L", "L", "P", "*")), rng.randint(1, 3))
            for slot in _SLOTS
        }
        # The catalog and survey independently record each pocket's constraints.
        pockets, surveyed = baseline.copy(), baseline.copy()
        for observation in (pockets, surveyed):
            for slot in rng.sample(_SLOTS, rng.randint(0, 2)):
                observation[slot] = (rng.choice(("L", "P", "*")), rng.randint(1, 3))
        profile = (rng.randint(1, 2), rng.choice(("P", "L")), rng.randint(1, 3))
        yield f"P{page}", (f"C{card}", f"M{layout}", profile, pockets, surveyed)


_SPREADS = dict(_records())
_LOADS = {row[0]: row[2] for row in _SPREADS.values()}
_MAPS = {row[1]: (row[3], row[4]) for row in _SPREADS.values()}


def _brief(spread):
    load, layout, *_ = _SPREADS[spread]
    return {"load": load, "map": layout}


def _load(load):
    pano, face, units = _LOADS[load]
    return {"cards": f"panorama: L{pano} per pocket; single: {face}{units}"}


def _map(layout):
    return {
        "pockets": ", ".join(
            f"{slot} {face}{units}" for slot, (face, units) in _MAPS[layout][0].items()
        )
    }


def _fits(pockets, slot, face, units):
    allowed, capacity = pockets[slot]
    return allowed in (face, "*") and units <= capacity


def _options(pockets, profile):
    pano, face, units = profile
    return [
        f"{a}+{b}/{single}"
        for a, b in _PAIRS
        if _fits(pockets, a, "L", pano) and _fits(pockets, b, "L", pano)
        for single in _SLOTS
        if single not in (a, b) and _fits(pockets, single, face, units)
    ]


def _solve(layout, load):
    choices = _options(_MAPS[layout][0], _LOADS[load])
    if not choices:
        finding = "no assignment fits"
    else:
        grouped = {}
        for choice in choices:
            pair, single = choice.split("/")
            grouped.setdefault(pair, []).append(single)
        options = "; ".join(
            f"{pair}: {','.join(singles)}" for pair, singles in grouped.items()
        )
        finding = (
            f"unique: {options}"
            if len(choices) == 1
            else f"{len(choices)} tied choices, none selected — {options}"
        )
    return {"finding": finding}


def _audit(layout, load, assignment):
    listed, surveyed = _MAPS[layout]
    profile = _LOADS[load]
    return {
        "map": "fits" if assignment in _options(listed, profile) else "fails",
        "survey": "fits" if assignment in _options(surveyed, profile) else "fails",
    }


def _cases(rng, count):
    for spread in rng.sample(tuple(_SPREADS), count):
        load, layout, profile, pockets, surveyed = _SPREADS[spread]
        listed = _options(pockets, profile)
        observed = _options(surveyed, profile)
        differences = sorted(set(listed).symmetric_difference(observed))
        malformed_fit = ("L3+R1/L1", "L1+L3/R2", "L1+L2/L1")
        proposals = rng.choice(
            [pool for pool in (listed, observed, differences, malformed_fit) if pool]
        )
        yield {
            "spread": spread,
            "layout": layout,
            "load": load,
            "assignment": rng.choice(proposals),
        }


SPREAD = Parameter(("spread", "spread_ref"))
LAYOUT = Parameter(("layout", "pocket_map"))
LOAD = Parameter(("load", "card_set"))
BRIEF = Call("brief", spread="{spread}", save_as="brief")
SIMULATIONS = {
    "brief": (direct_case, _brief),
    "load": (direct_case, _load),
    "map": (direct_case, _map),
    "solve": (direct_case, _solve),
    "audit": (direct_case, _audit),
}
SCHEMA = Schema(
    id="postcard_collection_album_spread_orientation_constraints",
    offer_all_tools=True,
    tools=(
        Tool(
            "brief",
            ("spread_brief", "read_spread_refs"),
            (
                "Find the spread's map and card set IDs.",
                "Look up planning references for a virtual spread.",
            ),
            (SPREAD,),
        ),
        Tool(
            "load",
            ("card_fit_profile", "read_display_load"),
            (
                "Read orientation and load per card pocket.",
                "List the card set's fit requirements.",
            ),
            (LOAD,),
        ),
        Tool(
            "map",
            ("read_pocket_map", "spread_pocket_limits"),
            (
                "Read allowed faces and capacities from a map.",
                "List pocket constraints; * permits either face.",
            ),
            (LAYOUT,),
        ),
        Tool(
            "solve",
            ("solve_virtual_spread", "preview_pocket_fit"),
            (
                "Enumerate equal-fit assignments; panorama needs adjacent pockets on one leaf.",
                "Solve virtual fit with no rotation and same-leaf panorama adjacency.",
            ),
            (LAYOUT, LOAD),
        ),
        Tool(
            "audit",
            ("audit_pocket_proposal", "verify_spread_fit"),
            (
                "Check one A+B/C placement against map and independent survey.",
                "Compare catalog and survey fit for a proposed panorama pair/single.",
            ),
            (LAYOUT, LOAD, Parameter(("assignment", "proposed_slots"))),
        ),
    ),
    tasks=(
        Task(
            "brief_only",
            (
                (
                    User(
                        (
                            "For {spread}, just locate the map and card-set references. I'm not ready to assign pockets.",
                            "Which planning records belong to {spread}? No layout suggestions yet.",
                            "Pull the planning references for {spread}; leave placement undecided.",
                        )
                    ),
                    BRIEF,
                    Assistant(
                        (
                            "Pocket map: {brief.map}; card set: {brief.load}. No assignment attempted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "card_fit_only",
            (
                (
                    User(
                        (
                            "What orientations and load does card set {load} require?",
                            "Read the pocket fit requirements for {load}, not the spread map.",
                            "For card set {load}, what's required for the panorama and the single?",
                        )
                    ),
                    Call("load", load="{load}"),
                    Assistant(("{result.cards}. L is landscape; P is portrait.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pocket_map_only",
            (
                (
                    User(
                        (
                            "List the orientations and capacities on pocket map {layout}.",
                            "Read the documented pockets in {layout}; don't fit any cards yet.",
                            "What do the pockets on map {layout} allow?",
                        )
                    ),
                    Call("map", layout="{layout}"),
                    Assistant(
                        (
                            "Pocket limits: {result.pockets}. An asterisk allows either orientation.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "solve_or_report_tie",
            (
                (
                    User(
                        (
                            "List all virtual fits for {spread}. Panorama halves go side by side on one leaf; don't rotate cards or break ties.",
                            "Preview every valid fit for {spread} using its map and card set. Keep the panorama together or report no fit.",
                            "Solve the pocket layout for {spread} without moving anything. List all same-leaf fits and leave ties open.",
                        )
                    ),
                    BRIEF,
                    Call("solve", layout="{brief.map}", load="{brief.load}"),
                    Assistant(
                        (
                            "Virtual fit: {result.finding}. Each panorama pair is followed by its possible single-card pockets.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_proposed_fit",
            (
                (
                    User(
                        (
                            "For {spread}, check proposed fit {assignment} against the map and independent survey.",
                            "Does {assignment} fit on {spread} in both the pocket map and the survey?",
                            "Cross-check {spread} placement {assignment} using the catalog and survey. Don't move anything.",
                        )
                    ),
                    BRIEF,
                    Call(
                        "audit",
                        layout="{brief.map}",
                        load="{brief.load}",
                        assignment="{assignment}",
                    ),
                    Assistant(
                        (
                            "For {assignment}, the pocket map says {result.map}; the separate survey says {result.survey}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
