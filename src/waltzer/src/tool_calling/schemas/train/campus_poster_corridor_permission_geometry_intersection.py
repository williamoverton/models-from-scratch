"""Calculate footprints in a fictional clerk's rectangular grid."""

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


def _clip(left, right):
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _area(box):
    return 0 if box is None else (box[2] - box[0]) * (box[3] - box[1])


def _records():
    rng = Random(441211)
    for ref in rng.sample(range(1000, 9900), 384):
        x, y = rng.randint(-8, 8), rng.randint(-8, 8)
        w, h = rng.randint(4, 12), rng.randint(4, 10)
        corridor = (x, y, x + w, y + h)
        a, b = x + rng.randint(-3, w + 1), y + rng.randint(-3, h + 1)
        grant = (a, b, a + rng.randint(2, 10), b + rng.randint(2, 9))
        c, d = a + rng.randint(-3, 5), b + rng.randint(-3, 5)
        reserve = (c, d, c + rng.randint(2, 7), d + rng.randint(2, 6))
        # A second clerk has a separately entered grant edge; not all copies agree.
        copy = (
            *grant[:2],
            max(a + 1, grant[2] + rng.choice((0, 0, 0, -2, 2))),
            grant[3],
        )
        yield f"{ref}", (corridor, grant, reserve, copy)


RECORDS = dict(_records())


def bounds(sheet):
    corridor, grant, reserve, _ = RECORDS[sheet]
    return {"corridor": corridor, "grant": grant, "reserve": reserve}


def intersection(sheet):
    corridor, grant, _, _ = RECORDS[sheet]
    box = _clip(corridor, grant)
    return {"clip": str(box) if box else "none", "area": _area(box)}


def exclusion(sheet):
    corridor, grant, reserve, _ = RECORDS[sheet]
    box = _clip(corridor, grant)
    masked = _clip(box, reserve) if box else None
    return {
        "masked": str(masked) if masked else "none",
        "excluded": _area(masked),
        "net": _area(box) - _area(masked),
    }


def verify(sheet, live_clip):
    corridor, _, _, copy = RECORDS[sheet]
    box = _clip(corridor, copy)
    copied = str(box) if box else "none"
    return {
        "copy_clip": copied,
        "finding": "match" if copied == live_clip else "mismatch",
    }


def preview(sheet, net_area):
    net = exclusion(sheet)["net"]
    return (
        {"draft": f"{sheet}: net {net} sq units"}
        if net_area == str(net)
        else {"draft": "withheld: stale total"}
    )


def cases(rng, count):
    for sheet in rng.choices(tuple(RECORDS), k=count):
        yield {"sheet": sheet}


SHEET = Parameter(("sheet", "grid_ref"))
EXCLUSION = Call("exclusion", sheet="{sheet}")
SCHEMA = Schema(
    id="campus_poster_corridor_permission_geometry_intersection",
    offer_all_tools=True,
    tools=(
        Tool(
            "bounds",
            ("sheet_bounds", "read_grid"),
            (
                "Read corridor, grant and reserve boxes.",
                "Fetch three source rectangles (x0,y0,x1,y1).",
            ),
            (SHEET,),
        ),
        Tool(
            "intersection",
            ("clip_grant", "grant_overlap"),
            (
                "Find corridor/grant intersection and area.",
                "Clip the grant to the corridor rectangle.",
            ),
            (SHEET,),
        ),
        Tool(
            "exclusion",
            ("mask_reserve", "net_footprint"),
            (
                "Subtract reserve only inside the clipped grant.",
                "Find excluded and remaining square units.",
            ),
            (SHEET,),
        ),
        Tool(
            "verify",
            ("compare_copy", "audit_grant_clip"),
            (
                "Compare a live clip against the second clerk's copy.",
                "Check live intersection bounds against copied grant.",
            ),
            (SHEET, Parameter(("live_clip", "primary_box"))),
        ),
        Tool(
            "preview",
            ("preview_area_note", "draft_footprint_note"),
            (
                "Preview a note from a computed net area; no filing.",
                "Render an unfiled net-area draft.",
            ),
            (SHEET, Parameter(("net_area", "usable_total"))),
        ),
    ),
    tasks=(
        Task(
            "gross",
            (
                (
                    User(
                        (
                            "For grid sheet {sheet}, where do the grant and corridor intersect, and how many square units is that?",
                            "Clip the grant on {sheet} to the corridor. Ignore the reserve for this figure.",
                            "Give me the gross overlap box and area on sheet {sheet} before exclusions.",
                        )
                    ),
                    Call("intersection", sheet="{sheet}"),
                    Assistant(
                        (
                            "Intersection: {result.clip}; {result.area} square units before exclusions.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "after_reserve",
            (
                (
                    User(
                        (
                            "On sheet {sheet}, how much of the grant inside the corridor does the reserve actually take out? What's left?",
                            "Deduct the reserve from the clipped grant on {sheet}. Give lost and remaining area.",
                            "For {sheet}, show the reserve footprint inside the overlap and the net area.",
                        )
                    ),
                    EXCLUSION,
                    Assistant(
                        (
                            "Excluded box: {result.masked}; excluded area {result.excluded}, net {result.net} square units.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "copy_check",
            (
                (
                    User(
                        (
                            "Check whether the two clerks get the same clipped grant on sheet {sheet}.",
                            "Compare the live grant intersection for {sheet} with the independently entered copy.",
                            "Does the copy of {sheet} agree with the primary on the overlap bounds?",
                        )
                    ),
                    Call("intersection", save_as="live", sheet="{sheet}"),
                    Call("verify", sheet="{sheet}", live_clip="{live.clip}"),
                    Assistant(
                        (
                            "{result.finding}: primary {live.clip}; copy {result.copy_clip}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "draft",
            (
                (
                    User(
                        (
                            "For {sheet}, calculate the net area and show me an unfiled clerk note with that figure.",
                            "I want a preview note for sheet {sheet} after the reserve deduction, not a filed note.",
                            "Calculate what's left on {sheet} and draft the net-area entry; leave the ledger alone.",
                        )
                    ),
                    EXCLUSION,
                    Call(
                        "preview",
                        save_as="note",
                        sheet="{sheet}",
                        net_area="{result.net}",
                    ),
                    Assistant(("Unfiled preview: {note.draft}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "raw_without_signoff",
            (
                (
                    User(
                        (
                            "Open the original rectangles for {sheet}. Leave the clerk record alone; no signoff yet.",
                            "I might file a note later. For now just read the three boxes on {sheet}.",
                            "Pull up the raw boxes on sheet {sheet}; don't enter a corrected footprint while approval is pending.",
                        )
                    ),
                    Call("bounds", sheet="{sheet}"),
                    Assistant(
                        (
                            "Corridor {result.corridor}; grant {result.grant}; reserve {result.reserve}. Nothing filed.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "bounds": (direct_case, bounds),
    "intersection": (direct_case, intersection),
    "exclusion": (direct_case, exclusion),
    "verify": (direct_case, verify),
    "preview": (direct_case, preview),
}
