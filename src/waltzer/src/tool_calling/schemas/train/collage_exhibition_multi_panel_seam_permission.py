"""Intersect closed seam regions without treating uncertain edges as permission."""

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


def _mounts():
    rng = Random(95046)
    for code in rng.sample(range(4096), 2048):
        start = rng.randrange(12, 70)
        end = start + rng.randrange(3, 12)
        core = (
            (start - rng.randrange(2, 5), end + rng.randrange(4)),
            (start, end + rng.randrange(1, 6)),
            (start - rng.randrange(4), end),
        )
        outer = (
            core[0],
            (start - rng.randrange(4), core[1][1]),
            (core[2][0], end + rng.randrange(4)),
        )
        sites = rng.sample([*range(start - 5, start), *range(end + 1, end + 6)], 3)
        if rng.random() < 0.76:
            sites.append(rng.choice((start, start, end, rng.randint(start, end))))
            if rng.random() < 0.5:
                sites.append(rng.randint(start, end))
        # The signed panel check sheets are maintained separately from the plan.
        checked = (
            core[0],
            (start + rng.choice((0, 0, 0, 1, 2)), core[1][1]),
            (core[2][0], end - rng.choice((0, 0, 0, 1))),
        )
        yield f"{code:03x}", (tuple(sorted(set(sites))), core, outer, checked)


MOUNTS = dict(_mounts())


def _in_all(x, bands):
    return max(lo for lo, _ in bands) <= x <= min(hi for _, hi in bands)


def _list(values):
    return ", ".join(map(str, values)) or "none"


def _cuts(mount):
    return {"cuts": _list(MOUNTS[mount][0])}


def _limits(mount):
    _, core, outer, _ = MOUNTS[mount]
    text = []
    for panel, (lo, hi), (p, q) in zip("ABC", core, outer):
        band = f"[{lo},{hi}]"
        text.append(
            f"{panel}: {band}" + (f", possibly [{p},{q}]" if (p, q) != (lo, hi) else "")
        )
    return {"regions": "; ".join(text)}


def _split(mount):
    sites, core, outer, _ = MOUNTS[mount]
    return (
        [x for x in sites if _in_all(x, core)],
        [x for x in sites if not _in_all(x, core) and _in_all(x, outer)],
        [x for x in sites if not _in_all(x, outer)],
    )


def _intersect(mount):
    sure, uncertain, outside = _split(mount)
    if not sure:
        return {
            "lowest": "none",
            "uncertain": _list(uncertain),
            "outside": _list(outside),
        }
    result = {
        "lowest": sure[0],
        "uncertain": _list(uncertain),
        "outside": _list(outside),
    }
    if sure[1:]:
        result["other_allowed"] = _list(sure[1:])
    return result


def _check(mount, x):
    if x == "none":
        return {"match": "no", "status": "blocked"}
    coordinate = int(x)
    _, _, _, checked = MOUNTS[mount]
    missing = [
        panel for panel, (lo, hi) in zip("ABC", checked) if not lo <= coordinate <= hi
    ]
    return (
        {"match": "no", "not_confirmed": _list(missing)}
        if missing
        else {"match": "yes"}
    )


def _guide(mount, x):
    lowest = _intersect(mount)["lowest"]
    if lowest == "none" or x != str(lowest) or _check(mount, x)["match"] != "yes":
        return {"status": "blocked"}
    return {"status": f"Digital split guide at {x} mm; no physical work"}


def _cases(rng, count):
    for mount in rng.sample(list(MOUNTS), count):
        yield {"mount": mount}


def _classified(status):
    def cases(rng, count):
        candidates = []
        for mount in MOUNTS:
            lowest = _intersect(mount)["lowest"]
            found = "none" if lowest == "none" else _check(mount, lowest)["match"]
            if found == status:
                candidates.append(mount)
        for mount in rng.sample(candidates, count):
            yield {"mount": mount}

    return cases


MOUNT = Parameter(("mount", "panel_set"))
X = Parameter(("x", "split_mm"))
FIT = Call("fit", mount="{mount}", save_as="fit")
CHECK = Call("check", mount="{mount}", x="{fit.lowest}", save_as="check")
GUIDE = User(
    (
        "For mount {mount}, take the lowest candidate split definitely permitted on every panel. Draw a digital guide only if the independent signed sheets confirm that point. No cutting.",
        "On {mount}, choose the smallest candidate mm mark inside all confirmed seam regions. If the separate panel check agrees, make a digital guide only; no physical work.",
        "Find the first (lowest mm) definitely allowed split for {mount}. Only preview a guide if the signed check sheets confirm that position on all panels; don't touch the mount.",
    )
)

SCHEMA = Schema(
    id="collage_exhibition_multi_panel_seam_permission",
    tools=(
        Tool(
            "cuts",
            ("read_split_marks", "seam_candidate_positions"),
            (
                "Read candidate split marks in mm on the common ruler.",
                "List candidate coordinates, without filtering by consent.",
            ),
            (MOUNT,),
        ),
        Tool(
            "limits",
            ("read_panel_seam_regions", "seam_consent_bands"),
            (
                "Read closed certain and possible intervals for every panel.",
                "Show documented permission windows, including uncertain extensions and inclusive edges.",
            ),
            (MOUNT,),
        ),
        Tool(
            "fit",
            ("intersect_split_permissions", "classify_seam_positions"),
            (
                "Classify candidate marks against all closed seam bands, giving the lowest definite one.",
                "Find the lowest certain candidate and distinguish possible-only and excluded marks.",
            ),
            (MOUNT,),
        ),
        Tool(
            "check",
            ("read_signed_split_check", "confirm_split_coordinate"),
            (
                "Check one coordinate against independent signed panel sheets.",
                "Report whether every panel’s separate check sheet confirms x.",
            ),
            (MOUNT, X),
        ),
        Tool(
            "guide",
            ("render_digital_split_guide", "preview_seam_position"),
            (
                "Draw a digital guide for the verified split; do not cut.",
                "Preview the confirmed position on-screen only.",
            ),
            (MOUNT, X),
        ),
    ),
    tasks=(
        Task(
            "marks",
            (
                (
                    User(
                        (
                            "Which split marks were proposed for {mount}? Don't filter them yet.",
                            "List the candidate mm positions for {mount} without checking consent.",
                            "Read just the proposed split coordinates on mount {mount}.",
                        )
                    ),
                    Call("cuts", mount="{mount}"),
                    Assistant(("Candidate marks in mm: {result.cuts}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "limits",
            (
                (
                    User(
                        (
                            "Read the allowed seam intervals on each panel of {mount}, including uncertain edges.",
                            "I need the documented ranges for {mount}, not the candidate marks. Include possible extensions.",
                            "What are the definite and possible seam bands for mount {mount}? No guide.",
                        )
                    ),
                    Call("limits", mount="{mount}"),
                    Assistant(("All endpoints inclusive, in mm: {result.regions}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lowest_on_paper",
            (
                (
                    User(
                        (
                            "For mount {mount}, give the lowest definitely allowed candidate and the uncertain and excluded marks. Paper check only.",
                            "Use every recorded panel band on {mount}: smallest sure split, possible-only candidates and excluded candidates, please. No digital guide.",
                            "Classify {mount}'s marks against all the filed inclusive intervals. Tell me the lowest definite mark, the uncertain marks and the ones outside.",
                        )
                    ),
                    FIT,
                    Assistant(
                        (
                            "In mm, lowest definite: {fit.lowest}; possible only: {fit.uncertain}; excluded: {fit.outside}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "draw_confirmed",
            (
                (
                    GUIDE,
                    FIT,
                    CHECK,
                    Call("guide", mount="{mount}", x="{fit.lowest}"),
                    Assistant(("{result.status}.",)),
                ),
            ),
            _classified("yes"),
        ),
        Task(
            "hold_disagreement",
            (
                (
                    GUIDE,
                    FIT,
                    CHECK,
                    Assistant(
                        (
                            "No guide. The plan permits {fit.lowest} mm, but the signed sheet does not confirm it for panel(s) {check.not_confirmed}.",
                        )
                    ),
                ),
            ),
            _classified("no"),
        ),
        Task(
            "hold_uncertain",
            (
                (
                    GUIDE,
                    FIT,
                    Assistant(
                        (
                            "No guide. No candidate is definitely allowed on every panel. Possible-only marks in mm: {fit.uncertain}.",
                        )
                    ),
                ),
            ),
            _classified("none"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "cuts": (direct_case, _cuts),
    "limits": (direct_case, _limits),
    "fit": (direct_case, _intersect),
    "check": (direct_case, _check),
    "guide": (direct_case, _guide),
}
