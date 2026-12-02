"""Top up only verified edges, using existing offsets rather than adding the full allowance."""

from functools import partial
from itertools import product
import random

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


_STATES = ("top_up", "already", "unknown", "unmeasured", "over")


def _records():
    rng = random.Random(225)
    grid = list(product(range(6, 24), range(4, 24), _STATES))
    refs = rng.sample(range(10000, 99999), 3 * len(grid))
    for i, (join, bind, state) in enumerate(grid):
        panel, scan, spec = (str(n) for n in refs[3 * i : 3 * i + 3])
        a, b, c = rng.sample(list("ABCDEFGHJKLMNPQRSTVWXYZ"), 3)
        roles = {a: "join", b: "bind", c: "fold"}
        targets = {"join": join, "bind": bind, "fold": 0}
        existing = {a: join, b: bind, c: 0}
        if state != "already":
            for edge in rng.choice(((a,), (b,), (a, b))):
                existing[edge] -= rng.randint(1, existing[edge])
        if state == "unknown":
            roles[rng.choice((a, b, c))] = "?"
        elif state == "unmeasured":
            del existing[rng.choice((a, b, c))]
        elif state == "over":
            edge = rng.choice((a, b, c))
            existing[edge] = targets[roles[edge]] + rng.randrange(1, 4)
        keys = list(roles)
        rng.shuffle(keys)
        roles = {edge: roles[edge] for edge in keys}
        rng.shuffle(keys)
        existing = {edge: existing[edge] for edge in keys if edge in existing}
        yield panel, (scan, spec, roles, existing, targets)


_PANELS = dict(_records())
_SCANS = {row[0]: row[3] for row in _PANELS.values()}
_SPECS = {row[1]: row[4] for row in _PANELS.values()}


def _edge_list(values):
    return " ".join(f"{edge}={value}" for edge, value in values.items())


def _roles(panel):
    scan, spec, roles, _, _ = _PANELS[panel]
    return {"scan": scan, "spec": spec, "edge_roles": _edge_list(roles)}


def _existing(scan):
    return {"existing_mm": _edge_list(_SCANS[scan])}


def _targets(spec):
    return _SPECS[spec]


def _changes(row):
    _, _, roles, existing, targets = row
    if "?" in roles.values():
        return "unknown", ""
    if roles.keys() != existing.keys():
        return "unmeasured", ""
    delta = {
        edge: targets[role] - existing[edge] for edge, role in sorted(roles.items())
    }
    if min(delta.values()) < 0:
        return "over", ""
    additions = " ".join(f"{edge}=+{extra}" for edge, extra in delta.items() if extra)
    return ("top_up" if additions else "already"), additions


def _preview(panel, add_mm):
    if _changes(_PANELS[panel]) != ("top_up", add_mm):
        return {"status": "ineligible"}
    return {"status": "preview ready; nothing changed"}


def _apply(panel, add_mm):
    if _changes(_PANELS[panel]) != ("top_up", add_mm):
        return {"status": "ineligible"}
    return {"status": "allowance additions applied to this panel"}


_BLOCKED = ("already", "unknown", "unmeasured", "over")


def _reason(state, row):
    _, _, roles, existing, targets = row
    if state == "already":
        return "Every edge already has its target allowance."
    if state == "unknown":
        edge = next(edge for edge, role in roles.items() if role == "?")
        return f"Edge {edge} has an unknown role. Please identify it before changing any allowances."
    if state == "unmeasured":
        edge = next(edge for edge in roles if edge not in existing)
        return f"Edge {edge} has no matching measurement. It can't be assumed to have zero allowance."
    if state == "over":
        edge = next(
            edge for edge, role in roles.items() if existing[edge] > targets[role]
        )
        return f"Edge {edge} is already over target and would need trimming."
    return ""


def _cases(rng, count, *, states=None, distinct=None):
    pool = []
    seen = set()
    for panel, row in _PANELS.items():
        state, adds = _changes(row)
        if states is not None and state not in states:
            continue
        if distinct == "scan":
            signature = tuple(sorted(row[3].values()))
        elif distinct == "spec":
            signature = tuple(row[4].values())
        else:
            signature = panel
        if signature not in seen:
            seen.add(signature)
            pool.append((panel, row, state, adds))
    for panel, row, state, adds in rng.sample(pool, count):
        yield {
            "panel": panel,
            "scan": row[0],
            "spec": row[1],
            "add": adds,
            "reason": _reason(state, row),
        }


PANEL = Parameter(("panel", "pattern_piece"))
SCAN = Parameter(("scan", "cut_scan"))
SPEC = Parameter(("spec", "allowance_spec"))
ADD = Parameter(("add_mm", "edge_top_ups"))
ORDER = " List positive additions as edge=+mm in edge order."
PREVIEW = User(
    (
        "Preview exact allowance top-ups for panel {panel} if every edge can reach its target. No trimming or applying."
        + ORDER,
        "For panel {panel}, show the missing allowance only when all edges check out. Don't trim or change anything."
        + ORDER,
        "Can I get a read-only allowance preview for {panel}? Stop if any edge can't reach its target by addition alone."
        + ORDER,
    )
)
APPLY = User(
    (
        "Top up panel {panel} to its allowance spec if every edge can reach target without trimming."
        + ORDER,
        "Apply the missing allowances on {panel}, but only when all edges are verified and no trimming is needed."
        + ORDER,
        "Please bring panel {panel} to spec by adding what's missing. Don't proceed if any edge would need trimming or can't be verified."
        + ORDER,
    )
)
DESIGN = Call("roles", panel="{panel}", save_as="design")
SCAN_EDGES = Call("existing", scan="{design.scan}", save_as="edge_scan")
POLICY = Call("targets", spec="{design.spec}", save_as="specification")


def _trace(prompt, action=None):
    if action is None:
        return (
            prompt,
            DESIGN,
            SCAN_EDGES,
            POLICY,
            Assistant(("{reason} No preview or changes.",)),
        )
    result = (
        "Preview additions in mm: {add}. Nothing was applied."
        if action == "preview"
        else "Added only {add} mm on panel {panel}; other edges are unchanged."
    )
    return (
        prompt,
        DESIGN,
        SCAN_EDGES,
        POLICY,
        Call(action, panel="{panel}", add_mm="{add}"),
        Assistant((result,)),
    )


SIMULATIONS = {
    "roles": (direct_case, _roles),
    "existing": (direct_case, _existing),
    "targets": (direct_case, _targets),
    "preview": (direct_case, _preview),
    "apply": (direct_case, _apply),
}
SCHEMA = Schema(
    id="garment_pattern_seam_allowance_propagation",
    tools=(
        Tool(
            "roles",
            ("read_edge_roles", "panel_edge_map"),
            (
                "Read join/bind stitching or fold roles, plus scan and spec references.",
                "Get per-edge design roles (? unknown) and linked records.",
            ),
            (PANEL,),
        ),
        Tool(
            "existing",
            ("read_cut_offsets", "existing_allowances"),
            (
                "Read independently measured offsets in mm by edge.",
                "Look up already-cut allowance from the edge scan.",
            ),
            (SCAN,),
        ),
        Tool(
            "targets",
            ("read_allowance_spec", "role_allowance_targets"),
            (
                "Look up target mm by edge role.",
                "Read the specified join, bind, and fold allowances.",
            ),
            (SPEC,),
        ),
        Tool(
            "preview",
            ("preview_edge_additions", "stage_allowance_topups"),
            (
                "Preview space-separated edge=+mm top-ups without applying.",
                "Show proposed edge=+mm additions without modifying the panel.",
            ),
            (PANEL, ADD),
        ),
        Tool(
            "apply",
            ("apply_edge_additions", "top_up_allowances"),
            (
                "Add space-separated edge=+mm deltas to one panel.",
                "Apply only the specified positive edge=+mm additions.",
            ),
            (PANEL, ADD),
        ),
    ),
    tasks=(
        Task(
            "preview_top_up",
            (_trace(PREVIEW, "preview"),),
            partial(_cases, states=("top_up",)),
        ),
        *(
            Task(
                f"preview_{state}", (_trace(PREVIEW),), partial(_cases, states=(state,))
            )
            for state in _BLOCKED
        ),
        Task(
            "apply_top_up",
            (_trace(APPLY, "apply"),),
            partial(_cases, states=("top_up",)),
        ),
        Task("apply_blocked", (_trace(APPLY),), partial(_cases, states=_BLOCKED)),
        Task(
            "inspect_existing",
            (
                (
                    User(
                        (
                            "Read what's already cut in scan {scan}. No pattern piece is selected for changes.",
                            "Check scan {scan} for current allowances; I don't want a preview or an edit.",
                            "I need the measured edge offsets from scan {scan}, not the nominal targets.",
                        )
                    ),
                    Call("existing", scan="{scan}"),
                    Assistant(("Existing edge offsets (mm): {result.existing_mm}.",)),
                ),
            ),
            partial(_cases, distinct="scan"),
        ),
        Task(
            "inspect_targets",
            (
                (
                    User(
                        (
                            "What allowance should each edge role have under spec {spec}? No panel is selected.",
                            "Read the nominal join, bind, and fold amounts for {spec}; don't adjust a pattern.",
                            "Just show me the allowance targets from {spec}, not cut measurements.",
                        )
                    ),
                    Call("targets", spec="{spec}"),
                    Assistant(
                        (
                            "Targets: join {result.join}, bind {result.bind}, fold {result.fold} mm.",
                        )
                    ),
                ),
            ),
            partial(_cases, distinct="spec"),
        ),
    ),
    offer_all_tools=True,
)
