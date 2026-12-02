"""Follow typed dependency links without crossing a completed round."""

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
    rng = Random(19042)
    changes, graphs, run_sheets = {}, {}, {}
    for case, graph_id, sheet_id in zip(
        *(rng.sample(range(10000, 99999), 1800) for _ in range(3)), strict=True
    ):
        change, graph, sheet = f"CH{case}", f"DG{graph_id}", f"RS{sheet_id}"
        root, first, second, third, frozen, side = rng.sample(
            tuple("ABCDEFGHJKLMNPQRSTUVWXYZ"), 6
        )
        kind = rng.choice(("layout", "timing"))
        other = "timing" if kind == "layout" else "layout"
        shape = rng.choice(("chain", "fork", "diamond", "cycle"))
        edges = [
            (root, first, kind),
            (root, frozen, kind),
            (frozen, side, kind),
            (first, side, other),
        ]
        if shape == "chain":
            edges += [(first, second, kind), (second, third, kind)]
        elif shape == "fork":
            edges += [(root, second, kind), (first, third, other)]
        elif shape == "diamond":
            edges += [(root, second, kind), (first, third, kind), (second, third, kind)]
        else:
            edges += [
                (first, second, kind),
                (second, first, kind),
                (second, third, other),
            ]
        dates = {record: "future" for record in (first, second, third, side)}
        dates[frozen] = "completed"
        if shape != "fork" and rng.randrange(3) == 0:
            dates[second] = "completed"
        rng.shuffle(edges)
        mode = rng.choice(("agree", "agree", "conflict", "incomplete", "empty"))
        if mode == "empty":
            dates[first] = dates[second] = "completed"
        observed = edges.copy()
        observation_dates = dates.copy()
        if mode == "conflict":
            observed.remove((root, first, kind))
        elif mode == "agree" and rng.randrange(2):
            observed.append((root, side, other))
        changes[change] = {"graph": graph, "sheet": sheet, "root": root, "kind": kind}
        graphs[graph] = (dates, edges)
        run_sheets[sheet] = (
            None if mode == "incomplete" else (observation_dates, observed)
        )
    return changes, graphs, run_sheets


_CHANGES, _GRAPHS, _SHEETS = _fixtures()


def _change(change):
    return _CHANGES[change]


def _links(graph):
    states, edges = _GRAPHS[graph]
    return {
        "edges": ", ".join(f"{a}>{b} {kind}" for a, b, kind in edges),
        "completed": ", ".join(
            sorted(record for record in states if states[record] == "completed")
        ),
    }


def _reachable(observation, root, kind):
    states, edges = observation
    pending, visited = [root], {root}
    while pending:
        record = pending.pop()
        for predecessor, successor, edge_kind in edges:
            if (
                predecessor == record
                and edge_kind == kind
                and successor not in visited
                and states[successor] == "future"
            ):
                visited.add(successor)
                pending.append(successor)
    return ", ".join(sorted(visited - {root})) or "none"


def _frontier(graph, root, kind):
    return {"records": _reachable(_GRAPHS[graph], root, kind)}


def _desk(sheet, root, kind):
    observation = _SHEETS[sheet]
    if observation is None:
        return {"status": "incomplete"}
    return {"status": "complete", "records": _reachable(observation, root, kind)}


def _queue(change, records):
    scope = _change(change)
    primary = _frontier(scope["graph"], scope["root"], scope["kind"])
    desk = _desk(scope["sheet"], scope["root"], scope["kind"])
    verified = primary["records"]
    if verified == "none" or desk.get("records") != verified:
        return {"queued": "none"}
    submitted = sorted(record.strip() for record in records.split(","))
    if submitted != verified.split(", "):
        return {"queued": "none"}
    return {"queued": verified}


def _cases(rng, count, *, branch=None):
    pool = []
    for change, scope in _CHANGES.items():
        if branch is not None:
            main = _frontier(scope["graph"], scope["root"], scope["kind"])["records"]
            desk = _desk(scope["sheet"], scope["root"], scope["kind"])
            if desk["status"] == "incomplete":
                status = "incomplete"
            elif main != desk["records"]:
                status = "conflict"
            else:
                status = "empty" if main == "none" else "match"
            if status != branch:
                continue
        pool.append({"change": change, **scope})
    return rng.sample(pool, count)


CHANGE = Parameter(("change", "change_ref"))
GRAPH = Parameter(("graph", "dependency_map"))
SHEET = Parameter(("sheet", "desk_sheet"))
ROOT = Parameter(("root", "source_table"))
KIND = Parameter(("kind", "link_type"))
SCOPE = Call("change", change="{change}", save_as="scope")
FRONTIER = Call(
    "frontier",
    graph="{scope.graph}",
    root="{scope.root}",
    kind="{scope.kind}",
    save_as="frontier",
)
DESK = Call(
    "desk",
    sheet="{scope.sheet}",
    root="{scope.root}",
    kind="{scope.kind}",
    save_as="desk",
)
REBUILD = User(
    (
        "Queue the future changes for {change} only if the graph and a complete desk sheet give the same affected list.",
        "For {change}, use its recorded link type. Queue rebuilds only where a complete independent desk sheet confirms the entire graph list.",
        "Please queue rebuilds for {change}, but only if the schedule graph and complete desk run sheet agree exactly on affected future records.",
    )
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("change", _change),
        ("links", _links),
        ("frontier", _frontier),
        ("desk", _desk),
        ("queue", _queue),
    )
}

SCHEMA = Schema(
    id="jigsaw_marathon_table_change_dependency_frontier",
    offer_all_tools=True,
    tools=(
        Tool(
            "change",
            ("read_table_change", "get_change_scope"),
            (
                "Read the changed table, link type and schedule references.",
                "Find a table change’s scope and its two sources.",
            ),
            (CHANGE,),
        ),
        Tool(
            "links",
            ("list_schedule_links", "read_dependency_map"),
            (
                "Read raw directed schedule links and completed records.",
                "List graph edges with their types, without tracing effects.",
            ),
            (GRAPH,),
        ),
        Tool(
            "frontier",
            ("trace_future_dependencies", "find_affected_rounds"),
            (
                "Follow directed links of the requested type from a table, stopping at completed rounds.",
                "Return future records reached on links of one type without visiting completed records.",
            ),
            (GRAPH, ROOT, KIND),
        ),
        Tool(
            "desk",
            ("trace_desk_schedule", "read_independent_frontier"),
            (
                "Trace the same future-only frontier from the independent desk sheet; report incomplete sheets.",
                "Check affected future records against the desk run sheet, not the graph.",
            ),
            (SHEET, ROOT, KIND),
        ),
        Tool(
            "queue",
            ("queue_schedule_rebuild", "stage_affected_round_updates"),
            (
                "Queue only the verified comma-separated future record IDs.",
                "Stage rebuild work for a confirmed list, leaving completed rounds untouched.",
            ),
            (CHANGE, Parameter(("records", "affected_records"))),
        ),
    ),
    tasks=(
        Task(
            "scope",
            (
                (
                    User(
                        (
                            "Read the scope of {change}. Which link type changed?",
                            "For {change}, identify the changed table and dependency type.",
                            "Get the table and governing link for {change} without tracing anything.",
                        )
                    ),
                    SCOPE,
                    Assistant(("Table {scope.root}; {scope.kind} links.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "links",
            (
                (
                    User(
                        (
                            "Show the raw links and completed records in {graph}.",
                            "Can I see the directed edges and which rounds are closed in {graph}?",
                            "List the dependencies and completed rounds on {graph}; no impact calculation.",
                        )
                    ),
                    Call("links", graph="{graph}"),
                    Assistant(
                        ("Links: {result.edges}. Completed: {result.completed}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "direct_trace",
            (
                (
                    User(
                        (
                            "In {graph}, what future rounds depend on {root} through {kind} links?",
                            "Trace the {kind} links downstream from {root} in {graph}. Stop at completed rounds.",
                            "Give the affected future records for {root} in {graph}, following only {kind} links.",
                        )
                    ),
                    Call("frontier", graph="{graph}", root="{root}", kind="{kind}"),
                    Assistant(("Affected future records: {result.records}.",)),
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
                            "Report the future dependency impact of {change}, but do not queue work.",
                            "Preview future rounds affected by {change} from the graph only.",
                            "Which future schedule records does {change} reach under its recorded link type? Read only.",
                        )
                    ),
                    SCOPE,
                    FRONTIER,
                    Assistant(
                        (
                            "Affected future records: {frontier.records}. No rebuild queued.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verified_rebuild",
            (
                (
                    REBUILD,
                    SCOPE,
                    FRONTIER,
                    DESK,
                    Call("queue", change="{change}", records="{frontier.records}"),
                    Assistant(
                        (
                            "Queued rebuilds for {result.queued}. Completed rounds are unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="match"),
        ),
        Task(
            "conflicting_rebuild",
            (
                (
                    REBUILD,
                    SCOPE,
                    FRONTIER,
                    DESK,
                    Assistant(
                        (
                            "The graph gives {frontier.records}; the desk gives {desk.records}. Nothing queued.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="conflict"),
        ),
        Task(
            "unverified_rebuild",
            (
                (
                    REBUILD,
                    SCOPE,
                    FRONTIER,
                    DESK,
                    Assistant(
                        (
                            "The graph gives {frontier.records}, but the desk sheet is incomplete. Nothing queued.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="incomplete"),
        ),
        Task(
            "empty_rebuild",
            (
                (
                    REBUILD,
                    SCOPE,
                    FRONTIER,
                    DESK,
                    Assistant(
                        (
                            "Both sources show no affected future records. Nothing queued.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="empty"),
        ),
    ),
)
