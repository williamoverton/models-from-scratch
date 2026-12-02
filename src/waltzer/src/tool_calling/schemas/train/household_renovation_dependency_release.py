"""Release small renovation-board tasks only on corroborated prerequisite completion."""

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


NODES = ("A", "B")
BOTH_REQUIRED = (
    (("A", "B"), ("B", "target")),
    (("A", "target"), ("B", "target")),
)
SINGLE_REQUIRED = tuple(((node, "target"),) for node in NODES)
OUTCOMES = ("ready", "pending", "conflict", "missing")


PLANS = (
    ("measure the drawer", "mark the paper pattern", "lay out drawer liners"),
    ("sort shelf labels", "check the shelf list", "place shelf labels"),
    ("count storage bins", "draft bin labels", "label the storage bins"),
    ("sort fabric samples", "clear the display table", "arrange the sample display"),
    ("measure the cubbies", "mark the divider templates", "lay out the dividers"),
    ("gather felt pads", "sort the loose baskets", "stage the basket inserts"),
)


def _fixtures(rng):
    # Pair each set of marks with boards that include and exclude the affected node.
    for issue in OUTCOMES[1:]:
        for case in range(180):
            index = case % len(NODES)
            node = NODES[index]
            plan = rng.choice(PLANS)
            crew = dict.fromkeys(NODES, "done")
            walk = crew.copy()
            if issue == "pending":
                crew[node] = walk[node] = "still open"
            elif issue == "conflict":
                rng.choice((crew, walk))[node] = "still open"
            else:
                walk[node] = "not checked"
            includes_node = (*BOTH_REQUIRED, SINGLE_REQUIRED[index])
            yield (
                plan,
                includes_node[(case // len(NODES)) % len(includes_node)],
                crew,
                walk,
            )
            yield plan, SINGLE_REQUIRED[1 - index], crew, walk

    done = dict.fromkeys(NODES, "done")
    for _ in range(200):
        yield (
            rng.choice(PLANS),
            rng.choice((*BOTH_REQUIRED, *SINGLE_REQUIRED)),
            done,
            done,
        )


def _projects():
    rng = Random(72722)
    fixtures = list(_fixtures(rng))
    ids, entries, checks = (
        rng.sample(range(1000, 10000), len(fixtures)) for _ in range(3)
    )
    for (plan, edges, crew, walk), number, entry, check in zip(
        fixtures, ids, entries, checks, strict=True
    ):
        slot = f"day {rng.randrange(2, 20)}, {rng.choice(('morning', 'afternoon'))}"
        yield f"D{number}", (plan, edges, slot, crew, walk, f"E{entry}", f"W{check}")


PROJECTS = dict(_projects())


def _graph(project):
    (first, second, target), edges, *_ = PROJECTS[project]
    return {
        "A": first,
        "B": second,
        "target": target,
        "edges": ", ".join(f"{source} → {dependent}" for source, dependent in edges),
    }


def _planned(project):
    return {"target_slot": PROJECTS[project][2], "kind": "planned only"}


def _work_log(project):
    _, _, _, crew, _, entry, _ = PROJECTS[project]
    return {**crew, "entry": entry}


def _walkthrough(project):
    _, _, _, _, walk, _, check = PROJECTS[project]
    return {**walk, "check": check}


def _release(project, entry, check):
    _, edges, _, crew, walk, crew_ref, walk_ref = PROJECTS[project]
    if entry != crew_ref or check != walk_ref or _outcome(edges, crew, walk) != "ready":
        return {"status": "held"}
    return {"status": "released"}


def _prerequisites(edges):
    required = {"target"}
    frontier = ["target"]
    while frontier:
        node = frontier.pop()
        for source, dependent in edges:
            if dependent == node and source not in required:
                required.add(source)
                frontier.append(source)
    required.remove("target")
    return required


def _outcome(edges, crew, walk):
    required = _prerequisites(edges)
    if any(walk[node] == "not checked" for node in required):
        return "missing"
    if any(crew[node] != walk[node] for node in required):
        return "conflict"
    return "ready" if all(crew[node] == "done" for node in required) else "pending"


def _cases(rng, count, *, outcome=None):
    pool = [
        project
        for project, (_, edges, _, crew, walk, _, _) in PROJECTS.items()
        if outcome is None or _outcome(edges, crew, walk) == outcome
    ]
    for project in rng.sample(pool, count):
        yield {"project": project}


PROJECT = Parameter(("project", "board_ref"))
ENTRY = Parameter(("entry", "crew_entry"))
CHECK = Parameter(("check", "walkthrough_ref"))
GRAPH = Call("graph", project="{project}", save_as="graph")
WORK = Call("work_log", project="{project}", save_as="crew")
WALK = Call("walkthrough", project="{project}", save_as="walk")
RELEASE = User(
    (
        "Release the target on {project} only if the crew entries and walkthrough confirm every prerequisite is done, including indirect ones.",
        "Can you unlock the next listed task in {project}? Only release it if the log and walkthrough both show all prerequisite work complete.",
        "For {project}, check the dependency graph before releasing the target. I need both the crew log and independent walkthrough to show every dependency done.",
    )
)


def _release_task(outcome):
    evidence = (RELEASE, GRAPH, WORK, WALK)
    if outcome == "ready":
        trace = (
            *evidence,
            Call(
                "release",
                project="{project}",
                entry="{crew.entry}",
                check="{walk.check}",
            ),
            Assistant(
                (
                    "The target to {graph.target} was {result.status}; both sources confirm its prerequisites are done.",
                )
            ),
        )
    else:
        reason = {
            "pending": "Both records show a prerequisite is still open.",
            "conflict": "The crew log and walkthrough disagree on a prerequisite.",
            "missing": "The walkthrough has not checked one prerequisite.",
        }[outcome]
        trace = (
            *evidence,
            Assistant(
                (
                    reason
                    + " A: crew {crew.A}, walkthrough {walk.A}; B: crew {crew.B}, walkthrough {walk.B}. No release.",
                )
            ),
        )
    return Task(f"release_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="household_renovation_dependency_release",
    offer_all_tools=True,
    tools=(
        Tool(
            "graph",
            ("read_task_dependencies", "get_renovation_graph"),
            (
                "Read the target and its prerequisite edges.",
                "Get dependency links for the next board task.",
            ),
            (PROJECT,),
        ),
        Tool(
            "planned",
            ("read_target_schedule", "lookup_planned_slot"),
            (
                "Read the planned target slot, not completion.",
                "Get the target's tentative place on the calendar.",
            ),
            (PROJECT,),
        ),
        Tool(
            "work_log",
            ("read_prerequisite_work_log", "fetch_crew_marks"),
            (
                "Read the crew's completion marks for the board.",
                "Get crew status for board nodes A and B.",
            ),
            (PROJECT,),
        ),
        Tool(
            "walkthrough",
            ("read_prerequisite_walkthrough", "fetch_walk_observations"),
            (
                "Read the independent walkthrough marks for the board.",
                "Get walkthrough observations for nodes A and B.",
            ),
            (PROJECT,),
        ),
        Tool(
            "release",
            ("release_board_target", "unlock_renovation_task"),
            (
                "Release the target using crew and walkthrough refs confirming all prerequisites.",
                "Unlock the target only once both records confirm every dependency is done.",
            ),
            (PROJECT, ENTRY, CHECK),
        ),
    ),
    tasks=(
        *(_release_task(outcome) for outcome in OUTCOMES),
        Task(
            "plan_only",
            (
                (
                    User(
                        (
                            "What calendar slot is penciled in for the target in {project}? Don't change the board.",
                            "Show the planned slot in {project}, not the crew's progress.",
                            "When is the target on {project} tentatively scheduled? I'm not asking to release it.",
                        )
                    ),
                    Call("planned", project="{project}"),
                    Assistant(
                        (
                            "The target is penciled in for {result.target_slot}; that's a plan, not completion evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dependency_map",
            (
                (
                    User(
                        (
                            "Which jobs depend on which in {project}? I only need the prerequisite map.",
                            "Show me the links leading to the target in {project}; leave its release status alone.",
                            "What work needs to happen before the target in {project}? Give me the work names and dependency links.",
                        )
                    ),
                    GRAPH,
                    Assistant(
                        (
                            "A: {graph.A}. B: {graph.B}. Target: {graph.target}. Dependencies: {graph.edges}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspection_only",
            (
                (
                    User(
                        (
                            "What did the independent walkthrough mark for A and B on {project}? Don't release anything.",
                            "Read back the walkthrough status for {project}'s board nodes, not the crew entries.",
                            "I just need the outside check on nodes A and B in {project} and its reference.",
                        )
                    ),
                    WALK,
                    Assistant(
                        ("Walkthrough {walk.check}: A is {walk.A}; B is {walk.B}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "graph": (direct_case, _graph),
    "planned": (direct_case, _planned),
    "work_log": (direct_case, _work_log),
    "walkthrough": (direct_case, _walkthrough),
    "release": (direct_case, _release),
}
