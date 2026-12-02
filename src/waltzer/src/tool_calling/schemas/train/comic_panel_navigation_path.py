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


RULES = ("left-to-right", "right-to-left")
FRAME_TAGS = (
    "inset",
    "overlap",
    "gutter break",
    "wide opener",
    "borderless inset",
    "full bleed",
)


def layout(page):
    rng = Random(f"panel layout:{page}")
    panels = [f"P{number}" for number in rng.sample(range(11, 100), rng.randint(5, 9))]
    lateral = {
        panel: rank for rank, panel in enumerate(rng.sample(panels, len(panels)))
    }
    links = {panel: set() for panel in panels}
    for index, panel in enumerate(panels[1:], 1):
        # Give every frame a route from the opener, without cycles.
        links[rng.choice(panels[max(0, index - 3) : index])].add(panel)
    links[panels[0]].update(panels[1:3])
    for index, panel in enumerate(panels):
        ahead = panels[index + 1 : index + 4]
        links[panel].update(rng.sample(ahead, rng.randint(0, min(2, len(ahead)))))
    graph = {
        panel: sorted(exits, key=lateral.__getitem__) for panel, exits in links.items()
    }
    return panels[0], graph


def convention(page):
    rng = Random(f"saved reading direction:{page}")
    return {"rule": rng.choice((*RULES, "unset"))}


def neighbors(page, panel):
    exits = layout(page)[1][panel]
    return ", ".join(exits) if exits else "none"


def walk(page, panel, rule):
    graph = layout(page)[1]
    priority = RULES.index(rule)
    path = [panel]
    while successors := graph[path[-1]]:
        path.append(successors[0 if priority == 0 else -1])
    return {"first": path[1] if len(path) > 1 else "none", "path": " → ".join(path)}


def panel_tag(page, panel):
    graph = layout(page)[1]
    rng = Random(f"frame tags:{page}")
    tagged = rng.sample(tuple(graph), rng.choice((1, 2, 3)))
    tags = dict(zip(tagged, rng.sample(FRAME_TAGS, len(tagged))))
    return tags.get(panel, "standard frame")


def proof_hop(page, rule):
    entry, graph = layout(page)
    rng = Random(f"proof mark:{page}:{rule}")
    return {"first": rng.choice(graph[entry])}


def cases(rng, count, has_rule=None):
    for _ in range(count):
        while True:
            page = f"PG-{rng.randrange(1000000, 10000000)}"
            saved = convention(page)["rule"]
            if has_rule is None or has_rule == (saved != "unset"):
                break
        entry, graph = layout(page)
        rule = rng.choice(RULES)
        derived = walk(page, entry, rule)["first"]
        yield {
            "page": page,
            "entry": entry,
            "panel": rng.choice(tuple(graph)),
            "rule": rule,
            "consistent": "agree"
            if derived == proof_hop(page, rule)["first"]
            else "disagree",
        }


def resolved_cases(rng, count):
    return cases(rng, count, has_rule=True)


def undecided_cases(rng, count):
    return cases(rng, count, has_rule=False)


USE_PAGE_RULE = User(
    (
        "Trace one reading path from {entry} on {page} using its saved reading direction. Don't guess if there isn't one.",
        "Starting at {entry} on {page}, follow the page's own reading convention to an exit, if set.",
        "For {page}, give me the panel sequence from {entry} to an exit under its registered direction. Ask if it's not set.",
    )
)
READ_RULE = Call("convention", save_as="setting", page="{page}")

SCHEMA = Schema(
    id="comic_panel_navigation_path",
    tools=(
        Tool(
            "convention",
            ("page_reading_direction", "lookup_reading_rule"),
            (
                "Read the page's saved reading direction.",
                "Get the registered panel-order rule, which may be unset.",
            ),
            (Parameter(("page", "page_label")),),
        ),
        Tool(
            "neighbors",
            ("panel_successors", "list_adjacent_panels"),
            (
                "List immediate directed exits left to right.",
                "Read viable next panels without choosing a path.",
            ),
            (Parameter(("page", "page_label")), Parameter(("panel", "from_panel"))),
        ),
        Tool(
            "walk",
            ("trace_panel_path", "follow_reading_order"),
            (
                "Walk to an exit, preferring the first panel in reading direction.",
                "Trace directed panel hops using left-to-right or right-to-left priority.",
            ),
            (
                Parameter(("page", "page_label")),
                Parameter(("panel", "from_panel")),
                Parameter(("rule", "reading_direction")),
            ),
        ),
        Tool(
            "panel",
            ("panel_layout_tag", "describe_panel_frame"),
            (
                "Read a panel's layout tag without its caption.",
                "Look up whether a panel is an inset or another frame type.",
            ),
            (Parameter(("page", "page_label")), Parameter(("panel", "panel_id"))),
        ),
        Tool(
            "proof",
            ("proofreader_first_hop", "read_proof_mark"),
            (
                "Read a proofreader's marked first hop from a page entrance.",
                "Look up the annotated entrance successor for a direction.",
            ),
            (
                Parameter(("page", "page_label")),
                Parameter(("rule", "reading_direction")),
            ),
        ),
    ),
    tasks=(
        Task(
            "follow_saved_convention",
            (
                (
                    USE_PAGE_RULE,
                    READ_RULE,
                    Call("walk", page="{page}", panel="{entry}", rule="{setting.rule}"),
                    Assistant(("{setting.rule}: {result.path}.",)),
                ),
            ),
            resolved_cases,
        ),
        Task(
            "ask_for_missing_convention",
            (
                (
                    USE_PAGE_RULE,
                    READ_RULE,
                    Assistant(
                        (
                            "{page} has no saved direction. Should I trace from {entry} left-to-right or right-to-left?",
                        )
                    ),
                ),
            ),
            undecided_cases,
        ),
        Task(
            "list_hop_candidates",
            (
                (
                    User(
                        (
                            "On {page}, which panels are legal directly after {panel}? Don't pick one yet.",
                            "List the outgoing links from {panel} on {page}, not a full sequence.",
                            "Just the next-panel options for {panel} of {page}, in left-to-right position order.",
                        )
                    ),
                    Call("neighbors", page="{page}", panel="{panel}"),
                    Assistant(("Direct successors of {panel}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "apply_explicit_direction",
            (
                (
                    User(
                        (
                            "Trace {page} from {entry} to an exit. For this pass, use {rule} even if there's another saved direction.",
                            "Show one {rule} reading path through the links on {page}, starting at {entry}.",
                            "From {entry} on {page}, pick each next panel in {rule} priority and stop at the exit.",
                        )
                    ),
                    Call("walk", page="{page}", panel="{entry}", rule="{rule}"),
                    Assistant(("{result.path}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_panel_tag",
            (
                (
                    User(
                        (
                            "What's the frame type for panel {panel} on {page}? No caption text.",
                            "Check whether {panel} on {page} is a standard frame, an inset, or another layout type.",
                            "Get the layout tag for {page}, panel {panel}; don't trace a path.",
                        )
                    ),
                    Call("panel", page="{page}", panel="{panel}"),
                    Assistant(("{panel}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "audit_first_hop",
            (
                (
                    User(
                        (
                            "Does the marked entrance hop on {page} agree with a {rule} walk from {entry}? Compare the first hop only.",
                            "Check the proofreader's first hop for {page} against the {rule} path from {entry}.",
                            "For {page} and {rule}, compare the proof annotation with the link you'd follow directly from {entry}.",
                        )
                    ),
                    Call("proof", save_as="mark", page="{page}", rule="{rule}"),
                    Call("walk", page="{page}", panel="{entry}", rule="{rule}"),
                    Assistant(
                        (
                            "Proof mark: {mark.first}; reading path: {result.first}. They {consistent}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "convention": (direct_case, convention),
    "neighbors": (direct_case, neighbors),
    "walk": (direct_case, walk),
    "panel": (direct_case, panel_tag),
    "proof": (direct_case, proof_hop),
}
