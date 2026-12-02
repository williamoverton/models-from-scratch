"""Evaluate abstract AND/OR dependencies between recreational clue IDs."""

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


def _text(ids):
    return ",".join(sorted(ids)) or "none"


def _ready(graph, done):
    return {
        clue
        for clue, alternatives in graph.items()
        if clue not in done and any(set(group) <= done for group in alternatives)
    }


def _reachable(graph, done):
    reached = set(done)
    while newly_ready := _ready(graph, reached):
        reached.update(newly_ready)
    return reached - done


def _fixtures():
    rng = Random(12521)
    records = {}
    for serial in rng.sample(range(1000, 9500), 420):
        a, b, c, d, e, f = (f"C{n}" for n in rng.sample(range(10, 90), 6))
        shape = rng.choice(("fork", "loop", "bypass"))
        graph = {
            a: ((),),
            b: ((),),
            c: ((a, b),),
            d: ((c,), (b,)),
            e: ((d,),)
            if shape == "fork"
            else ((f,), (c,))
            if shape == "bypass"
            else ((f,),),
            f: ((e,),),
        }
        states = [(), (a,), (b,), (a, b), (a, b, c), (b, d), (a, b, c, d)]
        if shape != "loop":
            states.extend(((a, b, c, d, e), (a, b, c, d, e, f)))
        done = frozenset(rng.choice(states))
        # The volunteer's handwritten list may still reflect an earlier update.
        previous = rng.choice(
            (done, done, done - {a}, done - {b, d, e, f}, done - {c, e, f})
        )
        board = {
            node
            for node, condition in (
                (a, True),
                (b, True),
                (c, a in previous and b in previous),
                (d, c in previous or b in previous),
                (
                    e,
                    (shape == "fork" and d in previous)
                    or (shape == "bypass" and c in previous)
                    or (shape != "fork" and f in previous),
                ),
                (f, e in previous),
            )
            if condition and node not in previous
        }
        records[f"G{serial}"] = (graph, done, board)
    return records


RECORDS = _fixtures()


def _solved(value):
    return set() if value == "none" else set(value.split(","))


def _frontier(sheet, solved):
    return {"next": _text(_ready(RECORDS[sheet][0], _solved(solved)))}


def _closure(sheet, solved):
    return {"reachable": _text(_reachable(RECORDS[sheet][0], _solved(solved)))}


def _cycles(sheet, solved):
    graph = RECORDS[sheet][0]
    done = _solved(solved)
    stalled = graph.keys() - done - _reachable(graph, done)
    edges = {
        node: {dep for group in graph[node] for dep in group if dep in stalled}
        for node in stalled
    }

    def returns_to(start):
        pending, seen = list(edges[start]), set()
        while pending:
            node = pending.pop()
            if node == start:
                return True
            if node not in seen:
                seen.add(node)
                pending.extend(edges[node] - seen)
        return False

    return {"cycle_members": _text(node for node in stalled if returns_to(node))}


def _journal(sheet):
    return {"solved": _text(RECORDS[sheet][1])}


def _board(sheet):
    return {"next": _text(RECORDS[sheet][2])}


def _cases(rng, count):
    for sheet in rng.choices(tuple(RECORDS), k=count):
        graph, done, board = RECORDS[sheet]
        yield {
            "sheet": sheet,
            "solved": _text(done),
            "agreement": "match" if _ready(graph, done) == board else "differ",
        }


def _direct(tool, prompts, answer, *, state=True):
    args = {"sheet": "{sheet}"}
    if state:
        args["solved"] = "{solved}"
    return Task(
        tool, ((User(prompts), Call(tool, **args), Assistant((answer,))),), _cases
    )


SHEET = Parameter(("sheet", "dependency_chart"))
SOLVED = Parameter(("solved", "done_ids"))
JOURNAL = Call("journal", sheet="{sheet}", save_as="log")
NEXT = Call("frontier", sheet="{sheet}", solved="{log.solved}", save_as="calc")

SCHEMA = Schema(
    "puzzle_event_clue_dependency_frontier",
    (
        Tool(
            "frontier",
            ("compute_next_clues", "clue_frontier"),
            (
                "Find immediately eligible unsolved clues from the solved IDs.",
                "Evaluate the chart's AND/OR groups for the next clue IDs only.",
            ),
            (SHEET, SOLVED),
        ),
        Tool(
            "closure",
            ("compute_reachable_clues", "clue_progression"),
            (
                "Find all further clues reachable by repeatedly solving eligible clues.",
                "Expand the chart's AND/OR prerequisites until no more IDs can be reached.",
            ),
            (SHEET, SOLVED),
        ),
        Tool(
            "cycles",
            ("find_stalled_cycles", "cyclic_clue_ids"),
            (
                "Find cycle members still stalled after all reachable clues are solved.",
                "Diagnose blocking dependency loops, ignoring loops bypassable via an OR group.",
            ),
            (SHEET, SOLVED),
        ),
        Tool(
            "journal",
            ("read_solved_journal", "confirmed_clues"),
            (
                "Read confirmed solved clue IDs from the event journal.",
                "Get the recorded solved set for this chart.",
            ),
            (SHEET,),
        ),
        Tool(
            "board",
            ("read_volunteer_board", "posted_next_clues"),
            (
                "Read the volunteer's posted next IDs without computing eligibility.",
                "Get the independent handwritten next list.",
            ),
            (SHEET,),
        ),
    ),
    (
        _direct(
            "frontier",
            (
                "What clue IDs are eligible right now on {sheet}? Solved: {solved}.",
                "Using only {solved} as solved on {sheet}, list the immediate frontier.",
                "For {sheet}, with solved set {solved}, which clues need no additional solved clue?",
            ),
            "Eligible now: {result.next}.",
        ),
        _direct(
            "closure",
            (
                "On {sheet}, starting with {solved} solved, what other IDs could we eventually reach?",
                "Compute every later reachable clue on {sheet} from solved set {solved}.",
                "Advance {sheet} hypothetically until stuck; starting done: {solved}. Return all newly reachable IDs.",
            ),
            "Further reachable clues: {result.reachable}.",
        ),
        _direct(
            "cycles",
            (
                "With {solved} solved on {sheet}, which IDs remain in a loop even after all possible progress?",
                "Diagnose blocking cycle members on {sheet} from solved set {solved}; ignore bypassable loops.",
                "On chart {sheet}, done: {solved}. Which clue IDs are still stuck in dependency cycles?",
            ),
            "Stalled cycle members: {result.cycle_members}.",
        ),
        _direct(
            "journal",
            (
                "Read the confirmed solved IDs for {sheet}.",
                "Which clues are already logged as solved on {sheet}?",
                "Give me the solved set from the chart {sheet} journal.",
            ),
            "Journal solved set: {result.solved}.",
            state=False,
        ),
        _direct(
            "board",
            (
                "What's written on the volunteer's next board for {sheet}?",
                "Copy the posted next list for {sheet}, even if it's stale.",
                "Show the volunteer's prediction for {sheet}; don't recompute it.",
            ),
            "The board lists {result.next}.",
            state=False,
        ),
        Task(
            "next_from_journal",
            (
                (
                    User(
                        (
                            "Using the journal for {sheet}, compute the immediate next clue IDs.",
                            "Check what is logged as solved on {sheet} and give its current frontier.",
                            "Which clues are eligible next on {sheet} given its confirmed solved journal?",
                        )
                    ),
                    JOURNAL,
                    NEXT,
                    Assistant(("Eligible now: {calc.next}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_board",
            (
                (
                    User(
                        (
                            "Does {sheet}'s posted next list match the frontier from solved set {solved}?",
                            "Cross-check the board for {sheet} against immediate eligibility with {solved} solved.",
                            "Compare the volunteer list on {sheet} to a fresh next calculation. Done: {solved}.",
                        )
                    ),
                    Call(
                        "frontier", sheet="{sheet}", solved="{solved}", save_as="calc"
                    ),
                    Call("board", sheet="{sheet}"),
                    Assistant(
                        (
                            "Computed {calc.next}; board {result.next}. The lists {agreement}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("frontier", _frontier),
        ("closure", _closure),
        ("cycles", _cycles),
        ("journal", _journal),
        ("board", _board),
    )
}
