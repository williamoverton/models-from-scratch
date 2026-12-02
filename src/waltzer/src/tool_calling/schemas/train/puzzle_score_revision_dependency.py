"""Compare computed puzzle standings, published snapshots, and correction postings."""

from functools import partial
from hashlib import blake2s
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


_TEAMS = ("Fern", "Lark", "Flint", "Reed", "Moth", "Bay", "Clay", "Rook")
_COMPONENTS = ("pattern", "timing", "finish", "route")


def _board(board):
    rng = Random(f"score sheet:{board}")
    target, *others = rng.sample(_TEAMS, 3)
    component = rng.choice(_COMPONENTS)
    old = rng.randint(4, 21)
    rest = rng.randint(16, 34)
    scores = {
        target: old + rest,
        **{team: old + rest + rng.randint(-14, 14) for team in others},
    }
    proposed = old + rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
    seal = rng.choice(("approved", "approved", "unsigned", "withdrawn"))
    return target, component, old, proposed, scores, seal


def _standings(scores):
    order = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    return ", ".join(
        f"{1 + sum(other > points for other in scores.values())}:{team} {points}"
        for team, points in order
    )


def component_record(board):
    team, component, old, proposed, _, seal = _board(board)
    return {
        "team": team,
        "component": component,
        "old": str(old),
        "proposed": str(proposed),
        "signoff": seal,
    }


def project_standings(board, component, points):
    team, key, old, _, scores, _ = _board(board)
    if component != key:
        return {"finding": "component not found"}
    before = _standings(scores)
    scores[team] += int(points) - old
    return {"before": before, "after": _standings(scores)}


def published_standings(board):
    rng = Random(f"printed standings:{board}")
    _, _, _, _, scores, _ = _board(board)
    team = rng.choice(tuple(scores))
    scores[team] += rng.choice((-5, -3, 0, 0, 2, 4))
    return _standings(scores)


def _receipt(board, component, points):
    return blake2s(f"{board}/{component}/{points}".encode(), digest_size=5).hexdigest()


def append_correction(board, component, points):
    row = component_record(board)
    if (component, points, row["signoff"]) != (
        row["component"],
        row["proposed"],
        "approved",
    ):
        return {"status": "not accepted"}
    return {"receipt": _receipt(board, component, points), "status": "append accepted"}


def correction_journal(board, receipt):
    team, component, _, proposed, _, seal = _board(board)
    if seal != "approved" or receipt != _receipt(board, component, proposed):
        return {"entry": "not found"}
    offset = Random(f"independent journal:{board}").choice((0, 0, 0, None, -1, 1))
    if offset is None:
        return {"entry": "not visible"}
    return {"entry": f"{team} {component}={proposed + offset}"}


def cases(rng, count, *, approved=None, view="dependency"):
    seen = set()
    for number in rng.sample(range(100000, 999999), 12000):
        board = f"B{number}"
        team, component, old, proposed, scores, seal = _board(board)
        if approved is not None and (seal == "approved") != approved:
            continue
        fields = {"board": board}
        if view == "published":
            signature = published_standings(board)
        elif view == "intake" or approved is not None:
            signature = team, component, old, proposed, seal
        elif view == "counterfactual":
            points = rng.randint(max(0, old - 7), old + 7)
            fields.update(component=component, points=str(points))
            signature = team, component, points, old, tuple(sorted(scores.items()))
        else:
            signature = (
                team,
                component,
                old,
                proposed,
                tuple(sorted(scores.items())),
                seal,
                published_standings(board),
            )
        if signature in seen:
            continue
        seen.add(signature)
        if approved:
            posted = correction_journal(board, _receipt(board, component, proposed))[
                "entry"
            ]
            expected = f"{team} {component}={proposed}"
            fields["audit"] = (
                "The posted entry matches the approved correction."
                if posted == expected
                else "The journal does not confirm the approved correction."
            )
        yield fields
        count -= 1
        if not count:
            return


_COMPONENT = Call("component", save_as="row", board="{board}")
_PROJECT = Call(
    "project",
    save_as="projection",
    board="{board}",
    component="{row.component}",
    points="{row.proposed}",
)
_SNAPSHOT = Call("snapshot", save_as="snapshot", board="{board}")
_APPEND_REQUEST = User(
    (
        "For {board}, append the proposed component correction only if it has steward approval. Verify what the journal shows afterward.",
        "Check the steward signoff on {board}'s proposed score change. If approved, append exactly that correction and check its posting.",
        "Apply the queued component correction in {board} only with steward approval, then check the receipt against the journal.",
    )
)

SCHEMA = Schema(
    id="puzzle_score_revision_dependency",
    offer_all_tools=True,
    tools=(
        Tool(
            "component",
            ("read_score_component", "inspect_correction_proposal"),
            (
                "Read the component, current and proposed points, and steward signoff.",
                "Find the score correction candidate and its approval.",
            ),
            (Parameter(("board", "board_ref")),),
        ),
        Tool(
            "project",
            ("project_puzzle_standings", "recalculate_score_order"),
            (
                "Compute ranks before and after replacing one component; no write.",
                "Simulate replacing component points in the computed table.",
            ),
            (
                Parameter(("board", "board_ref")),
                Parameter(("component", "part")),
                Parameter(("points", "replacement")),
            ),
        ),
        Tool(
            "snapshot",
            ("read_published_standings", "lookup_printed_scoreboard"),
            (
                "Read published ranks without recomputing.",
                "Fetch the separately issued scoreboard snapshot.",
            ),
            (Parameter(("board", "board_ref")),),
        ),
        Tool(
            "append",
            ("append_score_correction", "record_approved_revision"),
            (
                "Append an approved component correction and issue a receipt.",
                "Accept the exact signed replacement into the correction queue.",
            ),
            (
                Parameter(("board", "board_ref")),
                Parameter(("component", "part")),
                Parameter(("points", "replacement")),
            ),
        ),
        Tool(
            "journal",
            ("read_correction_posting", "lookup_revision_receipt"),
            (
                "Read the journal entry observed for a correction receipt.",
                "Look up actual posting by board and opaque append receipt.",
            ),
            (Parameter(("board", "board_ref")), Parameter(("receipt", "posting_ref"))),
        ),
    ),
    tasks=(
        Task(
            "intake",
            (
                (
                    User(
                        (
                            "I might challenge {board}'s score. First show me the proposed component change and its signoff.",
                            "What's queued on {board}, including the old points and the approval status? Read only.",
                            "Before I decide what to do with {board}, show the component correction proposal.",
                        )
                    ),
                    _COMPONENT,
                    Assistant(
                        (
                            "{row.team} {row.component}: {row.old} → {row.proposed}; signoff {row.signoff}. Nothing appended.",
                        )
                    ),
                ),
            ),
            partial(cases, view="intake"),
        ),
        Task(
            "published_only",
            (
                (
                    User(
                        (
                            "Which ranks were actually published for {board}? Don't recalculate.",
                            "Give me the issued snapshot of {board}, not the live ranking.",
                            "Read the printed score order for {board}; no projections.",
                        )
                    ),
                    _SNAPSHOT,
                    Assistant(("Published (rank:team points): {snapshot}.",)),
                ),
            ),
            partial(cases, view="published"),
        ),
        Task(
            "specified_counterfactual",
            (
                (
                    User(
                        (
                            "On {board}, model replacing {component} with {points} points. Show both computed tables.",
                            "What would the computed ranks do if {board}'s {component} were {points}? Don't change it.",
                            "Compare before and after for a hypothetical {points}-point {component} in {board}.",
                        )
                    ),
                    Call(
                        "project",
                        save_as="projection",
                        board="{board}",
                        component="{component}",
                        points="{points}",
                    ),
                    Assistant(
                        (
                            "Computed before: {projection.before}. After: {projection.after}. No change recorded.",
                        )
                    ),
                ),
            ),
            partial(cases, view="counterfactual"),
        ),
        Task(
            "trace_dependency",
            (
                (
                    User(
                        (
                            "Trace {board}'s queued correction into the computed ranks and show the separately published ranks. Don't append.",
                            "Preview the proposed component fix in {board}. Contrast the before and after calculation with what's published.",
                            "For {board}, give the computed standings before and after the proposal, then the issued snapshot. Read only.",
                        )
                    ),
                    _COMPONENT,
                    _PROJECT,
                    _SNAPSHOT,
                    Assistant(
                        (
                            "{row.team} {row.component} {row.old} → {row.proposed}. Computed before: {projection.before}. After: "
                            "{projection.after}. Published separately: {snapshot}. Nothing appended.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "append_approved",
            (
                (
                    _APPEND_REQUEST,
                    _COMPONENT,
                    Call(
                        "append",
                        save_as="ack",
                        board="{board}",
                        component="{row.component}",
                        points="{row.proposed}",
                    ),
                    Call("journal", board="{board}", receipt="{ack.receipt}"),
                    Assistant(
                        (
                            "Append accepted for {row.team} {row.component}={row.proposed}. Journal: {result.entry}. {audit}",
                        )
                    ),
                ),
            ),
            partial(cases, approved=True),
        ),
        Task(
            "append_blocked",
            (
                (
                    _APPEND_REQUEST,
                    _COMPONENT,
                    Assistant(
                        (
                            "Nothing appended. Steward signoff for {row.team} {row.component} {row.old} → {row.proposed} is {row.signoff}.",
                        )
                    ),
                ),
            ),
            partial(cases, approved=False),
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("component", component_record),
        ("project", project_standings),
        ("snapshot", published_standings),
        ("append", append_correction),
        ("journal", correction_journal),
    )
}
