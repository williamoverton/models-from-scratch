"""Preserve port bindings on node moves and scope rewires to an approved edge."""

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


def _graph(board):
    rng = Random(f"diagram/bindings/{board}")
    first, second = rng.sample(range(11, 99), 2)
    return {
        f"wire-{first}": ("Relay:out", "Panel:west"),
        f"wire-{second}": ("Relay:out", "Panel:east"),
    }


def _edge(board, wire):
    start, end = _graph(board)[wire]
    return {"from": start, "to": end}


def _ports(board, node):
    rng = Random(f"diagram/port/{board}")
    if node == "Meter":
        return {
            "inlet": f"p{rng.randrange(11, 99)}",
            "status": rng.choice(
                ("open input", "open input", "occupied", "output only")
            ),
        }
    return {"ports": "out (output)" if node == "Relay" else "west, east (inputs)"}


def _move(board, node, dx):
    return {"rev": f"{board}/{node}/{dx}", "status": "moved"}


def _retarget(board, wire, port):
    inlet = _ports(board, "Meter")
    if inlet != {"inlet": port, "status": "open input"} or wire not in _graph(board):
        return {"status": "not rewired"}
    return {"rev": f"{board}/{wire}/{port}", "status": "rewired"}


def _verify(rev):
    board, subject, change = rev.split("/")
    before = _graph(board)
    observed = before.copy()
    rng = Random(f"diagram/readback/{rev}")
    if subject in before:
        start, _ = before[subject]
        expected = f"Meter:{change}"
        observed[subject] = (start, expected if rng.randrange(6) else "dangling")
        if rng.randrange(13) == 0:
            sibling = next(w for w in before if w != subject)
            observed[sibling] = (before[sibling][0], "dangling")
        preserved = all(
            observed[w] == anchors for w, anchors in before.items() if w != subject
        )
        preserved = preserved and observed[subject][0] == start
        actual = observed[subject][1]
        return {
            "to": actual,
            "expected": expected,
            "other_anchors": "unchanged" if preserved else "changed",
            "check": "passes" if actual == expected and preserved else "fails",
        }
    # The diagram reader independently samples node displacement and attachment
    # IDs; a moved endpoint can look aligned without remaining bound to its port.
    expected_dx = int(change)
    actual_dx = expected_dx + (1 if rng.randrange(11) == 0 else 0)
    if rng.randrange(5) == 0:
        wire = rng.choice(tuple(observed))
        start, end = observed[wire]
        observed[wire] = (
            ("dangling", end) if subject == "Relay" else (start, "dangling")
        )
    changed = [wire for wire in observed if observed[wire] != before[wire]]
    return {
        "dx": actual_dx,
        "changed_wire": ", ".join(changed) or "none",
        "check": "passes" if actual_dx == expected_dx and not changed else "fails",
    }


def _cases(rng, count, *, ready=None):
    while count:
        board = f"{rng.choice(('gallery', 'lobby', 'studio', 'kiosk'))}-{rng.randrange(1000, 100000)}"
        if (
            ready is not None
            and (_ports(board, "Meter")["status"] == "open input") != ready
        ):
            continue
        yield {
            "board": board,
            "wire": rng.choice(tuple(_graph(board))),
            "node": rng.choice(("Relay", "Panel")),
            "dx": str(rng.choice((-48, -24, 16, 36))),
        }
        count -= 1


BOARD = Parameter(("board", "diagram"))
WIRE = Parameter(("wire", "connector"))
NODE = Parameter(("node", "shape"))
PORT = Parameter(("port", "input_id"))
REWIRE = User(
    (
        "In {board}, retarget only the destination of {wire} to Meter's inlet if it's an open input. Check the saved wiring; don't touch any other anchor.",
        "Please move the to-end of {wire} in {board} to the Meter inlet, but only if it's free and accepts inputs. Verify afterward. Leave the other anchors alone.",
        "For {board}, I authorize changing only {wire}'s destination to Meter's inlet if it's an open input. Verify the rewire if you make it.",
    )
)


SCHEMA = Schema(
    id="diagram_connector_anchor_retarget",
    tools=(
        Tool(
            "edge",
            ("wire_anchors", "read_connection"),
            (
                "Read the source and destination anchors of one connector.",
                "Inspect the current bindings for an exact wire ID.",
            ),
            (BOARD, WIRE),
        ),
        Tool(
            "ports",
            ("node_ports", "inspect_sockets"),
            (
                "Read port IDs, direction and availability for a node.",
                "List attachment points and whether an inlet can accept a wire.",
            ),
            (BOARD, NODE),
        ),
        Tool(
            "move",
            ("move_keep_ports", "shift_node"),
            (
                "Move a node by dx px, keeping existing port bindings.",
                "Shift a node horizontally without detaching its connectors.",
            ),
            (BOARD, NODE, Parameter(("dx", "shift"))),
        ),
        Tool(
            "retarget",
            ("retarget_wire_end", "set_destination_port"),
            (
                "Bind only the named wire's destination to an open input ID.",
                "Rewire the to-end of one connector; do not touch the from-end.",
            ),
            (BOARD, WIRE, PORT),
        ),
        Tool(
            "verify",
            ("check_wiring", "read_saved_anchors"),
            (
                "Check saved displacement or target, and compare untouched anchors.",
                "Reopen a revision and verify port bindings against baseline.",
            ),
            (Parameter(("rev", "revision")),),
        ),
    ),
    tasks=(
        Task(
            "explain-current-anchors",
            (
                (
                    User(
                        (
                            "Tell me the exact endpoints of {wire} in {board}. Meter might be a future destination, but do not rewire it now.",
                            "Where is {wire} attached in {board}? Just read it; the proposed move to Meter isn't approved.",
                            "Before I decide about Meter, read the current source and destination ports of {wire} in {board}. No changes.",
                        )
                    ),
                    Call("edge", board="{board}", wire="{wire}"),
                    Assistant(
                        (
                            "{wire} runs from {result.from} to {result.to}. I didn't change it.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect-meter-inlet",
            (
                (
                    User(
                        (
                            "Check Meter's inlet ID and whether it is open in {board}; don't attach anything.",
                            "Is the Meter inlet usable in {board}? I want its port ID and status only.",
                            "Read Meter's inlet details from {board}. No connector changes.",
                        )
                    ),
                    Call("ports", board="{board}", node="Meter"),
                    Assistant(
                        (
                            "Meter's inlet is {result.inlet}, listed as {result.status}. I didn't rewire anything.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "move-anchored-node",
            (
                (
                    User(
                        (
                            "Move {node} horizontally by {dx} px in {board}, retain all port attachments, and verify the saved edit.",
                            "In {board}, shift {node} by {dx} px on x. Keep the existing port bindings and check them afterward.",
                            "Please apply an x offset of {dx} px to {node} in {board}. Leave connectors on their current ports and verify both position and anchors.",
                        )
                    ),
                    Call(
                        "move",
                        save_as="saved",
                        board="{board}",
                        node="{node}",
                        dx="{dx}",
                    ),
                    Call("verify", rev="{saved.rev}"),
                    Assistant(
                        (
                            "Verification {result.check}. {node} shifted {result.dx} px (requested {dx}); connectors with changed anchors: {result.changed_wire}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "retarget-open-inlet",
            (
                (
                    REWIRE,
                    Call("ports", save_as="meter", board="{board}", node="Meter"),
                    Call(
                        "retarget",
                        save_as="saved",
                        board="{board}",
                        wire="{wire}",
                        port="{meter.inlet}",
                    ),
                    Call("verify", rev="{saved.rev}"),
                    Assistant(
                        (
                            "Verification {result.check}. {wire} ends at {result.to} (expected {result.expected}); other anchors: {result.other_anchors}.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=True),
        ),
        Task(
            "leave-inlet-alone",
            (
                (
                    REWIRE,
                    Call("ports", board="{board}", node="Meter"),
                    Assistant(
                        (
                            "I left {wire} alone. Meter's inlet {result.inlet} is listed as {result.status}, not an open input.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "edge": (direct_case, _edge),
    "ports": (direct_case, _ports),
    "move": (direct_case, _move),
    "retarget": (direct_case, _retarget),
    "verify": (direct_case, _verify),
}
