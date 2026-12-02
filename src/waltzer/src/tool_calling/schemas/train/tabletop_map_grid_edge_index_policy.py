"""Assign game-grid cells using edition-specific line ownership and a separate print proof."""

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


def _cell(x, y, x_tie, y_tie):
    col, x_remainder = divmod(x, 10)
    row, y_remainder = divmod(y, 10)
    return f"{col - (not x_remainder and x_tie == 'lower')},{row - (not y_remainder and y_tie == 'lower')}"


def _packets():
    rng = Random(73608)
    ownership = {
        "Juniper": ("lower", "higher"),
        "Clover": ("higher", "lower"),
        "Pebble": ("lower", "lower"),
        "Acorn": ("higher", "higher"),
    }
    for number in rng.sample(range(1100, 9900), 900):
        edition = rng.choice((*ownership, "unlisted"))
        x, y = (
            10 * rng.randrange(1, 6) + rng.choice((0, 0, 2, 6, 9)) for _ in range(2)
        )
        x_tie, y_tie = ownership.get(edition, ("higher", "higher"))
        # Compose the print proof separately; its column can slip during typesetting.
        printed_col = (x - (x_tie == "lower")) // 10 + rng.choice((0, 0, 0, 1))
        printed_row = (y - (y_tie == "lower")) // 10
        printed = f"{printed_col},{printed_row}"
        yield (
            f"B{number}",
            (
                {"edition": edition},
                {"x": x, "y": y},
                {
                    "x": x_tie,
                    "y": y_tie,
                    "rule": f"R{rng.randrange(100, 999)}"
                    if rng.randrange(5)
                    else "unfiled",
                },
                {
                    "edition": rng.choice(
                        (edition, edition, edition, edition, "unmarked")
                    ),
                    "cell": printed,
                    "proof": f"P{rng.randrange(100, 999)}",
                },
            ),
        )


PACKETS = dict(_packets())


def _edition(packet):
    return PACKETS[packet][0]


def _point(packet):
    return PACKETS[packet][1]


def _policy(packet, edition):
    binding, _, rule, _ = PACKETS[packet]
    if edition == "unlisted" or edition != binding["edition"]:
        return {"rule": "unfiled"}
    return rule if rule["rule"] != "unfiled" else {"rule": "unfiled"}


def _proof(packet):
    return PACKETS[packet][3]


def _outcome(packet):
    binding, point, rule, proof = PACKETS[packet]
    if binding["edition"] == "unlisted":
        return "edition_unknown"
    if rule["rule"] == "unfiled":
        return "policy_unknown"
    if proof["edition"] != binding["edition"]:
        return "proof_unbound"
    if proof["cell"] != _cell(point["x"], point["y"], rule["x"], rule["y"]):
        return "proof_conflict"
    return "recorded"


def _record(packet, cell, rule_ref, proof_ref):
    _, _, rule, proof = PACKETS[packet]
    if _outcome(packet) != "recorded" or (cell, rule_ref, proof_ref) != (
        proof["cell"],
        rule["rule"],
        proof["proof"],
    ):
        return {"status": "not recorded"}
    return {"status": "recorded", "cell": cell}


def _cases(rng, count, *, outcome=None, known_policy=False):
    pool = [
        packet
        for packet in PACKETS
        if (outcome is None or _outcome(packet) == outcome)
        and (
            not known_policy
            or _outcome(packet) not in ("edition_unknown", "policy_unknown")
        )
    ]
    for _ in range(count):
        packet = rng.choice(pool)
        point, rule = _point(packet), PACKETS[packet][2]
        yield {
            "packet": packet,
            "edition_name": _edition(packet)["edition"],
            "computed": _cell(point["x"], point["y"], rule["x"], rule["y"]),
        }


PACKET = Parameter(("packet", "board_file"))
EDITION = Call("edition", packet="{packet}", save_as="binding")
POINT = Call("point", packet="{packet}", save_as="dot")
POLICY = Call("policy", packet="{packet}", edition="{binding.edition}", save_as="rules")
PROOF = Call("proof", packet="{packet}", save_as="print")
INDEX = User(
    (
        "Index the dot in {packet} only if the bound edition's grid rule and its print proof agree.",
        "For {packet}, file the dot's cell if the edition is known and the matching proof backs the grid result.",
        "Give {packet}'s dot an index entry after checking edition, line ownership and print proof. No entry unless supported.",
    )
)


def _index_task(outcome):
    trace = (INDEX, EDITION)
    if outcome != "edition_unknown":
        trace += (POLICY,)
    if outcome not in ("edition_unknown", "policy_unknown"):
        trace += (POINT, PROOF)
    if outcome == "recorded":
        trace += (
            Call(
                "record",
                packet="{packet}",
                cell="{print.cell}",
                rule_ref="{rules.rule}",
                proof_ref="{print.proof}",
            ),
        )
    reply = {
        "edition_unknown": "The edition is unlisted. I left the index unchanged.",
        "policy_unknown": "No grid rule is filed for {binding.edition}; I left the index unchanged.",
        "proof_unbound": "The proof is {print.edition}, not bound to {binding.edition}. No entry.",
        "proof_conflict": "The grid gives {computed}, but the proof lists {print.cell}. No entry.",
        "recorded": "The grid and proof agree on {result.cell}: entry {result.status}.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="tabletop_map_grid_edge_index_policy",
    offer_all_tools=True,
    tools=(
        Tool(
            "edition",
            ("read_board_edition", "find_print_binding"),
            (
                "Read the packet's edition binding.",
                "Identify the edition from its binding.",
            ),
            (PACKET,),
        ),
        Tool(
            "point",
            ("read_grid_dot", "get_plot_coordinates"),
            (
                "Read dot x,y. Grid lines are multiples of 10; cell labels are zero-based col,row.",
                "Get dot coordinates on a grid of 10-unit cells labeled by zero-based column,row.",
            ),
            (PACKET,),
        ),
        Tool(
            "policy",
            ("read_grid_tie_rule", "get_line_ownership"),
            (
                "Get lower/higher cell ownership per axis on grid lines.",
                "Read the edition rule for points exactly on grid lines.",
            ),
            (PACKET, Parameter(("edition", "printing"))),
        ),
        Tool(
            "proof",
            ("read_printed_cell_proof", "find_proof_label"),
            (
                "Read the separately typeset cell and its edition.",
                "Look up the print judge's cell proof.",
            ),
            (PACKET,),
        ),
        Tool(
            "record",
            ("record_dot_index", "file_grid_cell"),
            (
                "Record a cell with the rule and matching proof refs.",
                "Index the supported dot cell in the practice file.",
            ),
            (
                PACKET,
                Parameter(("cell", "grid_label")),
                Parameter(("rule_ref", "policy_id")),
                Parameter(("proof_ref", "proof_id")),
            ),
        ),
    ),
    tasks=(
        *(
            _index_task(outcome)
            for outcome in (
                "edition_unknown",
                "policy_unknown",
                "proof_unbound",
                "proof_conflict",
                "recorded",
            )
        ),
        Task(
            "edition_only",
            (
                (
                    User(
                        (
                            "Which edition is {packet} bound to?",
                            "Check the edition stamp for {packet}.",
                            "Identify the printing of {packet} from its binding, nothing else.",
                        )
                    ),
                    EDITION,
                    Assistant(("Edition: {binding.edition}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "dot_only",
            (
                (
                    User(
                        (
                            "Read the dot's raw coordinates in {packet}.",
                            "Where was the dot plotted on {packet}, in x and y?",
                            "For {packet}, give the measured point, not its grid index.",
                        )
                    ),
                    POINT,
                    Assistant(("The dot is at ({dot.x}, {dot.y}).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_only",
            (
                (
                    User(
                        (
                            "How does {edition_name} break grid ties in {packet}?",
                            "Read {packet}'s {edition_name} line-ownership rule.",
                            "For the {edition_name} edition in {packet}, which way do x and y grid-line ties go?",
                        )
                    ),
                    Call(
                        "policy",
                        packet="{packet}",
                        edition="{edition_name}",
                        save_as="rules",
                    ),
                    Assistant(
                        (
                            "Rule {rules.rule}: x ties go {rules.x}, y ties go {rules.y}.",
                        )
                    ),
                ),
            ),
            partial(_cases, known_policy=True),
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "What cell does {packet}'s print proof actually list?",
                            "Read the proof label for {packet}, not the grid rule.",
                            "Look up the typeset cell and proof edition on {packet}; no filing.",
                        )
                    ),
                    PROOF,
                    Assistant(
                        ("Proof {print.proof} ({print.edition}) lists {print.cell}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "edition": (direct_case, _edition),
    "point": (direct_case, _point),
    "policy": (direct_case, _policy),
    "proof": (direct_case, _proof),
    "record": (direct_case, _record),
}
