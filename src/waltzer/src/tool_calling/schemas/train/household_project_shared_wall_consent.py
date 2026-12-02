"""Check the household's written scope before marking a shared-wall proposal cleared."""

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


# Each pair offers a removable option and a permanent proposal for the same wall.
OPTIONS = (
    ("temporary paper layout", "paint an accent stripe"),
    ("lean a lightweight display against the wall", "install a fixed display rail"),
    ("hang a panel on an existing rail", "add a fixed picture ledge"),
    ("use removable paper labels", "paint lettering on the wall"),
    ("display a fabric swatch on the existing hook", "hang permanent wallpaper"),
)


def _proposals():
    rng = Random(10748)
    ids, entries, notes = (rng.sample(range(1000, 10000), 1280) for _ in range(3))
    for number, entry, note in zip(ids, entries, notes, strict=True):
        room = rng.choice(
            (
                "hall",
                "landing",
                "sitting room",
                "mudroom",
                "shared study",
                "dining room",
            )
        )
        pair = rng.choice(OPTIONS)
        permanent = rng.randrange(2)
        proposal = pair[permanent]
        posted, signed = rng.choice(
            (
                (proposal, proposal),
                (proposal, None),
                (proposal, pair[1 - permanent]),
                (pair[1 - permanent], pair[1 - permanent]),
            )
        )
        kind = "permanent" if permanent else "reversible"
        yield (
            f"H{number}",
            (room, proposal, kind, posted, signed, f"B{entry}", f"N{note}"),
        )


PROPOSALS = dict(_proposals())


def _proposal(file):
    room, change, kind, *_ = PROPOSALS[file]
    return {"room": room, "change": change, "kind": kind}


def _board(file):
    return {"allows": PROPOSALS[file][3], "entry": PROPOSALS[file][5]}


def _signed(file):
    _, _, _, _, allowed, _, note = PROPOSALS[file]
    return {"allows": allowed, "note": note if allowed is not None else None}


def _rule(kind):
    return {
        "rule": {
            "reversible": "A temporary change needs matching posted and signed approval for that exact change.",
            "permanent": "A permanent change needs matching posted and signed approval naming the permanent work; temporary permission doesn't carry over.",
        }[kind]
    }


def _clear(file, entry, note):
    _, change, _, posted, signed, board_ref, note_ref = PROPOSALS[file]
    if entry != board_ref or note != note_ref or change != posted or change != signed:
        return {"status": "not cleared"}
    return {"status": "cleared on the household board"}


def _outcome(row):
    _, change, _, posted, signed, *_ = row
    if signed is None:
        return "unsigned"
    if signed != posted:
        return "conflict"
    return "clear" if change == signed else "other_scope"


def _cases(rng, count, *, outcome=None):
    pool = [
        file
        for file, row in PROPOSALS.items()
        if outcome is None or _outcome(row) == outcome
    ]
    for file in rng.sample(pool, count):
        room, _, kind, *_ = PROPOSALS[file]
        yield {"file": file, "room": room, "kind": kind}


FILE = Parameter(("file", "wall_ref"))
KIND = Parameter(("kind", "change_type"))
ENTRY = Parameter(("entry", "board_ref"))
NOTE = Parameter(("note", "consent_ref"))
PROPOSAL = Call("proposal", file="{file}", save_as="plan")
BOARD = Call("board", file="{file}", save_as="board")
SIGNED = Call("signed", file="{file}", save_as="signed")
MARK = User(
    (
        "Mark {file} cleared for its listed wall change only if the posted approval and signed consent both cover that exact change.",
        "For the {room} wall, can you clear plan {file} on the household board? Only do it if both consent records match the plan.",
        "Please clear {file} for the work in its proposal if the signed note and the posted entry both approve that exact scope. Otherwise leave it alone.",
    )
)


def _clear_task(outcome):
    evidence = (MARK, PROPOSAL, BOARD, SIGNED)
    if outcome == "clear":
        trace = (
            *evidence,
            Call("clear", file="{file}", entry="{board.entry}", note="{signed.note}"),
            Assistant(
                (
                    "{file} is {result.status} for this {plan.kind} change: {plan.change}.",
                )
            ),
        )
    else:
        reason = {
            "unsigned": "The board lists approval, but there's no signed consent on file. I didn't clear {file}.",
            "conflict": "The board allows “{board.allows},” but the signed note allows “{signed.allows}.” I didn't clear {file}.",
            "other_scope": "Both records allow “{signed.allows},” not “{plan.change}.” I didn't clear {file}.",
        }[outcome]
        trace = (*evidence, Assistant((reason,)))
    return Task(f"clear_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="household_project_shared_wall_consent",
    offer_all_tools=True,
    tools=(
        Tool(
            "proposal",
            ("read_wall_proposal", "lookup_wall_scope"),
            (
                "Read proposed work and its change type.",
                "Get the work planned for a shared wall.",
            ),
            (FILE,),
        ),
        Tool(
            "board",
            ("read_posted_approval", "fetch_board_entry"),
            (
                "Read the wall board's posted approval.",
                "Get the board's allowed scope and entry ref.",
            ),
            (FILE,),
        ),
        Tool(
            "signed",
            ("read_signed_wall_consent", "lookup_signed_scope"),
            (
                "Read the independently filed consent note.",
                "Get signed approval scope and ref, if filed.",
            ),
            (FILE,),
        ),
        Tool(
            "rule",
            ("read_household_wall_rule", "get_scope_policy"),
            (
                "Get the household's rule by change type.",
                "Look up the reversible or permanent consent rule.",
            ),
            (KIND,),
        ),
        Tool(
            "clear",
            ("mark_wall_plan_cleared", "record_scope_clearance"),
            (
                "Clear a proposal with matching exact-scope board and consent refs.",
                "Record household clearance only with both approvals for the proposed work.",
            ),
            (FILE, ENTRY, NOTE),
        ),
    ),
    tasks=(
        *(
            _clear_task(outcome)
            for outcome in ("clear", "unsigned", "conflict", "other_scope")
        ),
        Task(
            "listed_work",
            (
                (
                    User(
                        (
                            "What's planned on the shared wall in {file}? Is it listed as reversible or permanent?",
                            "Read the work proposal for {file}; I'm not asking about consent yet.",
                            "What does {file} propose for the {room} wall? Include the change type.",
                        )
                    ),
                    PROPOSAL,
                    Assistant(
                        ("The {plan.room} proposal is {plan.kind}: {plan.change}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "posted_only",
            (
                (
                    User(
                        (
                            "What permission is posted for {file}? Don't change the board.",
                            "Show me the posted approval scope and entry number for the {room} wall, file {file}.",
                            "Read the board's entry for {file}, not the separate signed note.",
                        )
                    ),
                    BOARD,
                    Assistant(("Entry {board.entry} allows “{board.allows}.”",)),
                ),
            ),
            _cases,
        ),
        Task(
            "house_rule",
            (
                (
                    User(
                        (
                            "What's our household's consent rule for {kind} changes to a shared wall?",
                            "I need the house rule for a {kind} wall change, not a decision on any proposal.",
                            "What written approval does our household require for {kind} shared-wall work?",
                        )
                    ),
                    Call("rule", kind="{kind}"),
                    Assistant(("{result.rule}",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "proposal": (direct_case, _proposal),
    "board": (direct_case, _board),
    "signed": (direct_case, _signed),
    "rule": (direct_case, _rule),
    "clear": (direct_case, _clear),
}
