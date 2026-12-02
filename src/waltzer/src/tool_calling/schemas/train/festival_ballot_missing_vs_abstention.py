"""Close a jury round only after counted returns meet the exact ballot rule."""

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


KINDS = ("ready", "outstanding", "quorum", "frozen", "closed")


def _fixtures():
    rng = Random(73017)
    codes = iter(rng.sample(range(0x10000000, 0xFFFFFFFF), len(KINDS) * 224 * 3))
    rounds, boards, receipts, pools = {}, {}, {}, {}
    for _ in range(112):
        for kind, board in rng.sample(
            [(kind, state) for kind in KINDS for state in ("open", "closed")], 10
        ):
            panel, sheet, receipt = (f"{next(codes):08x}" for _ in range(3))
            minimum = rng.randrange(4, 12)
            abstained = rng.randrange(1, 4)
            cast = (
                minimum - abstained + (rng.randrange(0, 4) if kind != "quorum" else -1)
            )
            withheld, missing = (
                rng.choice(((1, 0), (0, 2), (1, 2)))
                if kind == "outstanding"
                else (0, 0)
            )
            journal = "closed" if kind == "closed" else "open"
            counts = dict(
                cast=cast,
                abstained=abstained,
                withheld=withheld,
                missing=missing,
                tally=sheet,
                closure_journal=journal,
            )
            rounds[panel] = (counts, minimum, kind == "frozen", receipt)
            boards[panel] = board
            receipts[receipt] = panel
            pools.setdefault(kind, []).append(panel)
            pools.setdefault(
                "audit_match" if journal == board else "audit_diff", []
            ).append(panel)
    return rounds, boards, receipts, pools


ROUNDS, BOARDS, RECEIPTS, POOLS = _fixtures()


def _register(round):
    return ROUNDS[round][0]


def _rule(round):
    return {
        "minimum_returns": ROUNDS[round][1],
        "completion": "cast + explicit abstentions >= minimum; no withheld or missing",
    }


def _preview(round, tally):
    counts, minimum, locked, receipt = ROUNDS[round]
    if tally != counts["tally"]:
        return {"status": "stale tally"}
    return {
        "minimum": minimum,
        "desk": "frozen" if locked else "open",
        "receipt": receipt,
    }


def _close(receipt):
    counts, minimum, locked, _ = ROUNDS[RECEIPTS[receipt]]
    if (
        locked
        or counts["closure_journal"] != "open"
        or counts["withheld"]
        or counts["missing"]
        or counts["cast"] + counts["abstained"] < minimum
    ):
        return {"status": "refused"}
    return {"status": "closed"}


def _board(round):
    return {"status": BOARDS[round]}


def _cases(rng, count, *, kinds):
    for panel in rng.sample([panel for kind in kinds for panel in POOLS[kind]], count):
        counts = ROUNDS[panel][0]
        yield {
            "round": panel,
            "tally": counts["tally"],
            "returns": counts["cast"] + counts["abstained"],
        }


def _task(id, user, calls, reply, *kinds):
    return Task(
        id, ((user, *calls, Assistant((reply,))),), partial(_cases, kinds=kinds)
    )


CLOSE = User(
    (
        "Preview round {round} and close it only if the journal and desk are open and the ballot rule is met: cast plus explicit abstentions must reach the minimum, with no withheld or missing.",
        "Preview closure for {round}. Do it only if the round and desk are open, cast and abstained returns reach the minimum, and nothing is missing or withheld.",
        "Check {round} against the preview minimum, counting cast ballots and explicit abstentions. Close only if the journal and desk are open and no ballots are withheld or missing.",
    )
)
REGISTER = Call("register", round="{round}", save_as="ballots")
PREVIEW = Call("preview", round="{round}", tally="{ballots.tally}", save_as="window")
BOARD = Call("board", round="{round}", save_as="public")
AUDIT = User(
    (
        "Does the closure journal for {round} agree with the public board?",
        "Reconcile the two recorded closure states for {round}.",
        "Compare the board and the journal for round {round}; don't change either.",
    )
)

ROUND = Parameter(("round", "panel_round"))
SCHEMA = Schema(
    "festival_ballot_missing_vs_abstention",
    (
        Tool(
            "register",
            ("ballot_register", "list_ballot_returns"),
            (
                "Read ballot counts, tally ID and journal closure state.",
                "Get round ballot states and the official closure journal.",
            ),
            (ROUND,),
        ),
        Tool(
            "rule",
            ("round_completion_rule", "read_quorum_rule"),
            (
                "Read the current ballot completion rule.",
                "Look up quorum and outstanding-ballot requirements.",
            ),
            (ROUND,),
        ),
        Tool(
            "preview",
            ("preview_round_closure", "check_close_window"),
            (
                "Get the desk state, minimum and receipt for a tally without closing.",
                "Preview closure for a round and current tally ID.",
            ),
            (ROUND, Parameter(("tally", "tally_id"))),
        ),
        Tool(
            "close",
            ("close_ballot_round", "record_round_closure"),
            (
                "Close using the preview receipt.",
                "Write the round closure authorized by a preview receipt.",
            ),
            (Parameter(("receipt", "preview_receipt")),),
        ),
        Tool(
            "board",
            ("read_public_round_board", "get_posted_closure_state"),
            (
                "Read the public board's closure state independently of the journal.",
                "Fetch the closure status currently posted for a round.",
            ),
            (ROUND,),
        ),
    ),
    (
        _task(
            "close_complete",
            CLOSE,
            (REGISTER, PREVIEW, Call("close", receipt="{window.receipt}")),
            "{returns} returns meet the minimum of {window.minimum}; no ballots are withheld or missing. Round {round} is {result.status}.",
            "ready",
        ),
        _task(
            "close_outstanding",
            CLOSE,
            (REGISTER, PREVIEW),
            "I left it open: {ballots.withheld} withheld and {ballots.missing} missing. The {ballots.abstained} explicit abstentions count as returns, but don't clear outstanding ballots.",
            "outstanding",
        ),
        _task(
            "close_below_minimum",
            CLOSE,
            (REGISTER, PREVIEW),
            "Nothing is outstanding, but there are only {returns} returns including abstentions; the minimum is {window.minimum}. I didn't close the round.",
            "quorum",
        ),
        _task(
            "close_frozen",
            CLOSE,
            (REGISTER, PREVIEW),
            "The tally meets the ballot rule, but the desk is {window.desk}. I didn't close the round.",
            "frozen",
        ),
        _task(
            "already_closed",
            CLOSE,
            (REGISTER, PREVIEW),
            "The journal already shows this round as {ballots.closure_journal}. I didn't record another closure.",
            "closed",
        ),
        _task(
            "return_breakdown",
            User(
                (
                    "Break down ballot states for {round}; no closure check needed.",
                    "How many votes, explicit abstentions, withheld and missing ballots are on {round}?",
                    "Read me the return counts for {round}, keeping withheld separate from missing.",
                )
            ),
            (REGISTER,),
            "Cast: {ballots.cast}; abstained: {ballots.abstained}; withheld: {ballots.withheld}; missing: {ballots.missing}.",
            *KINDS,
        ),
        _task(
            "rule_only",
            User(
                (
                    "What exactly counts toward completion for {round}? Give the rule, not today's tally.",
                    "Look up the minimum and outstanding-ballot rule for {round}.",
                    "For {round}, what return threshold applies and what disqualifies closure?",
                )
            ),
            (Call("rule", round="{round}"),),
            "{result.completion}. The minimum is {result.minimum_returns}.",
            *KINDS,
        ),
        _task(
            "preview_only",
            User(
                (
                    "Preview the closure desk for round {round}, tally {tally}. Don't close the round.",
                    "For {round}, tally {tally}, show the preview minimum and the desk state only.",
                    "Get the non-writing closure preview for {round} using tally {tally}.",
                )
            ),
            (Call("preview", round="{round}", tally="{tally}"),),
            "The desk is {result.desk}, and the preview minimum is {result.minimum}. I didn't close anything.",
            *KINDS,
        ),
        _task(
            "audit_agreement",
            AUDIT,
            (BOARD, REGISTER),
            "They agree: both the journal and public board show {public.status}.",
            "audit_match",
        ),
        _task(
            "audit_disagreement",
            AUDIT,
            (BOARD, REGISTER),
            "They disagree: the journal shows {ballots.closure_journal}, but the public board shows {public.status}. I changed neither.",
            "audit_diff",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("register", _register),
        ("rule", _rule),
        ("preview", _preview),
        ("close", _close),
        ("board", _board),
    )
}
