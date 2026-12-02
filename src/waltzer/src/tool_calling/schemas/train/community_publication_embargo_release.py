"""Apply an offset-aware embargo to local drafts without publishing anything."""

from datetime import datetime, timedelta, timezone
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


OFFSETS = (-480, -300, -240, 0, 60, 120, 330, 540, 600)
UNRECORDED = "unrecorded"


def _stamp(instant, rng):
    zone = timezone(timedelta(minutes=rng.choice(OFFSETS)))
    return instant.astimezone(zone).isoformat(timespec="minutes")


def _build_items():
    rng = Random(15823)
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    items = {}
    numbers = rng.sample(range(100, 999), 720)
    has_deadline = [True] * 540 + [False] * 180
    rng.shuffle(has_deadline)
    for number, recorded in zip(numbers, has_deadline):
        instant = start + timedelta(minutes=15 * rng.randrange(96 * 40))
        minutes_off = rng.choice((0, 0, 0, -30, 45, 120))
        board = instant + timedelta(minutes=minutes_off)
        official = _stamp(instant, rng) if recorded else UNRECORDED
        mirror = _stamp(board, rng) if rng.random() < 0.9 else UNRECORDED
        items[f"N{number}"] = (instant, official, mirror)
    return items


ITEMS = _build_items()


def _policy(item):
    return {"earliest": ITEMS[item][1]}


def _board(item):
    return {"earliest": ITEMS[item][2]}


def _draft(item, as_of):
    earliest = ITEMS[item][1]
    if earliest == UNRECORDED or datetime.fromisoformat(as_of) < datetime.fromisoformat(
        earliest
    ):
        return {"status": "not drafted"}
    return {"status": "internal draft staged"}


def _hold(item):
    return {"status": "local hold recorded" if item in ITEMS else "no hold recorded"}


def _compare(official, board):
    if UNRECORDED in (official, board):
        return {"finding": "can't verify; a deadline is missing"}
    same = datetime.fromisoformat(official) == datetime.fromisoformat(board)
    return {"finding": "same instant" if same else "different instants"}


def _cases(phase=None):
    deltas = {
        "before": (-135, -60, -15),
        "ready": (0, 15, 60, 105, 240),
    }.get(phase, (-135, -15, 0, 15, 105, 240))
    eligible = tuple(
        (item, instant)
        for item, (instant, official, _) in ITEMS.items()
        if phase is None or (official == UNRECORDED) == (phase == "unknown")
    )

    def generate(rng, count):
        for item, instant in rng.sample(eligible, count):
            yield {
                "item": item,
                "as_of": _stamp(instant + timedelta(minutes=rng.choice(deltas)), rng),
            }

    return generate


ITEM = Parameter(("item", "notice_id"))
POLICY = Call("policy", save_as="policy", item="{item}")
BOARD = Call("board", save_as="board", item="{item}")
HOLD = Call("hold", item="{item}")
DRAFT_OR_HOLD = User(
    (
        "Use {as_of} for notice {item}. If the official embargo has ended, stage an internal draft; if it's still active, record a local hold. With no deadline, do neither. Don't publish.",
        "For {item} as of {as_of}, I authorize a local hold before the official release time or an internal draft at or after it. Missing time means no action. No posting.",
        "At {as_of}, act on the official embargo for {item}: draft locally if clear, log a local hold if still embargoed, and leave it alone if unknown. Nothing goes out.",
    )
)

SCHEMA = Schema(
    id="community_publication_embargo_release",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_embargo", "official_release_time"),
            (
                "Read the binding embargo deadline for a notice.",
                "Get the official earliest release instant, if recorded.",
            ),
            (ITEM,),
        ),
        Tool(
            "board",
            ("read_release_board", "coordinator_schedule"),
            (
                "Read the coordinator's independent release board entry.",
                "Look up the deadline as entered on the release board.",
            ),
            (ITEM,),
        ),
        Tool(
            "draft",
            ("stage_internal_draft", "prepare_local_notice"),
            (
                "Stage an internal draft only once the official deadline has passed or been reached.",
                "Create a local draft after checking the embargo against the supplied clock; no posting.",
            ),
            (ITEM, Parameter(("as_of", "effective_time"))),
        ),
        Tool(
            "hold",
            ("record_local_hold", "flag_notice_held"),
            (
                "Record an explicitly requested local hold without staging a draft.",
                "Put a notice on internal hold; nothing is published.",
            ),
            (ITEM,),
        ),
        Tool(
            "compare",
            ("compare_release_times", "audit_embargo_clock"),
            (
                "Compare the official and board deadlines as instants, not clock text.",
                "Check whether independent offset-aware deadlines match.",
            ),
            (
                Parameter(("official", "policy_time")),
                Parameter(("board", "coordinator_time")),
            ),
        ),
    ),
    tasks=(
        Task(
            "authorized_draft",
            (
                (
                    DRAFT_OR_HOLD,
                    POLICY,
                    Call("draft", item="{item}", as_of="{as_of}"),
                    Assistant(
                        (
                            "The embargo deadline ({policy.earliest}) has been reached. {item}: {result.status}. Nothing was published.",
                        )
                    ),
                ),
            ),
            _cases("ready"),
        ),
        Task(
            "authorized_hold",
            (
                (
                    DRAFT_OR_HOLD,
                    POLICY,
                    HOLD,
                    Assistant(
                        (
                            "The embargo is active until {policy.earliest}. {item}: {result.status}. No draft or publication.",
                        )
                    ),
                ),
            ),
            _cases("before"),
        ),
        Task(
            "missing_deadline_no_action",
            (
                (
                    DRAFT_OR_HOLD,
                    POLICY,
                    Assistant(
                        (
                            "There is no official embargo deadline on record for {item}. I didn't draft or record a hold.",
                        )
                    ),
                ),
            ),
            _cases("unknown"),
        ),
        Task(
            "policy_read_only",
            (
                (
                    User(
                        (
                            "We're thinking about releasing {item}. What's its official embargo deadline? Don't touch the queue.",
                            "Can I see the official earliest release time for {item} before I decide?",
                            "Check the binding deadline for {item}, but don't stage or hold anything.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "Official embargo deadline for {item}: {policy.earliest}. No changes made.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "board_read_only",
            (
                (
                    User(
                        (
                            "What date and time did the coordinator put on the board for {item}?",
                            "Read {item} on the release board rather than the official policy.",
                            "I'm looking at the release calendar; what does it show for {item}?",
                        )
                    ),
                    BOARD,
                    Assistant(
                        ("Coordinator's board entry for {item}: {board.earliest}.",)
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "explicit_hold",
            (
                (
                    User(
                        (
                            "Log a local hold on {item} regardless of timing. Do not draft it.",
                            "Put {item} on internal hold now; I don't need the embargo checked.",
                            "Record a hold for {item} even if its deadline passed. No draft or post.",
                        )
                    ),
                    HOLD,
                    Assistant(
                        ("{item}: {result.status}. Nothing drafted or published.",)
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "verify_board",
            (
                (
                    User(
                        (
                            "Check if the official deadline and the coordinator's board entry for {item} are the same instant.",
                            "Reconcile the two release times for {item}, accounting for offsets. Don't act on them.",
                            "Do the official embargo and release board agree for {item}? Neither should be changed.",
                        )
                    ),
                    POLICY,
                    BOARD,
                    Call(
                        "compare",
                        official="{policy.earliest}",
                        board="{board.earliest}",
                    ),
                    Assistant(
                        (
                            "Official: {policy.earliest}; board: {board.earliest}. Result: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "board": (direct_case, _board),
    "draft": (direct_case, _draft),
    "hold": (direct_case, _hold),
    "compare": (direct_case, _compare),
}
