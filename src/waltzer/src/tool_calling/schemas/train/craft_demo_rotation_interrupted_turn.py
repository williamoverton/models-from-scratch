"""Replay a craft demo interruption without advancing the live rotation."""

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


def _rotations():
    rng = Random(23193)
    refs = rng.sample(range(10000, 99999), 480)
    names = ("Inez", "Mara", "Oren", "Noor", "Tess", "Sol", "Amir", "Luz")
    for ref in refs:
        lineup = rng.sample(names, 3)
        planned = rng.randint(8, 13)
        minimum = rng.randint(3, planned - 2)
        done = rng.choice((0, minimum - 1, minimum, minimum + 1, planned))
        start = rng.randint(0, 10)
        pause = start + done
        resume = (
            pause + rng.randint(1, 6) if rng.randrange(3) else pause - rng.randint(1, 3)
        )
        events = [("start", start), ("pause", pause), ("resume", resume)]
        rng.shuffle(events)
        yield (
            f"R{ref}",
            {
                "lineup": lineup,
                "planned": planned,
                "minimum": minimum,
                "rule": rng.choice(("on start", "at quota", "on finish")),
                "events": events,
                "revision": f"p{rng.randrange(100, 999)}",
                "board": rng.choice(lineup),
                "observed": rng.choice(lineup[:2]),
            },
        )


ROTATIONS = dict(_rotations())


def _policy(rotation):
    row = ROTATIONS[rotation]
    rule = row["rule"]
    threshold = {
        "on start": 0,
        "at quota": row["minimum"],
        "on finish": row["planned"],
    }[rule]
    return {"rev": row["revision"], "rule": rule, "min": threshold}


def _journal(rotation):
    row = ROTATIONS[rotation]
    delivered = ", ".join(f"{event} {minute}" for event, minute in row["events"])
    return {"delivered": delivered, "opening": " > ".join(row["lineup"])}


def _board(rotation):
    return {"head": ROTATIONS[rotation]["board"]}


def _replay(rotation, revision):
    row = ROTATIONS[rotation]
    policy = _policy(rotation)
    if revision != policy["rev"]:
        return {
            "summary": "Policy revision mismatch; no head inferred",
            "head": "unknown",
        }
    clock = dict(row["events"])
    done = clock["pause"] - clock["start"]
    if not clock["start"] <= clock["pause"] < clock["resume"]:
        return {
            "summary": "Clock conflict: resume is not after pause; no head inferred",
            "head": "unknown",
        }
    used = done >= policy["min"]
    head = row["lineup"][int(used)]
    return {
        "summary": f"{done} active min; turn {'used' if used else 'retained'}; next {head}",
        "head": head,
    }


def _compare(rotation, replay_head, floor_head):
    if floor_head != ROTATIONS[rotation]["observed"]:
        return {"finding": "The floor observation could not be confirmed"}
    if replay_head == "unknown":
        return {
            "finding": f"No replay head to compare with the floor note ({floor_head})"
        }
    status = "Match" if replay_head == floor_head else "Mismatch"
    return {"finding": f"{status}: replay {replay_head}, floor {floor_head}"}


def _cases(rng, count):
    for rotation in rng.sample(list(ROTATIONS), count):
        yield {"rotation": rotation, "floor": ROTATIONS[rotation]["observed"]}


KEY = Parameter(("rotation", "queue_id"))
POLICY = Call("policy", rotation="{rotation}", save_as="rule")
REPLAY = Call("replay", rotation="{rotation}", revision="{rule.rev}", save_as="preview")

SCHEMA = Schema(
    "craft_demo_rotation_interrupted_turn",
    (
        Tool(
            "policy",
            ("read_turn_policy", "load_consumption_rule"),
            (
                "Read the replay rule, active-minute threshold and revision.",
                "Get the versioned turn-use rule.",
            ),
            (KEY,),
        ),
        Tool(
            "journal",
            ("read_pause_journal", "get_rotation_events"),
            (
                "Read opening queue and events in delivery order.",
                "Show delivered events with their minute stamps.",
            ),
            (KEY,),
        ),
        Tool(
            "board",
            ("read_live_head", "get_board_leader"),
            (
                "Read the current board head without replay.",
                "See who the live board shows first.",
            ),
            (KEY,),
        ),
        Tool(
            "replay",
            ("preview_turn_replay", "reconstruct_next_turn"),
            (
                "At resume, preview who is next using the policy revision and event times.",
                "Sort journal times and apply the pinned turn rule; never advance the queue.",
            ),
            (KEY, Parameter(("revision", "policy_rev"))),
        ),
        Tool(
            "compare",
            ("compare_floor_head", "audit_replayed_head"),
            (
                "Compare a replay head with an independently observed floor head.",
                "Check replay against the floor note.",
            ),
            (
                KEY,
                Parameter(("replay_head", "predicted_next")),
                Parameter(("floor_head", "observed_next")),
            ),
        ),
    ),
    (
        Task(
            "rule_only",
            (
                (
                    User(
                        (
                            "What turn-use rule is in force for {rotation}? Don't replay it.",
                            "For {rotation}, I need the rule and active-minute cutoff, not a queue prediction.",
                            "Read the pinned consumption policy for {rotation}.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        ("{rule.rule}; threshold {rule.min} minutes (rev {rule.rev}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "delivered_events",
            (
                (
                    User(
                        (
                            "Show me {rotation}'s raw start, pause and resume notes as delivered.",
                            "I need the original delivery order and opening queue for {rotation}.",
                            "Read the journal for {rotation}; don't sort or correct the entries.",
                        )
                    ),
                    Call("journal", rotation="{rotation}"),
                    Assistant(
                        (
                            "Opening order: {result.opening}. As delivered: {result.delivered}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "board_only",
            (
                (
                    User(
                        (
                            "Who does the board currently show first for {rotation}? I don't have sign-off to advance it.",
                            "Leave {rotation} alone. Who is actually listed next right now?",
                            "Just look up the current head of {rotation}, no replay or moves.",
                        )
                    ),
                    Call("board", rotation="{rotation}"),
                    Assistant(
                        (
                            "The live board lists {result.head} first. I didn't advance it.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "resume_preview",
            (
                (
                    User(
                        (
                            "At resume for {rotation}, who would be next? Flag any clock conflict; leave the board alone.",
                            "Replay {rotation} as a dry run under its pinned rule, using actual event times.",
                            "Preview {rotation}'s turn after the pause, or tell me if the recorded chronology blocks that.",
                        )
                    ),
                    POLICY,
                    REPLAY,
                    Assistant(("{preview.summary}. No queue change.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "floor_verification",
            (
                (
                    User(
                        (
                            "My floor note for {rotation} says {floor} was next at resume. Compare it to a policy replay, without fixing the queue.",
                            "Verify the independent floor observation ({floor} next) for {rotation} against the reconstructed order.",
                            "Dry-run {rotation} and see if it agrees with the paper log: next at resume was {floor}.",
                        )
                    ),
                    POLICY,
                    REPLAY,
                    Call(
                        "compare",
                        rotation="{rotation}",
                        replay_head="{preview.head}",
                        floor_head="{floor}",
                    ),
                    Assistant(
                        ("{result.finding}. {preview.summary}. No queue change.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("policy", _policy),
        ("journal", _journal),
        ("board", _board),
        ("replay", _replay),
        ("compare", _compare),
    )
}
