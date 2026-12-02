"""Report fictional chair rulings and appeals separately from the vote on the motion."""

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


RULES = {
    "Cove": (
        "Reversal requires more votes to reverse than to retain. "
        "Withdrawal leaves the ruling standing; a zero count is inconclusive."
    ),
    "Pier": (
        "Reversal requires at least two thirds of votes cast. "
        "Withdrawal leaves the ruling standing; a zero count is inconclusive."
    ),
}


def _fixtures():
    rng = Random(474629)
    refs = iter(rng.sample(range(1000, 10000), 4 * 360))
    for _ in range(360):
        point, log, vote, draft = (str(next(refs)) for _ in range(4))
        ruling = rng.choice(("in order", "out of order", "out of order", None))
        rule = rng.choice(("Cove", "Cove", "Pier", "Pier", None))
        appeal = rng.choice(
            ("none", "pending", "withdrawn", "counted", "counted", "counted")
        )
        count = rng.choice(((7, 4), (6, 3), (5, 5), (3, 7), (0, 0)))
        if ruling is None:
            appeal = "none"
        minutes = rng.choice(("standing", "reversed", "open", "blank"))
        motion_vote = rng.choice(("adopted", "defeated", "no motion vote filed"))
        yield point, log, vote, draft, ruling, rule, appeal, count, minutes, motion_vote


POINTS = {}
LOGS = {}
VOTES = {}
DRAFTS = {}
for (
    point,
    log,
    vote,
    draft,
    ruling,
    rule,
    appeal,
    count,
    minutes,
    motion_vote,
) in _fixtures():
    POINTS[point] = (log, vote, rule)
    LOGS[log] = (ruling, rule, appeal, count, draft)
    VOTES[vote] = motion_vote
    DRAFTS[draft] = minutes


def _log(point):
    log, vote, rule = POINTS[point]
    ruling, _, appeal, (reverse, retain), _ = LOGS[log]
    events = ["point raised"]
    if ruling is not None:
        events.append(f"chair: {ruling}")
    if appeal != "none":
        events.append("appeal lodged")
    if appeal == "withdrawn":
        events.append("appeal withdrawn")
    elif appeal == "counted":
        events.append(f"appeal: {reverse} reverse, {retain} retain")
    return {
        "events": " → ".join(events),
        "rule": rule or "not filed",
        "log": log,
        "motion_vote": vote,
    }


def _replay(log):
    ruling, rule, appeal, (reverse, retain), draft = LOGS[log]
    if ruling is None:
        status, note = "open", "No chair ruling is recorded."
    elif appeal == "none":
        status, note = "standing", f"Chair ruled {ruling}; no appeal is recorded."
    elif appeal == "pending":
        status, note = (
            "open",
            f"Chair ruled {ruling}; appeal lodged without disposition.",
        )
    elif rule is None:
        status, note = (
            "unverified",
            f"Chair ruled {ruling}; applicable appeal rule not filed.",
        )
    elif appeal == "withdrawn":
        status, note = (
            "standing",
            f"Appeal withdrawn under {rule}; {ruling} ruling stands.",
        )
    elif reverse + retain == 0:
        status, note = (
            "unverified",
            "An appeal count is filed with no votes cast; it establishes no disposition.",
        )
    else:
        overturned = (
            reverse > retain
            if rule == "Cove"
            else 3 * reverse >= 2 * (reverse + retain)
        )
        status = "reversed" if overturned else "standing"
        note = f"Under {rule}, {reverse} reverse to {retain} retain: the {ruling} ruling is {status}."
    return {"finding": note, "status": status, "draft": draft}


def _rule(rule):
    return RULES[rule]


def _vote(vote):
    return VOTES[vote]


def _compare(draft, status):
    filed = DRAFTS[draft]
    if status == "unverified":
        return f"Draft says {filed}; the procedural record cannot verify a disposition."
    if filed == status:
        return f"The draft's procedural status matches the replay ({status})."
    if filed == "blank":
        return f"Draft status is blank; the replay shows {status}."
    return f"Mismatch: the draft says {filed}; the replay shows {status}."


def _cases(rng, count):
    for point in rng.sample(tuple(POINTS), count):
        _, vote, stored_rule = POINTS[point]
        rule = stored_rule if stored_rule is not None else rng.choice(tuple(RULES))
        yield {"point": point, "vote": vote, "rule": rule}


EVENTS = Call("events", point="{point}", save_as="entry")
REPLAY = Call("replay", log="{entry.log}", save_as="disposition")
SCHEMA = Schema(
    id="board_minutes_point_of_order_disposition",
    tools=(
        Tool(
            "events",
            ("get_point_events", "read_order_log"),
            (
                "Read the chair and appeal events plus source references for one point.",
                "Fetch the docket entry, appeal rule name and linked motion vote reference.",
            ),
            (Parameter(("point", "point_ref")),),
        ),
        Tool(
            "replay",
            ("resolve_appeal_disposition", "replay_order_events"),
            (
                "Replay a procedural log under its filed rule; no motion verdict.",
                "Determine whether the ruling stands, was reversed, or remains open or unverified.",
            ),
            (Parameter(("log", "event_log_ref")),),
        ),
        Tool(
            "rule",
            ("read_appeal_rule", "get_appeal_threshold"),
            (
                "Quote a named appeal rule without applying it.",
                "Look up the reversal test and withdrawal rule.",
            ),
            (Parameter(("rule", "rule_name")),),
        ),
        Tool(
            "vote",
            ("read_motion_vote", "get_motion_verdict"),
            (
                "Read the motion's separate vote entry, not the appeal count.",
                "Return the filed disposition of the underlying motion.",
            ),
            (Parameter(("vote", "motion_vote_ref")),),
        ),
        Tool(
            "compare",
            ("audit_ruling_draft", "compare_procedural_status"),
            (
                "Check the draft procedural label against the replayed status without edits.",
                "Compare independent draft and replay observations for the same point.",
            ),
            (
                Parameter(("draft", "draft_ref")),
                Parameter(("status", "replayed_status")),
            ),
        ),
    ),
    tasks=(
        Task(
            "replay_point",
            (
                (
                    User(
                        (
                            "What became of point of order {point}? Replay the ruling and appeal, not the motion vote.",
                            "For point {point}, did the chair's ruling stand? Give only the supported procedural disposition.",
                            "Summarize the procedural result of point {point}; flag any missing authority or entry.",
                        )
                    ),
                    EVENTS,
                    REPLAY,
                    Assistant(("{disposition.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_draft",
            (
                (
                    User(
                        (
                            "Does the draft correctly report the procedural result of point {point}? No editing.",
                            "Check the draft minutes for point {point} against the actual ruling and appeal record.",
                            "Audit the draft's status for point {point} and tell me whether it can be verified.",
                        )
                    ),
                    EVENTS,
                    REPLAY,
                    Call(
                        "compare",
                        draft="{disposition.draft}",
                        status="{disposition.status}",
                    ),
                    Assistant(("{disposition.finding} {result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "both_records",
            (
                (
                    User(
                        (
                            "For point {point}, report the procedural result and the underlying motion vote separately.",
                            "Can you separate what happened to point {point} from what the vote log says about the motion?",
                            "I need two lines for point {point}: one for the ruling and appeal, one for the actual motion vote.",
                        )
                    ),
                    EVENTS,
                    REPLAY,
                    Call("vote", vote="{entry.motion_vote}"),
                    Assistant(("Procedure: {disposition.finding}\nMotion: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "list_events",
            (
                (
                    User(
                        (
                            "List the logged events for point {point} in order. Don't decide the appeal.",
                            "What was entered in the docket for point {point}? Just the procedural sequence.",
                            "Give me the raw chair and appeal timeline for point {point}.",
                        )
                    ),
                    EVENTS,
                    Assistant(("{entry.events}. Appeal rule: {entry.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_authority",
            (
                (
                    User(
                        (
                            "Quote the appeal rule named {rule}; don't apply it.",
                            "Check the handbook wording for {rule}: what reverses a ruling or follows withdrawal?",
                            "What's the text of appeal rule {rule}? I don't need a ruling reviewed.",
                        )
                    ),
                    Call("rule", rule="{rule}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_motion_vote",
            (
                (
                    User(
                        (
                            "Read the underlying motion's vote entry {vote}. I don't need an appeal ruling.",
                            "What outcome is on motion vote record {vote}, if any?",
                            "Give me the filed motion result for vote {vote}; not the procedure around it.",
                        )
                    ),
                    Call("vote", vote="{vote}"),
                    Assistant(("Motion vote {vote}: {result}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "events": (direct_case, _log),
    "replay": (direct_case, _replay),
    "rule": (direct_case, _rule),
    "vote": (direct_case, _vote),
    "compare": (direct_case, _compare),
}
