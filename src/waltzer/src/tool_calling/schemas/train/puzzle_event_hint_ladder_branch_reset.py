"""Replay index-only paper hint histories without revealing hint content."""

from functools import partial
from itertools import accumulate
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

RULES = {"resume": (False, 4), "restart": (True, 3)}
BRANCHES = ("A", "B", "C")


def _index(taken, limit):
    return str(taken + 1) if taken < limit else "none"


def _replay(sequence, rules):
    reset_on_switch, limit = RULES[rules]
    branch, *events = sequence.split()
    counts = dict.fromkeys(BRANCHES, 0)
    for event in events:
        if event == "+":
            counts[branch] += 1
        elif event == "!":
            counts[branch] = 0
        elif event != branch:
            branch = event
            if reset_on_switch:
                counts[branch] = 0
    return {"next": _index(counts[branch], limit)}


def _desk_note(events, rules):
    """Reconstruct a handwritten tally from the stamps the desk transcribed."""
    reset_on_switch, limit = RULES[rules]
    active = tuple(
        accumulate(events, lambda branch, event: event if event in BRANCHES else branch)
    )
    branch = active[-1]
    taken = 0
    for i in range(len(events) - 1, 0, -1):
        if active[i] != branch:
            continue
        if events[i] == "!" or (reset_on_switch and active[i - 1] != branch):
            break
        taken += events[i] == "+"
    return _index(taken, limit)


def _fixtures():
    rng = Random(42261)
    records, pools = {}, {True: [], False: []}
    for serial in rng.sample(range(1000, 9800), 540):
        a, b, c = rng.sample(BRANCHES, 3)
        rules = rng.choice(tuple(RULES))
        first = [a, *(["+"] * rng.randrange(1, 4)), b]
        away = [*(["+"] * rng.randrange(3)), rng.choice((a, a, c))]
        last = rng.choice(([], ["!"], [away[-1]])) + ["+"] * rng.randrange(5)
        events = first + away + last
        # Desk transcription is a separate source and may omit its last advance stamp.
        observed = events[:-1] if events[-1] == "+" and rng.random() < 0.38 else events
        signed = rng.random() < 0.68
        log = f"H{serial}"
        records[log] = (" ".join(events), rules, signed, _desk_note(observed, rules))
        pools[signed].append(log)
    return records, pools


RECORDS, POOLS = _fixtures()


def _history(log):
    sequence, rules, signed, _ = RECORDS[log]
    return {"sequence": sequence, "rules": rules if signed else "unconfirmed"}


def _rule(rules):
    reset_on_switch, limit = RULES[rules]
    switch = (
        "start the destination at 1"
        if reset_on_switch
        else "resume the destination's saved index"
    )
    return {
        "limit": limit,
        "switch": switch,
        "common": "start at 1; + advances, ! resets; same branch stamp has no effect",
    }


def _desk(log):
    return {"next": RECORDS[log][3]}


def _binding(log):
    _, rules, signed, _ = RECORDS[log]
    return {"binding": rules if signed else "unconfirmed"}


def _cases(rng, count, *, signed=None):
    for log in rng.choices(
        tuple(RECORDS) if signed is None else POOLS[signed], k=count
    ):
        sequence, rules, _, desk = RECORDS[log]
        index = _replay(sequence, rules)["next"]
        yield {
            "log": log,
            "sequence": sequence,
            "rules": rules,
            "agreement": "agree" if index == desk else "disagree",
        }


REQUEST = User(
    (
        "Report only the next index for paper log {log}. Replay it only with a confirmed rule.",
        "For {log}, use the stamped rule if confirmed; I just need the next hint index, not a hint.",
        "What's the next index from replaying {log}? Don't assume a rule if the binding is missing.",
    )
)
HISTORY = Call("history", log="{log}", save_as="history")
REPLAY = Call(
    "replay", sequence="{history.sequence}", rules="{history.rules}", save_as="computed"
)
LOG = Parameter(("log", "paper_log"))
RULE = Parameter(("rules", "rule_profile"))


def _lookup(tool, prompts, args, answer):
    return Task(
        tool, ((User(prompts), Call(tool, **args), Assistant((answer,))),), _cases
    )


SCHEMA = Schema(
    "puzzle_event_hint_ladder_branch_reset",
    (
        Tool(
            "history",
            ("read_ladder_history", "read_branch_stamps"),
            (
                "Read abstract branch stamps and their confirmed rule profile, if any.",
                "Read an index-only paper sequence and its signed rule.",
            ),
            (LOG,),
        ),
        Tool(
            "replay",
            ("replay_hint_indices", "compute_next_index"),
            (
                "Replay branch letters, + advances and ! resets under an explicit rule; return the next index.",
                "Use branch letters, + for advance and ! for reset to compute the next index under the given profile.",
            ),
            (Parameter(("sequence", "stamp_sequence")), RULE),
        ),
        Tool(
            "rule",
            ("read_ladder_rule", "get_branch_policy"),
            (
                "Read shared stamp behavior, switch behavior and the maximum index for a rule.",
                "Read the common rules, switch policy and limit without reading any history.",
            ),
            (RULE,),
        ),
        Tool(
            "desk",
            ("read_desk_index", "noted_next_index"),
            (
                "Read the desk's independently noted next index.",
                "Get the handwritten index, not a replay.",
            ),
            (LOG,),
        ),
        Tool(
            "binding",
            ("read_rule_binding", "confirmed_ladder_profile"),
            (
                "Read only whether a paper log has a confirmed rule profile.",
                "Read the signed profile assignment without fetching stamps.",
            ),
            (LOG,),
        ),
    ),
    (
        Task(
            "confirmed_replay",
            ((REQUEST, HISTORY, REPLAY, Assistant(("{computed.next}",))),),
            partial(_cases, signed=True),
        ),
        Task(
            "unconfirmed_replay",
            (
                (
                    REQUEST,
                    HISTORY,
                    Assistant(("Next index undetermined: no confirmed rule.",)),
                ),
            ),
            partial(_cases, signed=False),
        ),
        _lookup(
            "replay",
            (
                "Use the {rules} rule on these space-separated stamps: {sequence}. Next index only.",
                "Replay {sequence} under {rules}; return just the next index.",
                "Rule {rules}, paper sequence {sequence}. Compute the next index, without opening a log.",
            ),
            {"sequence": "{sequence}", "rules": "{rules}"},
            "{result.next}",
        ),
        _lookup(
            "desk",
            (
                "What's the next index written at the desk for {log}? Don't replay.",
                "Read only the desk's noted next index for {log}.",
                "Copy the handwritten next index on the desk card for {log}.",
            ),
            {"log": "{log}"},
            "{result.next}",
        ),
        _lookup(
            "binding",
            (
                "Which rule profile, if any, is signed on {log}? No need to open the stamp sequence.",
                "Read the confirmed rule assignment for {log}, not the ladder history.",
                "Check only the signed profile on {log}; don't replay anything.",
            ),
            {"log": "{log}"},
            "Rule binding: {result.binding}.",
        ),
        _lookup(
            "rule",
            (
                "Give shared stamp rules, switch behavior and the last index under {rules}.",
                "Read the common marks, branch switching and index limit for the {rules} rule.",
                "What do stamps mean on paper, including branch changes and ladder length, under {rules}?",
            ),
            {"rules": "{rules}"},
            "Shared rules: {result.common}. On a switch, {result.switch}; last index {result.limit}.",
        ),
        Task(
            "audit_desk",
            (
                (
                    User(
                        (
                            "For confirmed log {log}, does replay agree with the desk's independent next-index note?",
                            "Compare the replay from confirmed log {log} with the desk index. No clue text.",
                            "Cross-check the desk's noted next index for confirmed log {log} against a stamped-rule replay.",
                        )
                    ),
                    HISTORY,
                    REPLAY,
                    Call("desk", log="{log}"),
                    Assistant(
                        (
                            "Replay {computed.next}; desk {result.next}. They {agreement}.",
                        )
                    ),
                ),
            ),
            partial(_cases, signed=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("history", _history),
        ("replay", _replay),
        ("rule", _rule),
        ("desk", _desk),
        ("binding", _binding),
    )
}
