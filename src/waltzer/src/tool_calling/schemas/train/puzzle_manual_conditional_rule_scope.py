"""Compare both rule wordings before recording a translation scope correction."""

from functools import partial
from itertools import product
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


_SCOPES = ("one sentence only", "the whole turn", "the optional mode only", "ambiguous")
_GATES = (
    "the bell rings",
    "the bridge opens",
    "the tide turns",
    "a torch goes out",
    "a gate closes",
    "the wind drops",
    "the lantern lights",
    "the drum sounds",
    "a star appears",
    "the clock stops",
)
_MOVES = (
    ("draw a map", "move a scout"),
    ("flip a tile", "return a key"),
    ("turn the dial", "place a seal"),
    ("roll a die", "advance a marker"),
    ("open a chest", "place a gem"),
    ("take a feather", "move a boat"),
    ("lift a cup", "pass a coin"),
    ("swap cards", "move the fox"),
    ("draw a rune", "trade a token"),
)
_MODES = ("Echo", "Mirror", "Moon")


def _registry():
    fixtures = tuple(product(_GATES, _MOVES, _MODES, _SCOPES, _SCOPES, (False, True)))
    keys = iter(Random(6432).sample(range(0x10000, 0xFFFFF), 4 * len(fixtures)))
    rows = {}
    for gate, moves, mode, source, target, writable in fixtures:
        rule, archive, policy, slip = (f"{next(keys):05x}" for _ in range(4))
        rows[rule] = (
            archive,
            policy,
            slip,
            gate,
            moves,
            mode,
            source,
            target,
            writable,
        )
    return rows


_RULES = _registry()
_ARCHIVES = {row[0]: row for row in _RULES.values()}
_POLICIES = {row[1]: row for row in _RULES.values()}
_SLIPS = {row[2]: row for row in _RULES.values()}


def _passage(row, scope, *, translation=False):
    _, _, _, gate, (first, second), mode, _, _, _ = row
    if scope == "one sentence only":
        return (
            f"When {gate}, {first}. In every turn, {second}."
            if translation
            else f"If {gate}, {first}. Regardless, {second}."
        )
    if scope == "the whole turn":
        return (
            f"Take this turn only if {gate}: {first}; {second}."
            if translation
            else f"If {gate}, take the turn: {first}, then {second}. Otherwise skip it."
        )
    if scope == "the optional mode only":
        return (
            f"In optional {mode}, {first} only when {gate}. In all modes, {second}."
            if translation
            else f"Optional {mode}: if {gate}, {first}. In all modes, {second}."
        )
    return (
        f"{first.capitalize()} and {second} when {gate}."
        if translation
        else f"{first.capitalize()} and {second} if {gate}."
    )


def _target(rule):
    row = _RULES[rule]
    return {"wording": _passage(row, row[7], translation=True), "archive": row[0]}


def _source(archive):
    row = _ARCHIVES[archive]
    return _passage(row, row[6])


def _cutoff(policy):
    return (
        "Scope corrections accepted."
        if _POLICIES[policy][-1]
        else "Target revision locked."
    )


def _preview(rule):
    row = _RULES[rule]
    return {
        **_target(rule),
        **({"slip": row[2]} if row[-1] else {"hold": "Target revision locked."}),
    }


def _finding(row):
    source, target = row[6:8]
    if "ambiguous" in (source, target):
        return "ambiguous"
    return "match" if source == target else "changed"


def _queue(slip):
    row = _SLIPS[slip]
    if not row[-1] or _finding(row) != "changed":
        return "Not queued."
    return "Queued a target correction to match the archived scope."


def _scope_detail(scope, row):
    first, second = row[4]
    if scope == "one sentence only":
        return f"'{first}' only; '{second}' is unconditional"
    if scope == "the optional mode only":
        return f"'{first}' only within optional {row[5]}; '{second}' is unconditional"
    if scope == "ambiguous":
        return "unclear whether one or both actions are conditional"
    return "the whole turn"


def _cases(rng, count, *, finding=None, writable=None, unchanged=False):
    options = []
    for rule, row in _RULES.items():
        observed = _finding(row)
        if finding is not None and observed != finding:
            continue
        if writable is not None and row[-1] != writable:
            continue
        if unchanged and observed == "changed":
            continue
        source, target = row[6:8]
        options.append(
            dict(
                rule=rule,
                archive=row[0],
                policy=row[1],
                comparison=f"Source: {_scope_detail(source, row)}. Target: {_scope_detail(target, row)}.",
            )
        )
    return rng.sample(options, count)


_COMPARE = User(
    (
        "For {rule}, compare exactly what the condition limits in the source and in translation. Don't edit.",
        "Does the condition in {rule} still apply to the same part of play? Compare the archived and translated wording.",
        "Read both versions of {rule} and explain the reach of the condition; flag unclear wording rather than guessing.",
    )
)
_CORRECT = User(
    (
        "For {rule}, queue a target scope correction only if both readings are clear, they disagree, and the revision accepts changes.",
        "If {rule} clearly changes the condition's scope in translation, queue a correction for the target only if it is open.",
        "Check whether {rule} has an unambiguous scope shift. Queue a source-matching target correction only if there's a shift and this revision accepts it.",
    )
)
_SOURCE = Call("source", archive="{target.archive}", save_as="source")


def _correction(*tail):
    return (_CORRECT, Call("preview", rule="{rule}", save_as="target"), _SOURCE, *tail)


_RULE = Parameter(("rule", "target_rule"))
_ARCHIVE = Parameter(("archive", "source_leaf"))
_POLICY = Parameter(("policy", "cutoff_ref"))
_SLIP = Parameter(("slip", "preview_ref"))
SIMULATIONS = {
    "target": (direct_case, _target),
    "source": (direct_case, _source),
    "cutoff": (direct_case, _cutoff),
    "preview": (direct_case, _preview),
    "queue": (direct_case, _queue),
}
SCHEMA = Schema(
    id="puzzle_manual_conditional_rule_scope",
    tools=(
        Tool(
            "target",
            ("read_target_condition", "fetch_translated_rule"),
            (
                "Read target wording and find its source leaf.",
                "Get translated condition text and archive reference.",
            ),
            (_RULE,),
        ),
        Tool(
            "source",
            ("read_source_condition", "open_archived_rule"),
            (
                "Read exact original condition wording.",
                "Quote the archived source leaf.",
            ),
            (_ARCHIVE,),
        ),
        Tool(
            "cutoff",
            ("read_revision_cutoff", "get_scope_policy"),
            (
                "Read the target revision's correction policy.",
                "Check scope correction intake by policy reference.",
            ),
            (_POLICY,),
        ),
        Tool(
            "preview",
            ("preview_scope_change", "check_scope_amendment"),
            (
                "Read target evidence and preview correction eligibility.",
                "Get translated wording and a correction slip only for an open revision.",
            ),
            (_RULE,),
        ),
        Tool(
            "queue",
            ("queue_scope_correction", "record_target_scope_fix"),
            (
                "Queue an eligible correction to match the clear source scope.",
                "Record a source-matching correction, not a source edit.",
            ),
            (_SLIP,),
        ),
    ),
    tasks=(
        *(
            Task(
                f"compare_{finding}",
                (
                    (
                        _COMPARE,
                        Call("target", rule="{rule}", save_as="target"),
                        _SOURCE,
                        Assistant(("{comparison} " + summary,)),
                    ),
                ),
                partial(_cases, finding=finding),
            )
            for finding, summary in (
                ("match", "The condition retains its scope."),
                ("changed", "The condition changes scope in translation."),
                (
                    "ambiguous",
                    "I can't establish equivalence without clarifying the ambiguous wording.",
                ),
            )
        ),
        Task(
            "source_wording",
            (
                (
                    User(
                        (
                            "Quote source leaf {archive} exactly.",
                            "What is the original wording at {archive}?",
                            "Read the archived condition at {archive}; no translation needed.",
                        )
                    ),
                    Call("source", archive="{archive}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "revision_cutoff",
            (
                (
                    User(
                        (
                            "Does correction policy {policy} still allow a scope fix? Just check.",
                            "Read the revision cutoff at {policy}; don't queue work.",
                            "Is the target revision accepting scope corrections under {policy}?",
                        )
                    ),
                    Call("cutoff", policy="{policy}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "correct_clear_shift",
            (
                _correction(
                    Call("queue", slip="{target.slip}"),
                    Assistant(("{comparison} {result}",)),
                ),
            ),
            partial(_cases, finding="changed", writable=True),
        ),
        Task(
            "locked_revision",
            (
                _correction(
                    Assistant(
                        (
                            "{comparison} The target is locked, so I didn't queue a correction.",
                        )
                    )
                ),
            ),
            partial(_cases, finding="changed", writable=False),
        ),
        Task(
            "hold_scope",
            (
                _correction(
                    Assistant(
                        (
                            "{comparison} There is no clear, confirmed scope shift, so I didn't queue a correction.",
                        )
                    )
                ),
            ),
            partial(_cases, unchanged=True),
        ),
    ),
    offer_all_tools=True,
)
