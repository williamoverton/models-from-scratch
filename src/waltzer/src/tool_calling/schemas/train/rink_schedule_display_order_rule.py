"""Order eligible rink cards under the active display profile, without schedule edits."""

from functools import partial
from itertools import groupby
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


_DISPLAYS = ("lobby", "web", "foyer", "annex")
_KEYS = ("priority", "time", "group")
_STATES = ("first", "second", "third", "tie")
_NAMES = (
    "Open Skate",
    "Family Ice",
    "Edge Class",
    "Quiet Ice",
    "Glide Club",
    "Skills Hour",
)


def _fixtures():
    rng = Random(70314)
    states = list(_STATES) * 200
    rng.shuffle(states)
    refs = iter(rng.sample(range(0x10000, 0x100000), 13 * len(states)))
    for first_state in states:
        board = f"{next(refs):05X}"
        for display, state in zip(
            rng.sample(_DISPLAYS, 2), (first_state, rng.choice(_STATES))
        ):
            active, draft, snapshot, ticket, *ids = (
                f"{next(refs):05X}" for _ in range(6)
            )
            a, b = rng.sample(_NAMES, 2)
            keys = tuple(rng.sample(_KEYS, len(_KEYS)))
            active_rule = tuple((key, rng.choice((False, True))) for key in keys)
            draft_rule = active_rule[1:] + active_rule[:1]
            options = {
                "priority": rng.sample(range(1, 10), 2),
                "time": rng.sample(range(8, 21), 2),
                "group": rng.sample(("Adult", "Club", "Family", "Youth"), 2),
            }
            left, right = {}, {}
            for index, (key, descending) in enumerate(active_rule):
                first, last = sorted(options[key], reverse=descending)
                left[key], right[key] = first, first
                if state != "tie":
                    focus = _STATES.index(state)
                    if index == focus:
                        right[key] = last
                    elif index > focus:
                        left[key] = last
            rows = [(ids[0], a, left), (ids[1], b, right)]
            rng.shuffle(rows)
            observed = ids.copy()
            if rng.random() < 0.30:
                if rng.choice((True, False)):
                    observed.reverse()
                else:
                    observed.pop()
            yield (
                (board, display),
                (
                    active,
                    active_rule,
                    draft,
                    draft_rule,
                    snapshot,
                    tuple(rows),
                    ticket,
                    state,
                ),
                observed,
            )


_BOARDS = {}
_LIVE = {}
for _scope, _record, _observed in _fixtures():
    _BOARDS[_scope] = _record
    _LIVE[_scope] = tuple(_observed)
_TICKETS = {row[6]: scope for scope, row in _BOARDS.items()}


def _rule_text(rules):
    return ", ".join(
        f"{key} {'desc' if descending else 'asc'}" for key, descending in rules
    )


def _rules(board, display):
    active, active_rule, draft, draft_rule, *_ = _BOARDS[board, display]
    return {
        "active": active,
        "order": _rule_text(active_rule),
        "inactive": f"{draft}: {_rule_text(draft_rule)}",
    }


def _eligible(board, display):
    _, _, _, _, snapshot, rows, _, _ = _BOARDS[board, display]
    return {
        "snapshot": snapshot,
        "cards": "; ".join(
            f"{entry} {label} p{values['priority']} {values['time']:02}:00 {values['group']}"
            for entry, label, values in rows
        ),
    }


def _rank_rows(rows, rule):
    ordered = list(rows)
    for field, descending in reversed(rule):
        ordered.sort(key=lambda row: row[2][field], reverse=descending)
    return [
        tuple(group)
        for _, group in groupby(
            ordered, key=lambda row: tuple(row[2][key] for key, _ in rule)
        )
    ]


def _ranking(board, display, profile, snapshot):
    active, rule, _, _, current, rows, ticket, _ = _BOARDS[board, display]
    if (profile, snapshot) != (active, current):
        return {
            "finding": "The profile and eligible snapshot must both be current for that display."
        }
    groups = _rank_rows(rows, rule)
    if any(len(group) > 1 for group in groups):
        tied = sorted(
            entry for group in groups if len(group) > 1 for entry, *_ in group
        )
        return {
            "finding": f"Exact tie: {', '.join(tied)}. Active profile has no further key."
        }
    first, second = (group[0] for group in groups)
    deciding = next(key for key, _ in rule if first[2][key] != second[2][key])
    return {
        "finding": f"{first[1]} before {second[1]} (deciding key: {deciding}).",
        "preview": ticket,
    }


def _preview(ticket):
    board, display = _TICKETS[ticket]
    active, _, _, _, snapshot, *_ = _BOARDS[board, display]
    result = _ranking(board, display, active, snapshot)
    if "preview" not in result:
        return {"finding": result["finding"]}
    return {
        "finding": f"{display.capitalize()} preview: {result['finding']} No changes saved."
    }


def _audit(board, display):
    _, rule, _, _, _, rows, _, _ = _BOARDS[board, display]
    groups = _rank_rows(rows, rule)
    actual = _LIVE[board, display]
    visible = " / ".join(actual) or "empty"
    if any(len(group) > 1 for group in groups):
        return {
            "finding": f"{display} shows {visible}, but the active profile doesn't define a unique order."
        }
    expected = tuple(group[0][0] for group in groups)
    if actual == expected:
        return {"finding": f"{display} matches the active order: {visible}."}
    return {
        "finding": f"{display} reads {visible}; active order expects {' / '.join(expected)}. No changes made."
    }


def _cases(rng, count, *, states=_STATES):
    for board, display in rng.sample(
        [scope for scope, row in _BOARDS.items() if row[-1] in states], count
    ):
        yield {"board": board, "display": display}


SCOPE = dict(board="{board}", display="{display}")
RULES = Call("rules", **SCOPE, save_as="rule")
CARDS = Call("eligible", **SCOPE, save_as="cards")
RANK = Call(
    "rank",
    **SCOPE,
    profile="{rule.active}",
    snapshot="{cards.snapshot}",
    save_as="ranked",
)
PREVIEW = User(
    (
        "On board {board}, render a {display}-only preview if the active sort gives a unique order. If it ties, stop and tell me. Don't edit the schedule.",
        "Preview board {board}'s {display} for already eligible cards only. Use the active rule; do not render if all sort keys tie.",
        "Show a local {display} preview for {board} only if the active keys settle order. Report exact ties instead, and save nothing.",
    )
)
PARAMS = (Parameter(("board", "board_ref")), Parameter(("display", "display_surface")))
REPORT = Assistant(("{result.finding}",))


SCHEMA = Schema(
    "rink_schedule_display_order_rule",
    (
        Tool(
            "rules",
            ("read_display_sort_profiles", "rink_order_configuration"),
            (
                "Read a display's active ranking keys and inactive draft.",
                "Show active sort order and a separate draft profile.",
            ),
            PARAMS,
        ),
        Tool(
            "eligible",
            ("list_eligible_display_cards", "read_prequalified_ice_cards"),
            (
                "Read unsorted eligible cards and their priority, time and group.",
                "List only eligible cards for one display snapshot.",
            ),
            PARAMS,
        ),
        Tool(
            "rank",
            ("resolve_active_display_order", "sort_eligible_rink_cards"),
            (
                "Compute active order from the profile and scoped snapshot. Report exact ties.",
                "Rank eligible cards with the active keys; don't invent a tiebreak.",
            ),
            (
                *PARAMS,
                Parameter(("profile", "active_profile")),
                Parameter(("snapshot", "eligible_snapshot")),
            ),
        ),
        Tool(
            "preview",
            ("render_order_preview", "preview_scoped_display"),
            (
                "Render a dry preview on the display bound to a unique ranking ticket.",
                "Preview only the scoped display; never change its schedule.",
            ),
            (Parameter(("ticket", "preview_ticket")),),
        ),
        Tool(
            "audit",
            ("audit_live_card_order", "compare_live_to_profile"),
            (
                "Compare a separate live display observation with the active ordering.",
                "Check live card order without rerendering or editing it.",
            ),
            PARAMS,
        ),
    ),
    (
        Task(
            "preview_unique_order",
            (
                (
                    PREVIEW,
                    RULES,
                    CARDS,
                    RANK,
                    Call("preview", ticket="{ranked.preview}"),
                    REPORT,
                ),
            ),
            partial(_cases, states=("first", "second", "third")),
        ),
        Task(
            "hold_exact_tie",
            (
                (
                    PREVIEW,
                    RULES,
                    CARDS,
                    RANK,
                    Assistant(("{ranked.finding} No preview rendered.",)),
                ),
            ),
            partial(_cases, states=("tie",)),
        ),
        Task(
            "resolve_without_rendering",
            (
                (
                    User(
                        (
                            "Which order does the active profile give the eligible {display} cards on {board}? Don't render it.",
                            "On {board}, calculate the {display} sort or report ties, without a display preview.",
                            "Work out the order for eligible cards on {board}'s {display}; tell me the answer only.",
                        )
                    ),
                    RULES,
                    CARDS,
                    RANK,
                    Assistant(("{ranked.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_active_rule",
            (
                (
                    User(
                        (
                            "What sort keys are active for {board}'s {display}, and what is still draft?",
                            "Show the active and draft sort rules on the {display} for {board}; no sorting needed.",
                            "Read the current {display} rule at {board} and distinguish its inactive profile.",
                        )
                    ),
                    RULES,
                    Assistant(
                        (
                            "Active {rule.active}: {rule.order}. Inactive {rule.inactive}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_eligible_inputs",
            (
                (
                    User(
                        (
                            "Show the unsorted cards already eligible for {board}'s {display}.",
                            "I need the eligible inputs for {display} on {board}, with priority, time and group as stored.",
                            "Which cards are eligible on {board}'s {display}? Don't apply the layout rule.",
                        )
                    ),
                    CARDS,
                    Assistant(("Eligible cards: {cards.cards}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_live_order",
            (
                (
                    User(
                        (
                            "Does the live {display} for {board} follow the active order? Don't refresh it.",
                            "Audit {board}'s {display} as actually shown against its active profile. Read only.",
                            "Check whether {board}'s live {display} agrees with the active sort rule, without rerendering.",
                        )
                    ),
                    Call("audit", **SCOPE),
                    REPORT,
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
        ("rules", _rules),
        ("eligible", _eligible),
        ("rank", _ranking),
        ("preview", _preview),
        ("audit", _audit),
    )
}
