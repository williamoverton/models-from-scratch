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


EFFECTS = (
    "Echo Bell",
    "Fog Toll",
    "Cinder Gift",
    "Lantern Tax",
    "Tide Vow",
    "Reed Pact",
)
SEATS = ("Amber", "Ivory", "Jade", "Violet")
RULES = {"Ash": "resume", "Mist": "priority", "Fern": "priority", "Salt": "resume"}


def _stack(table):
    rng = Random(f"stack/{table}")
    pending, suspended = rng.sample(EFFECTS, 2)
    window = rng.choice(("open", "closed", "closed"))
    return {
        "window": window,
        "waiting": pending if window == "open" else "none",
        "suspended": rng.choice((suspended, suspended, "none")),
        "timing_card": rng.choice(tuple(RULES)),
        "next_seat": rng.choice(SEATS),
    }


def _timing(card):
    return {"closed_policy": RULES[card], "open_policy": "resolve top reaction"}


def _ruling(window, waiting, suspended, policy, seat):
    if window == "open":
        return {
            "step": f"resolve {waiting}",
            "basis": "the reaction window is still open",
        }
    if policy == "resume" and suspended != "none":
        return {
            "step": f"resume {suspended}",
            "basis": "the closed-window rule resumes a paused effect",
        }
    return {
        "step": f"give priority to {seat}",
        "basis": "the window is closed and no effect resumes under this rule",
    }


def _published(table):
    rng = Random(f"panel/{table}")
    # This is the panel's own cached announcement, not a rendering of the live ruling.
    kind = rng.choice(("resolve", "resume", "priority"))
    if kind == "priority":
        return f"give priority to {rng.choice(SEATS)}"
    return f"{kind} {rng.choice(EFFECTS)}"


def _compare(expected, published):
    return {"finding": "agrees" if expected == published else "disagrees"}


def _cases(rng, count):
    for _ in range(count):
        yield {
            "table": f"T-{rng.randrange(0x10000, 0x100000):05X}",
            "card": rng.choice(tuple(RULES)),
        }


TABLE = Parameter(("table", "table_ref"))
CARD = Parameter(("card", "timing_card"))
READ_STACK = Call("stack", save_as="stack", table="{table}")
READ_TIMING = Call("timing", save_as="rule", card="{stack.timing_card}")
RULE_NEXT = Call(
    "rule",
    save_as="ruling",
    window="{stack.window}",
    waiting="{stack.waiting}",
    suspended="{stack.suspended}",
    policy="{rule.closed_policy}",
    seat="{stack.next_seat}",
)

SCHEMA = Schema(
    id="board_game_turn_interruption",
    offer_all_tools=True,
    tools=(
        Tool(
            "stack",
            ("read_effect_stack", "inspect_paused_turn"),
            (
                "Read a table's reaction window, effects, timing card and next eligible seat.",
                "Inspect pending and paused effects and the priority cursor. Read-only.",
            ),
            (TABLE,),
        ),
        Tool(
            "timing",
            ("read_timing_card", "lookup_window_rule"),
            (
                "Read a timing card's open- and closed-window policies.",
                "Look up what this card says to do before and after the reaction window closes.",
            ),
            (CARD,),
        ),
        Tool(
            "panel",
            ("read_announced_step", "read_priority_panel"),
            (
                "Read what the table's display announces. It can lag behind play.",
                "Get the published next-step text, not an official ruling.",
            ),
            (TABLE,),
        ),
        Tool(
            "rule",
            ("interpret_next_step", "rule_on_interruption"),
            (
                "Evaluate the supplied stack and closed-window policy; do not advance play.",
                "Work out the next step from window, top reaction, suspended effect, policy and seat.",
            ),
            (
                Parameter(("window", "window_state")),
                Parameter(("waiting", "top_reaction")),
                Parameter(("suspended", "paused_effect")),
                Parameter(("policy", "closed_policy")),
                Parameter(("seat", "next_seat")),
            ),
        ),
        Tool(
            "compare",
            ("compare_ruling_to_panel", "audit_turn_announcement"),
            (
                "Compare an independently derived next step with the published announcement.",
                "Check whether the requested ruling and the actual panel text agree.",
            ),
            (
                Parameter(("expected", "derived_step")),
                Parameter(("published", "panel_step")),
            ),
        ),
    ),
    tasks=(
        Task(
            "inspect_stack",
            (
                (
                    User(
                        (
                            "Read the stack at {table}. Which reaction is on top and which effect is suspended?",
                            "At {table}, what is waiting in the reaction window and what is paused? Don't rule yet.",
                            "Give me the live window and effect entries at {table}, not the display announcement.",
                        )
                    ),
                    READ_STACK,
                    Assistant(
                        (
                            "Window: {stack.window}. Top reaction: {stack.waiting}. Suspended effect: {stack.suspended}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_card",
            (
                (
                    User(
                        (
                            "What's the timing text on the {card} card? Don't look at a live turn.",
                            "Under {card}, what happens with an open reaction window and what policy applies once it shuts?",
                            "Look up the {card} timing card, both window states please.",
                        )
                    ),
                    Call("timing", card="{card}"),
                    Assistant(
                        (
                            "Open: {result.open_policy}. Closed: {result.closed_policy} policy.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_display",
            (
                (
                    User(
                        (
                            "What is the display at {table} actually announcing? No ruling needed.",
                            "Quote {table}'s next-step panel, even if it might be stale.",
                            "Read the published next step for {table}, not what should happen under the rules.",
                        )
                    ),
                    Call("panel", table="{table}"),
                    Assistant(
                        (
                            "The panel says: {result}. That is the displayed announcement, not a ruling.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_next",
            (
                (
                    User(
                        (
                            "After that interruption at {table}, what should happen next under its timing card? Don't advance play.",
                            "Use {table}'s stack and timing rule to decide between resolving a reaction, resuming, or passing priority.",
                            "At {table}, tell me what goes next by the rules. Leave the turn where it is.",
                        )
                    ),
                    READ_STACK,
                    READ_TIMING,
                    RULE_NEXT,
                    Assistant(
                        (
                            "The next step is to {ruling.step}: {ruling.basis}. I have not advanced the turn.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_display",
            (
                (
                    User(
                        (
                            "At {table}, does the display agree with the timing ruling? Compare without advancing.",
                            "Audit the next-step announcement for {table} against the live stack and its timing card.",
                            "Check whether {table}'s panel is right, using the stack and rules as separate evidence.",
                        )
                    ),
                    Call("panel", save_as="panel", table="{table}"),
                    READ_STACK,
                    READ_TIMING,
                    RULE_NEXT,
                    Call("compare", expected="{ruling.step}", published="{panel}"),
                    Assistant(
                        (
                            "Rules: {ruling.step}. Panel: {panel}. The panel {result.finding} with the ruling. Nothing advanced.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unclear_advance",
            (
                (
                    User(
                        (
                            "Can you move {table} along? I'm not sure which effect or whose turn it is.",
                            "Someone wanted {table} advanced, but I don't know which action they approved. Can you help?",
                            "Sort out the interruption at {table}. I haven't confirmed what should actually be done.",
                        )
                    ),
                    READ_STACK,
                    Assistant(
                        (
                            "The window is {stack.window}; top reaction: {stack.waiting}; suspended effect: {stack.suspended}. I haven't advanced play. Do you want a timing ruling first?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "stack": (direct_case, _stack),
    "timing": (direct_case, _timing),
    "panel": (direct_case, _published),
    "rule": (direct_case, _ruling),
    "compare": (direct_case, _compare),
}
