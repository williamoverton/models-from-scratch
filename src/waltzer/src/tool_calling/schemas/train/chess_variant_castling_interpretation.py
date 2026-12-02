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


EDITIONS = {
    "Sunline": "home gate landing",
    "Nightline": "landing",
    "Crosswind": "gate landing",
}
WINGS = ("sun", "moon")


def _position(board, wing):
    rng = Random(f"position/{board}/{wing}")
    rights = rng.choices(("held", "lost", "?"), weights=(14, 2, 1))[0]
    lane = rng.choices(("clear", "blocked", "?"), weights=(14, 3, 1))[0]
    attacks = {
        cell: rng.choices(("safe", "attacked", "?"), weights=(12, 3, 2))[0]
        for cell in ("home", "gate", "landing")
    }
    facts = f"rights={rights} lane={lane} " + " ".join(
        f"{cell}={value}" for cell, value in attacks.items()
    )
    return {
        "edition": Random(f"edition/{board}").choice(tuple(EDITIONS)),
        "facts": facts,
    }


def _rules(edition):
    return {
        "protect": EDITIONS[edition],
        "always": "held castling rights and a clear lane",
    }


def _interpret(facts, protect):
    observed = dict(entry.split("=", 1) for entry in facts.split())
    required = {
        "rights": "held",
        "lane": "clear",
        **dict.fromkeys(protect.split(), "safe"),
    }
    failures = [
        f"{name}={observed[name]}"
        for name, value in required.items()
        if observed[name] not in (value, "?")
    ]
    if failures:
        return {"verdict": "illegal", "why": ", ".join(failures)}
    missing = [name for name in required if observed[name] == "?"]
    if missing:
        return {
            "verdict": "unresolved",
            "why": f"missing required evidence: {', '.join(missing)}",
        }
    return {"verdict": "legal", "why": "rights, lane and required safety checks pass"}


def _record(board, wing):
    rng = Random(f"scorer/{board}/{wing}")
    return rng.choices(("legal", "illegal", "unresolved"), weights=(4, 4, 2))[0]


def _verify(ruling, recorded):
    return "agrees" if ruling == recorded else "disagrees"


def _cases(rng, count):
    for _ in range(count):
        board = f"C-{rng.randrange(10000, 100000)}"
        wing = rng.choice(WINGS)
        edition = rng.choice(tuple(EDITIONS))
        yield {
            "board": board,
            "wing": wing,
            "edition": edition,
            "facts": _position(board, wing)["facts"],
            "protect": EDITIONS[edition],
        }


BOARD = Parameter(("board", "position_ref"))
WING = Parameter(("wing", "castle_side"))
EDITION = Parameter(("edition", "ruleset"))
FACTS = Parameter(("facts", "observed_checks"))
PROTECT = Parameter(("protect", "required_safe_cells"))
READ_POSITION = Call("position", save_as="pos", board="{board}", wing="{wing}")
READ_RULES = Call("rules", save_as="rule", edition="{pos.edition}")
INTERPRET = Call(
    "interpret", save_as="judgment", facts="{pos.facts}", protect="{rule.protect}"
)
READ_RECORD = Call("record", save_as="recorded", board="{board}", wing="{wing}")

SCHEMA = Schema(
    id="chess_variant_castling_interpretation",
    offer_all_tools=True,
    tools=(
        Tool(
            "position",
            ("read_castling_facts", "inspect_castle_lane"),
            (
                "Read edition, wing rights, lane and attacked cells. '?' means unknown.",
                "Read castling evidence for a board and wing; do not make a move.",
            ),
            (BOARD, WING),
        ),
        Tool(
            "rules",
            ("read_variant_castling_rules", "lookup_castle_protection"),
            (
                "Read which cells must be safe under an edition, plus universal castling requirements.",
                "Read a variant's castle rules for rights, lane and king safety.",
            ),
            (EDITION,),
        ),
        Tool(
            "interpret",
            ("interpret_castling_checks", "rule_on_castle"),
            (
                "Check held rights, clear lane and specified safe cells; report legal, illegal or unresolved.",
                "Rule from supplied evidence and protected cells. A known violation beats missing data. No move.",
            ),
            (FACTS, PROTECT),
        ),
        Tool(
            "record",
            ("read_scorer_castling_note", "lookup_recorded_ruling"),
            (
                "Read the scorer's recorded castle verdict for this board and wing; it may be wrong.",
                "Get the entered castling judgment, without checking the position or moving.",
            ),
            (BOARD, WING),
        ),
        Tool(
            "verify",
            ("compare_castling_verdicts", "check_scorer_ruling"),
            (
                "Compare a rules-based ruling with an independently recorded scorer verdict.",
                "Report whether a calculated castling verdict agrees with the score sheet.",
            ),
            (
                Parameter(("ruling", "rules_verdict")),
                Parameter(("recorded", "scorer_verdict")),
            ),
        ),
    ),
    tasks=(
        Task(
            "inspect_lane",
            (
                (
                    User(
                        (
                            "For {board}'s {wing} wing, what does the position actually show? Don't rule yet.",
                            "Read the castle lane evidence on {board}, {wing} side. Keep unknowns visible.",
                            "List the raw rights, lane and attack checks for {board}'s {wing} wing, no move.",
                        )
                    ),
                    READ_POSITION,
                    Assistant(
                        (
                            "{pos.edition}, {wing} wing: {pos.facts}. A '?' is unknown, not safe.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rules",
            (
                (
                    User(
                        (
                            "What does {edition} require for castling? No specific board.",
                            "Which cells must be safe when castling under {edition}, and what else is required?",
                            "Read the castling rule for the fictional {edition} edition rather than applying a standard chess rule.",
                        )
                    ),
                    Call("rules", edition="{edition}"),
                    Assistant(
                        (
                            "{edition} requires {result.always}. Cells that must be safe: {result.protect}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_record",
            (
                (
                    User(
                        (
                            "What verdict did the scorer write down for {board} on the {wing} side?",
                            "Read the recorded castle ruling for {board}, {wing} wing. Don't recalculate it.",
                            "Quote the score sheet judgment on {board}'s {wing} castle without making a move.",
                        )
                    ),
                    READ_RECORD,
                    Assistant(
                        (
                            "The scorer recorded '{recorded}' for the {wing} wing. That is not a fresh ruling.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_position",
            (
                (
                    User(
                        (
                            "May I castle on {board}'s {wing} wing under its variant rules? Do not make the move.",
                            "Rule on a {wing}-side castle in {board}. Tell me if it's legal, illegal or unresolved; leave it alone.",
                            "Using {board}'s own edition, interpret a castle on the {wing} wing. This is a question, not a move.",
                        )
                    ),
                    READ_POSITION,
                    READ_RULES,
                    INTERPRET,
                    Assistant(
                        (
                            "Castling on the {wing} wing is {judgment.verdict}: {judgment.why}. The board is unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_record",
            (
                (
                    User(
                        (
                            "Does the scorer's note for {board}'s {wing} castle agree with its actual variant conditions? No move.",
                            "Compare the recorded and rules-based castling verdicts for {board}, {wing} wing.",
                            "Audit the {wing} castle entry for {board} against the position and its edition, without touching the board.",
                        )
                    ),
                    READ_RECORD,
                    READ_POSITION,
                    READ_RULES,
                    INTERPRET,
                    Call("verify", ruling="{judgment.verdict}", recorded="{recorded}"),
                    Assistant(
                        (
                            "The scorer wrote '{recorded}' and the rules say '{judgment.verdict}' ({judgment.why}). The record {result}. No move made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "interpret_supplied_facts",
            (
                (
                    User(
                        (
                            "Castle exercise: {facts}. The only protected cells are {protect}. Check held rights and clear lane as usual. What's the ruling?",
                            "For a fictional castle, the evidence is {facts}; require safety on {protect} only, plus held rights and a clear lane. Classify it.",
                            "Apply these castle conditions: held rights, clear lane, safe cells {protect}. Evidence: {facts}. Decide without touching a board.",
                        )
                    ),
                    Call("interpret", facts="{facts}", protect="{protect}"),
                    Assistant(("Verdict: {result.verdict}. Reason: {result.why}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unspecified_wing",
            (
                (
                    User(
                        (
                            "Can you castle for me under {edition}? I haven't picked a wing or given you the position yet.",
                            "I'd like to castle somewhere in this {edition} game. I'm not sure which side or board we mean.",
                            "Help me castle under {edition}, but I can't confirm the board or side yet.",
                        )
                    ),
                    Call("rules", edition="{edition}"),
                    Assistant(
                        (
                            "No move made. {edition} needs {result.always} and safety on {result.protect}. Which board and wing should I check?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "position": (direct_case, _position),
    "rules": (direct_case, _rules),
    "interpret": (direct_case, _interpret),
    "record": (direct_case, _record),
    "verify": (direct_case, _verify),
}
