"""Render board-league result facts without inferring them from scores or status."""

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


POLICIES = {
    "wall": ("Not played", "Draw", "Award to {side}"),
    "bulletin": ("Awaiting play", "Level on play", "Ruling: {side}"),
    "archive": ("No game", "Played tie", "Granted to {side}"),
}
FACTS = ("unplayed", "played draw", "awarded")


def _label(policy, fact, side):
    return POLICIES[policy][FACTS.index(fact)].format(side=side)


def _records():
    rng = Random(402402)
    for ref in rng.sample(range(1000, 9999), 240):
        sides = rng.sample(("Elm", "Kite", "Moth", "Loom", "Fern", "Reed"), 2)
        posted_policy, other_policy = rng.sample(tuple(POLICIES), 2)
        fact = rng.choice(FACTS)
        side = rng.choice(sides) if fact == "awarded" else "—"
        # The queue is a separately captured older import, not the computed preview.
        queued_fact = fact if rng.randrange(3) else rng.choice(FACTS)
        queued_side = rng.choice(sides) if queued_fact == "awarded" else "—"
        yield (
            f"G{ref}",
            (
                fact,
                side,
                rng.choice(("0–0", "1–1", "2–2")),
                rng.choice(("open", "closed", "entered")),
                posted_policy,
                other_policy,
                _label(posted_policy, queued_fact, queued_side),
            ),
        )


RECORDS = dict(_records())


def _report(match):
    fact, side, score, state, posted_policy, _, _ = RECORDS[match]
    detail = f"{fact} to {side}" if fact == "awarded" else fact
    return {
        "report": f"Official: {detail}; import: {score}, {state}.",
        "panel": posted_policy,
    }


def _policies(match):
    _, _, _, _, first, second, _ = RECORDS[match]
    return {
        "views": "; ".join(f"{p}: {' / '.join(POLICIES[p])}" for p in (first, second))
    }


def _preview(match, view):
    fact, side, _, _, first, second, _ = RECORDS[match]
    if view not in (first, second):
        raise ValueError("view not authorized for this match")
    return {"text": _label(view, fact, side)}


def _queue(match):
    return {"saved": RECORDS[match][6]}


def _compare(match, expected):
    saved = _queue(match)["saved"]
    return {
        "saved": saved,
        "finding": "matches" if saved == expected else "does not match",
    }


def _cases(rng, count):
    for ref in rng.sample(tuple(RECORDS), count):
        yield {"match": ref}


MATCH = Parameter(("match", "game"))
REPORT = Call("report", match="{match}", save_as="sheet")
PREVIEW = Call("preview", match="{match}", view="{sheet.panel}", save_as="label")

SCHEMA = Schema(
    "board_league_unplayed_result_display_semantics",
    tools=(
        Tool(
            "report",
            ("result_fact", "read_match_sheet"),
            (
                "Read official facts and panel binding.",
                "Show reporter outcome, import and assigned panel.",
            ),
            (MATCH,),
        ),
        Tool(
            "policies",
            ("match_views", "allowed_result_labels"),
            (
                "List eligible views and their label rules.",
                "See the result display policies available to a match.",
            ),
            (MATCH,),
        ),
        Tool(
            "preview",
            ("preview_result_label", "format_official_result"),
            (
                "Render a match label in a named view.",
                "Dry-run a view using the official result fact.",
            ),
            (MATCH, Parameter(("view", "policy"))),
        ),
        Tool(
            "queue",
            ("saved_panel_label", "read_display_queue"),
            ("Read the saved result label.", "See existing assigned-panel queue text."),
            (MATCH,),
        ),
        Tool(
            "compare",
            ("check_queued_label", "compare_panel_text"),
            (
                "Compare expected text to the saved queue.",
                "Check a supplied label against the panel queue.",
            ),
            (MATCH, Parameter(("expected", "fresh_label"))),
        ),
    ),
    tasks=(
        Task(
            "official_fact",
            (
                (
                    User(
                        (
                            "What outcome was actually reported for {match}?",
                            "I don't trust the import status for {match}; read the official fact.",
                            "Show the match sheet for {match}, not the panel wording.",
                        )
                    ),
                    REPORT,
                    Assistant(("{sheet.report}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_panel",
            (
                (
                    User(
                        (
                            "Preview the official result on {match}'s assigned panel.",
                            "How would the assigned panel label {match} using the actual result fact?",
                            "Render a dry-run label for {match} in its assigned view.",
                        )
                    ),
                    REPORT,
                    PREVIEW,
                    Assistant(("The {sheet.panel} preview reads ‘{label.text}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unknown_view",
            (
                (
                    User(
                        (
                            "I need another label for {match}, but don't know which view to use. What are my policy options?",
                            "Before rendering {match} anywhere, show my view choices.",
                            "Don't pick a view for {match} yet; list which result policies I can use.",
                        )
                    ),
                    Call("policies", match="{match}"),
                    Assistant(
                        (
                            "Label order is unplayed / played draw / awarded: {result.views}. Choose a view before previewing.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "queued_text",
            (
                (
                    User(
                        (
                            "What is currently queued for {match}, even if it's wrong?",
                            "Show just the existing panel label for {match}.",
                            "Read the saved wording for {match}; don't regenerate it.",
                        )
                    ),
                    Call("queue", match="{match}"),
                    Assistant(("Saved: ‘{result.saved}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_queue",
            (
                (
                    User(
                        (
                            "Check {match}'s saved label against a fresh rendering for its assigned panel.",
                            "Does the existing queue for {match} match the official fact formatted for its panel?",
                            "Verify {match}'s queued wording against the assigned view; don't replace it.",
                        )
                    ),
                    REPORT,
                    PREVIEW,
                    Call("compare", match="{match}", expected="{label.text}"),
                    Assistant(
                        (
                            "Saved ‘{result.saved}’ {result.finding} fresh ‘{label.text}’. Nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("report", _report),
        ("policies", _policies),
        ("preview", _preview),
        ("queue", _queue),
        ("compare", _compare),
    )
}
