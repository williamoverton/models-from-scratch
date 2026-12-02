"""Compare three independent bases for similarity between toy-puzzle panels."""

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


def _archive():
    rng = Random(4762)
    spreads, subjects, drawings, keys = {}, {}, {}, {}
    pairs = iter(rng.sample(range(100, 999), 192))
    panels = iter(rng.sample(range(100, 999), 384))
    for _ in range(192):
        spread, left, right = f"D{next(pairs)}", f"P{next(panels)}", f"P{next(panels)}"
        spreads[spread] = (left, right)
        for source in (subjects, drawings, keys):
            first, second = rng.sample(range(1, 13), 2)
            outcome = rng.choice(
                (
                    "same",
                    "same",
                    "different",
                    "different",
                    "left missing",
                    "right missing",
                    "both missing",
                )
            )
            source[left] = (
                None if outcome in ("left missing", "both missing") else first
            )
            source[right] = (
                None
                if outcome in ("right missing", "both missing")
                else first
                if outcome == "same"
                else second
            )
    return spreads, subjects, drawings, keys


SPREADS, SUBJECTS, DRAWINGS, KEYS = _archive()


def _scope(spread):
    left, right = SPREADS[spread]
    return {"left": left, "right": right}


def _compare(source, left, right):
    first, second = source[left], source[right]
    if first is None and second is None:
        return {"relation": "unknown (both records missing)"}
    if first is None or second is None:
        return {
            "relation": f"unknown ({left if first is None else right} record missing)"
        }
    return {"relation": "same" if first == second else "different"}


def _subject(left, right):
    return _compare(SUBJECTS, left, right)


def _drawing(left, right):
    return _compare(DRAWINGS, left, right)


def _answers(left, right):
    return _compare(KEYS, left, right)


def _coverage(panel):
    available = [
        name
        for name, archive in (
            ("subject", SUBJECTS),
            ("composition", DRAWINGS),
            ("sealed key", KEYS),
        )
        if archive[panel] is not None
    ]
    return {"available": ", ".join(available) or "none"}


def _cases(rng, count):
    for spread in rng.sample(tuple(SPREADS), count):
        left, right = SPREADS[spread]
        yield {
            "spread": spread,
            "left": left,
            "right": right,
            "panel": rng.choice((left, right)),
        }


PAIR = (Parameter(("left", "first_panel")), Parameter(("right", "second_panel")))

SCHEMA = Schema(
    id="puzzle_magazine_caption_multi_panel_comparison_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "scope",
            ("read_spread_pair", "find_spread_panels"),
            (
                "Find the exact left and right puzzle panels pinned on a proof spread.",
                "Read the proof's pair of panel references.",
            ),
            (Parameter(("spread", "spread_proof")),),
        ),
        Tool(
            "subject",
            ("compare_panel_subjects", "match_depicted_subject"),
            (
                "Compare depicted subject identity using both panel credit records.",
                "Check whether both panels depict the same particular subject.",
            ),
            PAIR,
        ),
        Tool(
            "drawing",
            ("compare_panel_composition", "match_drawing_layout"),
            (
                "Compare drawing compositions using both panel layout analyses.",
                "Check whether the picture arrangements match, regardless of subject.",
            ),
            PAIR,
        ),
        Tool(
            "answers",
            ("compare_blind_keys", "check_solution_equivalence"),
            (
                "Compare accepted-answer equivalence from two sealed keys without disclosing either.",
                "Check whether the panels have equivalent answers; return no solutions.",
            ),
            PAIR,
        ),
        Tool(
            "coverage",
            ("check_panel_evidence", "list_panel_sources"),
            (
                "List available comparison source types for one panel, without judging a match.",
                "Check which subject, layout and sealed key records exist for the panel.",
            ),
            (Parameter(("panel", "panel_ref")),),
        ),
    ),
    tasks=(
        Task(
            "compare-scoped-panels",
            (
                (
                    User(
                        (
                            "Compare the two panels pinned to spread {spread}: same subject, same composition, same answer? Report each separately and keep the solutions sealed.",
                            "Review {spread}'s panel pair on all three bases: subject identity, drawing arrangement and answer equivalence. Note gaps without quoting solutions.",
                            "For the panels on {spread}, check the subject, layout and answer separately. Give only the comparison outcomes, no answers or edits.",
                        )
                    ),
                    Call("scope", spread="{spread}", save_as="pair"),
                    Call(
                        "subject",
                        left="{pair.left}",
                        right="{pair.right}",
                        save_as="identity",
                    ),
                    Call(
                        "drawing",
                        left="{pair.left}",
                        right="{pair.right}",
                        save_as="composition",
                    ),
                    Call(
                        "answers",
                        left="{pair.left}",
                        right="{pair.right}",
                        save_as="keys",
                    ),
                    Assistant(
                        (
                            "{pair.left} vs {pair.right}: subject {identity.relation}; composition {composition.relation}; answer equivalence {keys.relation}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "subject-only",
            (
                (
                    User(
                        (
                            "Do panels {left} and {right} depict the same particular subject? The drawing arrangement is irrelevant.",
                            "Check depicted subject identity for {left} and {right}, not how either panel is drawn.",
                            "Are {left} and {right} illustrations of the same subject? Leave the answer keys alone.",
                        )
                    ),
                    Call("subject", left="{left}", right="{right}"),
                    Assistant(("Subject identity: {result.relation}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "composition-only",
            (
                (
                    User(
                        (
                            "Compare the composition of panels {left} and {right}; don't infer anything about their answers.",
                            "Is the drawing arranged the same way in {left} and {right}? Check composition only.",
                            "For {left} versus {right}, tell me whether the image layouts match, even if the subjects differ.",
                        )
                    ),
                    Call("drawing", left="{left}", right="{right}"),
                    Assistant(("Drawing composition: {result.relation}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "key-equivalence-only",
            (
                (
                    User(
                        (
                            "Do {left} and {right} accept equivalent answers? Check the keys, but don't tell me the solutions.",
                            "Compare the sealed answer keys of {left} and {right}. Same or different, without giving away the answers?",
                            "I only need the answer-equivalence verdict for {left} versus {right}; do not reveal either answer.",
                        )
                    ),
                    Call("answers", left="{left}", right="{right}"),
                    Assistant(("Answer equivalence: {result.relation}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "coverage-before-substitution",
            (
                (
                    User(
                        (
                            "I might replace a panel later. Check which comparison records exist for {panel}; don't substitute anything yet.",
                            "Before deciding on a replacement for {panel}, find its available comparison sources. No edits.",
                            "Can we even check all three comparison bases for {panel}? Just list the records, without changing the spread.",
                        )
                    ),
                    Call("coverage", panel="{panel}"),
                    Assistant(
                        (
                            "Available for {panel}: {result.available}. Nothing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "scope": (direct_case, _scope),
    "subject": (direct_case, _subject),
    "drawing": (direct_case, _drawing),
    "answers": (direct_case, _answers),
    "coverage": (direct_case, _coverage),
}
