"""Compare hypothetical margin corrections without changing board-league tables."""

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


def _games():
    rng = Random(402403)
    bundles = rng.sample(range(1000, 9999), 240)
    for ref, bundle in zip(rng.sample(range(1000, 9999), 240), bundles, strict=True):
        first, second = rng.sample(("Elm", "Kite", "Moth", "Loom", "Fern", "Reed"), 2)
        cap = rng.randint(2, 6)
        baseline = rng.randint(-12, 12), rng.randint(-12, 12)
        margins = rng.sample(range(-12, 13), 2)
        scores = []
        for margin in margins:
            low = rng.randint(0, 6)
            scores.append((low + max(0, margin), low + max(0, -margin)))
        if rng.randrange(5) == 0:
            scores[1] = None
        # A separate saved worksheet may have used the uncapped score gap for A.
        posted = (
            margins[0] if rng.choice((True, False)) else max(-cap, min(cap, margins[0]))
        )
        yield (
            f"G{ref}",
            (
                (first, second),
                cap,
                baseline,
                f"K{bundle}",
                tuple(scores),
                (baseline[0] + posted, baseline[1] - posted),
            ),
        )


GAMES = dict(_games())


def _rule(match):
    return {"cap": GAMES[match][1]}


def _baseline(match):
    sides, _, totals, _, _, _ = GAMES[match]
    return {
        "totals": ", ".join(
            f"{team} {total:+d}" for team, total in zip(sides, totals, strict=True)
        )
    }


def _proposals(match):
    sides, _, _, bundle, scores, _ = GAMES[match]
    choices = "; ".join(
        f"{code}: {score[0]}–{score[1]}" if score else f"{code}: not filed"
        for code, score in zip("AB", scores, strict=True)
    )
    return {"bundle": bundle, "choices": f"{' / '.join(sides)} (in order): {choices}"}


def _impact(cap, baseline, score):
    margin = max(-cap, min(cap, score[0] - score[1]))
    return margin, (baseline[0] + margin, baseline[1] - margin)


def _projection(match, bundle):
    sides, cap, baseline, filed_bundle, scores, _ = GAMES[match]
    if bundle != filed_bundle:
        raise ValueError("proposal bundle doesn't belong to match")
    notes, orders = [], []
    for code, score in zip("AB", scores, strict=True):
        if score is None:
            continue
        delta, (first, second) = _impact(cap, baseline, score)
        leader = sides[0] if first > second else sides[1] if second > first else "tie"
        notes.append(
            f"{code}: {delta:+d}/{-delta:+d} → {first:+d}/{second:+d} ({leader})"
        )
        orders.append(leader)
    if len(orders) < 2:
        conclusion = "Only A can be projected: B has no filed score, so the order across A and B is unknown."
    elif orders[0] == orders[1]:
        conclusion = f"Capped differential gives the same order ({orders[0]})."
    else:
        conclusion = "The order by capped differential changes."
    return {
        "deltas_totals": f"{'/'.join(sides)}: " + "; ".join(notes),
        "conclusion": conclusion,
    }


def _audit(match, expected):
    filed = _pair(GAMES[match][5])
    return {
        "filed": filed,
        "finding": "matches" if filed == expected else "differs from",
    }


def _pair(totals):
    return f"{totals[0]:+d}/{totals[1]:+d}"


def _cases(rng, count):
    for ref in rng.sample(tuple(GAMES), count):
        sides, cap, baseline, _, scores, _ = GAMES[ref]
        yield {
            "match": ref,
            "sides": "/".join(sides),
            "expected": _pair(_impact(cap, baseline, scores[0])[1]),
        }


MATCH = Parameter(("match", "fixture"))
PROPOSALS = Call("proposals", match="{match}", save_as="options")

SCHEMA = Schema(
    "board_league_score_cap_opponent_effect",
    tools=(
        Tool(
            "rule",
            ("match_margin_cap", "look_up_score_limit"),
            ("Read the signed margin cap.", "Get the per-match differential limit."),
            (MATCH,),
        ),
        Tool(
            "baseline",
            ("pre_match_margins", "table_excluding_fixture"),
            (
                "Read both teams' totals excluding this match.",
                "Show the unaffected differential totals.",
            ),
            (MATCH,),
        ),
        Tool(
            "proposals",
            ("read_score_options", "correction_bundle"),
            (
                "List the filed alternatives and bundle key.",
                "Find proposed corrections without adopting them.",
            ),
            (MATCH,),
        ),
        Tool(
            "projection",
            ("compare_capped_alternatives", "model_both_margins"),
            (
                "Project both sides of each filed option and compare order.",
                "Model capped two-team totals across a correction bundle.",
            ),
            (MATCH, Parameter(("bundle", "option_key"))),
        ),
        Tool(
            "audit",
            ("check_first_option_totals", "compare_saved_margin_pair"),
            (
                "Compare expected A totals to the saved worksheet.",
                "Audit signed totals for proposal A in side order.",
            ),
            (MATCH, Parameter(("expected", "expected_pair"))),
        ),
    ),
    tasks=(
        Task(
            "rule",
            (
                (
                    User(
                        (
                            "What margin limit applies to {match}?",
                            "Read the point-differential cap for {match}.",
                            "Before doing any calculations, show the signed cap for {match}.",
                        )
                    ),
                    Call("rule", match="{match}"),
                    Assistant(("Clamp each signed contribution to ±{result.cap}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "baseline",
            (
                (
                    User(
                        (
                            "Show the two totals with {match} excluded.",
                            "What's the unaffected differential for both sides of {match}?",
                            "Give me the pre-correction differential totals without {match}.",
                        )
                    ),
                    Call("baseline", match="{match}"),
                    Assistant(("Without this match: {result.totals}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "options",
            (
                (
                    User(
                        (
                            "What corrected scores are on file for {match}? Don't pick one.",
                            "List the alternative score reports for {match} as filed.",
                            "Show which options were submitted for {match}; skip any what-if math.",
                        )
                    ),
                    PROPOSALS,
                    Assistant(("{options.choices}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "invariance",
            (
                (
                    User(
                        (
                            "For {match}, compare options A and B. Give both teams' capped margins where possible and say if their differential rank is invariant.",
                            "Would A and B leave the teams in the same order by capped differential for {match}? Show effects on both sides; flag any missing score.",
                            "Dry-run score options A and B for {match}. Show both teams' capped margin effects and say whether the order holds. Don't update anything.",
                        )
                    ),
                    PROPOSALS,
                    Call("projection", match="{match}", bundle="{options.bundle}"),
                    Assistant(
                        (
                            "Capped changes → totals: {result.deltas_totals}. {result.conclusion}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Compare {match} option A's saved worksheet with my expected {sides} totals, {expected}.",
                            "For {match} A, does the saved tally match {expected} in {sides} order?",
                            "Read-only check for {match}: compare the filed A pair to {expected} ({sides}).",
                        )
                    ),
                    Call("audit", match="{match}", expected="{expected}"),
                    Assistant(
                        (
                            "The saved {sides} pair for A is {result.filed}; it {result.finding} {expected}.",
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
        ("rule", _rule),
        ("baseline", _baseline),
        ("proposals", _proposals),
        ("projection", _projection),
        ("audit", _audit),
    )
}
