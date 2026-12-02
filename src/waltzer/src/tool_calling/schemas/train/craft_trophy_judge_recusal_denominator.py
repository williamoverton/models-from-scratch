"""Separate eligibility, ballot completeness and panel quorum in a read-only judging preview."""

from fractions import Fraction
import random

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


def _records():
    rng = random.Random(3629)
    for serial, ticket in zip(
        rng.sample(range(10_000, 100_000), 320), rng.sample(range(10_000, 100_000), 320)
    ):
        panel, slip = f"p{serial}", f"b{ticket}"
        center, gap = rng.randint(73, 92), rng.randint(2, 6)
        # Templates vary scored and present counts independently. The nominal counts are
        # what the clerk recorded; edits to the ballot ledger need not be on that card.
        scores, nominal_present, nominal_scored = rng.choice(
            (
                ((center - gap, center + gap), 2, 2),
                ((center - gap, center + gap, None), 3, 2),
                ((center - gap, center + gap, center + 1), 3, 3),
                ((center - gap, center + gap, center, None), 4, 3),
                ((center - gap, center + gap, center, center), 4, 4),
                ((None, None), 2, 0),
            )
        )
        seats = [("eligible present", score) for score in scores]
        seats.extend(
            (
                ("recused", rng.choice((None, rng.randint(68, 98)))),
                ("absent", rng.choice((None, rng.randint(68, 98)))),
            )
        )
        rng.shuffle(seats)
        minimum = rng.choice((2, 3, 4))
        card_mean = (
            rng.choice((str(center), str(center), str(center + 1)))
            if nominal_scored
            else "undefined"
        )
        card_present = nominal_present + rng.choice((0, 0, 0, 1))
        card_scored = (
            nominal_scored + rng.choice((0, 0, 0, -1)) if nominal_scored else 0
        )
        yield panel, (slip, minimum, seats, (card_present, card_scored, card_mean))


_PANELS = dict(_records())
_SLIPS = {record[0]: record[2] for record in _PANELS.values()}


def _charter(panel):
    slip, minimum, *_ = _PANELS[panel]
    return {
        "ballots": slip,
        "minimum": minimum,
        "rule": "Quorum counts eligible present seats; mean uses their recorded ballots only.",
    }


def _roster(panel):
    _, _, seats, _ = _PANELS[panel]
    return {
        "seats": "; ".join(
            f"{seat}: {status}" for seat, (status, _) in zip("ABCDEF", seats)
        )
    }


def _ballots(ballots):
    return {
        "scores": "; ".join(
            f"{seat}: {score if score is not None else 'blank'}"
            for seat, (_, score) in zip("ABCDEF", _SLIPS[ballots])
        )
    }


def _card(panel):
    present, scored, mean = _PANELS[panel][-1]
    return {"present": present, "scored": scored, "mean": mean}


def _mean(panel, ballots):
    expected, minimum, seats, _ = _PANELS[panel]
    if ballots != expected:
        return {"error": "wrong ballot folio"}
    eligible = [score for status, score in seats if status == "eligible present"]
    scored = [score for score in eligible if score is not None]
    present, count = len(eligible), len(scored)
    missing = present - count
    return {
        "present": present,
        "scored": count,
        "mean": str(Fraction(sum(scored), count)) if count else "undefined",
        "missing": missing,
        "minimum": minimum,
        "quorum": "met" if present >= minimum else "not met",
        "complete": "provisional"
        if missing and count
        else "unavailable"
        if not count
        else "complete",
        "exclusions": ", ".join(
            f"{seat} {status}"
            for seat, (status, _) in zip("ABCDEF", seats)
            if status != "eligible present"
        ),
    }


def _cases(rng, count):
    for panel in rng.sample(sorted(_PANELS), count):
        ballots = _PANELS[panel][0]
        calc, card = _mean(panel, ballots), _card(panel)
        yield {
            "panel": panel,
            "ballots": ballots,
            "check": "agrees"
            if all(calc[key] == observed for key, observed in card.items())
            else "disagrees",
            "decision": "Both gates clear for a score worksheet."
            if calc["quorum"] == "met" and not calc["missing"]
            else "Do not finalize the score worksheet.",
        }


SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("charter", _charter),
        ("roster", _roster),
        ("ballots", _ballots),
        ("card", _card),
        ("mean", _mean),
    )
}
PANEL = Parameter(("panel", "judging_panel"))
BALLOTS = Parameter(("ballots", "ballot_folio"))
CHARTER = Call("charter", panel="{panel}", save_as="charter")
CARD = Call("card", panel="{panel}", save_as="card")
MEAN = Call("mean", panel="{panel}", ballots="{charter.ballots}", save_as="mean")

SCHEMA = Schema(
    id="craft_trophy_judge_recusal_denominator",
    tools=(
        Tool(
            "charter",
            ("panel_charter", "judge_quorum_rule"),
            (
                "Read panel minimum and ballot folio.",
                "Find quorum terms and the governing score folio.",
            ),
            (PANEL,),
        ),
        Tool(
            "roster",
            ("judge_attendance", "conflict_roster"),
            (
                "Read seat attendance and recusals.",
                "Distinguish eligible, absent and recused seats.",
            ),
            (PANEL,),
        ),
        Tool(
            "ballots",
            ("ballot_marks", "raw_panel_scores"),
            (
                "Read raw marks and blanks without filtering.",
                "Inspect the unfiltered ballot folio.",
            ),
            (BALLOTS,),
        ),
        Tool(
            "card",
            ("clerk_count_card", "recorded_judge_summary"),
            (
                "Read the clerk's counts and mean.",
                "Show independent clerk transcription, not live calculation.",
            ),
            (PANEL,),
        ),
        Tool(
            "mean",
            ("eligible_mean_preview", "panel_score_arithmetic"),
            (
                "Compute the exact eligible mean and quorum separately.",
                "Read panel and folio together; preview means and completeness.",
            ),
            (PANEL, BALLOTS),
        ),
    ),
    tasks=(
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "For {panel}, preview the exact eligible mean and quorum separately. Is its score worksheet ready? No awards.",
                            "Check {panel}: exclude recusals and absences, count missing eligible ballots separately, and tell me if the worksheet can be finalized. Don't change it.",
                            "Can {panel} clear the minimum and completeness gates? Give the exact mean of eligible marks so far; this is read-only.",
                        )
                    ),
                    CHARTER,
                    MEAN,
                    Assistant(
                        (
                            "{mean.exclusions}. {mean.present} eligible present; minimum {mean.minimum} {mean.quorum}. {mean.scored} scored, {mean.missing} missing; exact mean {mean.mean} ({mean.complete}). {decision}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_card",
            (
                (
                    User(
                        (
                            "Compare {panel}'s clerk card with the live eligible count, scored count and exact mean. No corrections.",
                            "Does the clerk's summary for {panel} agree with the charter and ballot ledger? Compare both counts and the mean.",
                            "Reconcile the card for {panel} with actual eligible ballots; I need differences, not an updated record.",
                        )
                    ),
                    CARD,
                    CHARTER,
                    MEAN,
                    Assistant(
                        (
                            "The card {check}. Eligible present / scored / mean: card {card.present} / {card.scored} / {card.mean}; ledger {mean.present} / {mean.scored} / {mean.mean} ({mean.complete}). No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "minimum_rule",
            (
                (
                    User(
                        (
                            "What's the charter's minimum for {panel}, and does an eligible present judge with a blank ballot count toward it?",
                            "Read the quorum rule for {panel}; I only need the minimum and what gets counted.",
                            "For {panel}, explain the charter's quorum denominator versus the score denominator, without computing a score.",
                        )
                    ),
                    CHARTER,
                    Assistant(("Minimum: {charter.minimum}. {charter.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "attendance",
            (
                (
                    User(
                        (
                            "For {panel}, which seats were recused, which were absent, and which were present and eligible? No ballot lookup.",
                            "Read the attendance and conflict roster for {panel}; don't infer eligibility from recorded marks.",
                            "Before we have scoring clearance, give me only the seat statuses on {panel}.",
                        )
                    ),
                    Call("roster", panel="{panel}", save_as="roster"),
                    Assistant(
                        ("Roster: {roster.seats}. No scoring or award action taken.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_marks",
            (
                (
                    User(
                        (
                            "Read raw marks from {ballots}, blanks included. Don't calculate a mean.",
                            "Show the unfiltered marks by seat in ballot folio {ballots}; don't infer eligibility.",
                            "I only need a transcription of {ballots} including empty slots, not awards or a panel decision.",
                        )
                    ),
                    Call("ballots", ballots="{ballots}", save_as="marks"),
                    Assistant(
                        (
                            "Raw folio: {marks.scores}. These marks don't establish eligibility.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
