"""Assess fictional roster membership on the date specified by fixture rules."""

from datetime import date, timedelta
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


def _records():
    """Generate fixture calendars, dated member histories, and independent desk rulings."""
    rng = Random(29042)
    clubs = ("Kites", "Pines", "Terns", "Moths", "Ferns", "Loons", "Hares")
    calendars, histories, filings = {}, {}, {}
    player_codes = rng.sample(range(1000, 9999), 640)
    for serial, member_code in zip(rng.sample(range(1000, 9999), 640), player_codes):
        fixture, member = f"F{serial}", f"P{member_code}"
        original = date(2025, 3, 1) + timedelta(days=rng.randrange(85))
        actual = original + timedelta(days=rng.randrange(1, 13))
        basis = rng.choice(("original", "played"))
        cutoff = original if basis == "original" else actual
        source, target, opponent = rng.sample(clubs, 3)
        team = rng.choice((source, target))
        kind = rng.choice(("approved", "approved", "approved", "rejected", "missing"))
        effective = cutoff + timedelta(days=rng.choice((-3, -1, 0, 1, 4)))
        request_day = min(original, effective) - timedelta(days=rng.randrange(2, 6))
        calendars[fixture] = (original, actual, basis, member, team, opponent)
        histories[member] = (
            None if kind == "missing" else source,
            target,
            kind,
            effective,
            request_day,
        )
        # A paper desk ruling may use a different date or misread the rejection as approval.
        desk_day = rng.choice((cutoff, cutoff, original, actual))
        if kind == "missing":
            desk_status = rng.choice(("unknown", "unknown", "eligible", "ineligible"))
        else:
            applied = (
                kind == "approved" or rng.random() < 0.18
            ) and effective <= desk_day
            desk_status = (
                "eligible" if team == (target if applied else source) else "ineligible"
            )
        filings[fixture, member, team] = desk_status
    return calendars, histories, filings


CALENDARS, HISTORIES, FILINGS = _records()


def _calendar(fixture):
    """Read the actual and initially scheduled playing dates."""
    original, actual, _, _, team, opponent = CALENDARS[fixture]
    return {
        "original": original.isoformat(),
        "played": actual.isoformat(),
        "pairing": f"{team} vs {opponent}",
    }


def _policy(fixture):
    """Read the governing cutoff for the given fixture, not a generic date rule."""
    original, actual, basis, *_ = CALENDARS[fixture]
    cutoff, other_day = (
        (original, actual) if basis == "original" else (actual, original)
    )
    return {
        "basis": basis,
        "cutoff": cutoff.isoformat(),
        "other_date": other_day.isoformat(),
        "rule": "Club must match on the cutoff; approved moves apply from the effective date inclusive.",
    }


def _history(member):
    """Read the dated roster ledger without deciding fixture eligibility."""
    source, target, kind, effective, requested = HISTORIES[member]
    if kind == "missing":
        return {"entries": "Baseline and transfer ledger missing."}
    if kind == "rejected":
        entry = f"{source} baseline; move to {target} requested {requested}, rejected (proposed {effective})."
    else:
        entry = f"{source} baseline; move to {target} filed {requested}, approved effective {effective}."
    return {"entries": entry}


def _eligibility(member, club, cutoff):
    """Project only approved transfers up to and including the cutoff."""
    source, target, kind, effective, _ = HISTORIES[member]
    day = date.fromisoformat(cutoff)
    if source is None:
        return {"status": "unknown", "basis": "No usable membership history."}
    if kind == "approved" and effective <= day:
        enrolled, evidence = target, f"Approved move to {target} effective {effective}."
    elif kind == "approved":
        enrolled, evidence = (
            source,
            f"Still at {source}; approved move starts {effective}.",
        )
    else:
        enrolled, evidence = (
            source,
            f"Still at {source}; proposed move to {target} was rejected.",
        )
    return {
        "status": "eligible" if enrolled == club else "ineligible",
        "basis": evidence,
    }


def _desk(fixture, member, club, reviewed):
    """Compare the claimed review with the desk's separately filed disposition."""
    filed = FILINGS[fixture, member, club]
    return {
        "filed": filed,
        "comparison": "agrees" if filed == reviewed else "disagrees",
    }


def _cases(rng, count):
    """Sample match and player codes independently of outcome patterns."""
    for fixture in rng.sample(tuple(CALENDARS), count):
        _, _, _, member, club, _ = CALENDARS[fixture]
        yield {"fixture": fixture, "member": member, "club": club}


FIXTURE = Parameter(("fixture", "match_ref"))
MEMBER = Parameter(("member", "player_code"))
CLUB = Parameter(("club", "team"))
POLICY = Call("policy", fixture="{fixture}", save_as="rule")
REVIEW = Call(
    "eligibility",
    member="{member}",
    club="{club}",
    cutoff="{rule.cutoff}",
    save_as="review",
)
SCHEMA = Schema(
    id="league_roster_eligibility_effective_fixture",
    offer_all_tools=True,
    tools=(
        Tool(
            "calendar",
            ("read_fixture_dates", "get_match_calendar"),
            (
                "Read initial and actual playing dates.",
                "Check the schedule and reschedule record.",
            ),
            (FIXTURE,),
        ),
        Tool(
            "policy",
            ("get_roster_cutoff", "read_fixture_rule"),
            (
                "Read the fixture's roster rule and cutoff.",
                "Find which playing date controls membership.",
            ),
            (FIXTURE,),
        ),
        Tool(
            "history",
            ("read_member_transfers", "get_roster_history"),
            (
                "Read baseline membership and transfer decisions.",
                "Look up dated club moves, including rejections.",
            ),
            (MEMBER,),
        ),
        Tool(
            "eligibility",
            ("assess_membership", "review_roster_at_cutoff"),
            (
                "Assess club eligibility as of a specified date.",
                "Apply the dated membership ledger to a club.",
            ),
            (MEMBER, CLUB, Parameter(("cutoff", "as_of"))),
        ),
        Tool(
            "desk",
            ("compare_roster_filing", "audit_desk_eligibility"),
            (
                "Compare reviewed eligibility with the filed desk ruling.",
                "Check the separate desk entry against a review.",
            ),
            (FIXTURE, MEMBER, CLUB, Parameter(("reviewed", "review_status"))),
        ),
    ),
    tasks=(
        Task(
            "eligibility",
            (
                (
                    User(
                        (
                            "Was {member} eligible for {club} in {fixture} under its roster cutoff? Don't register anyone.",
                            "Could {member} represent {club} at {fixture}? Check the fixture-specific date, not today's roster.",
                            "Assess roster eligibility only: {member}, {club}, {fixture}. Leave it open if the history is missing.",
                        )
                    ),
                    POLICY,
                    REVIEW,
                    Assistant(
                        (
                            "{review.status} for {club} on {rule.cutoff} ({rule.basis} date). {review.basis}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "desk_audit",
            (
                (
                    User(
                        (
                            "Check the desk ruling for {member} with {club} in {fixture} against the effective-date ledger.",
                            "Does the desk agree with a fresh roster review of {member} for {club} at {fixture}?",
                            "Compare the filed status for {fixture}, {club}, {member} with the applicable membership history. No edits.",
                        )
                    ),
                    POLICY,
                    REVIEW,
                    Call(
                        "desk",
                        fixture="{fixture}",
                        member="{member}",
                        club="{club}",
                        reviewed="{review.status}",
                        save_as="audit",
                    ),
                    Assistant(
                        (
                            "Ledger: {review.status} on {rule.cutoff}. Desk: {audit.filed}; it {audit.comparison} with the review.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dates",
            (
                (
                    User(
                        (
                            "When was {fixture} meant to be played, and when was it actually played?",
                            "For {fixture}, pull both fixture dates only, not the roster cutoff.",
                            "Give me the original and played dates in the calendar for {fixture}.",
                        )
                    ),
                    Call("calendar", fixture="{fixture}"),
                    Assistant(
                        ("{result.original} originally; played {result.played}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "date_rule",
            (
                (
                    User(
                        (
                            "Which playing date controls roster eligibility for {fixture}? Just the rule.",
                            "Find the governing date and cutoff for {fixture}, without checking a member.",
                            "What cutoff does the membership rule use for {fixture}?",
                        )
                    ),
                    POLICY,
                    Assistant(("The {rule.basis} date, {rule.cutoff}. {rule.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "transfer_ledger",
            (
                (
                    User(
                        (
                            "Read the transfer history for {member}; no fixture assessment.",
                            "What roster moves are recorded for {member}, including any rejected proposal?",
                            "Tell me what's on the member ledger for {member}, not whether they can play.",
                        )
                    ),
                    Call("history", member="{member}"),
                    Assistant(("{result.entries}",)),
                ),
            ),
            _cases,
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "calendar": _calendar,
        "policy": _policy,
        "history": _history,
        "eligibility": _eligibility,
        "desk": _desk,
    }.items()
}
