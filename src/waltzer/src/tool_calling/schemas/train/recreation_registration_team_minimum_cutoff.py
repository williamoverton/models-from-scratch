"""Apply an exact team minimum cutoff to a simulated status history."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _count(rows, status, minute):
    return sum(
        (later if later and changed <= minute else first) == status
        for first, start, later, changed in rows
        if start <= minute
    )


def _teams():
    rng = Random("team minimum register")
    refs = rng.sample(range(10000, 99999), 4800)
    teams = {}
    for ref in refs:
        cutoff = 18 * 60 + rng.choice((0, 10, 20, 30, 40, 50))
        minimum = rng.randint(3, 6)
        target = minimum + rng.choice((-1, 0, 1))
        complete = rng.random() < 0.75
        qualifies = rng.choice(("confirmed", "checked-in"))
        rows = [
            (qualifies, cutoff - rng.randint(0, 9), "", 0) for _ in range(target - 1)
        ]
        rows += [
            (qualifies, cutoff, "withdrawn", cutoff + rng.randint(1, 5)),
            ("waitlisted", cutoff - 5, qualifies, cutoff + 1),
            (qualifies, cutoff - 7, "withdrawn", cutoff),
            ("pending", cutoff - rng.randint(0, 8), "", 0),
        ]
        rng.shuffle(rows)
        # The bulletin imports a desk capture that can straddle the cutoff.
        desk_capture = cutoff + rng.choice((-1, 0, 0, 0, 1))
        posted = _count(rows, qualifies, desk_capture)
        if not complete:
            rows.pop(rng.randrange(len(rows)))
        teams[f"TM-{ref}"] = cutoff, minimum, qualifies, complete, rows, posted
    return teams


_TEAMS = _teams()


def _clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _policy(team):
    cutoff, minimum, status, _, _, _ = _TEAMS[team]
    return {"cutoff": _clock(cutoff), "minimum": str(minimum), "status": status}


def _snapshot(team, cutoff):
    minute = int(cutoff[:2]) * 60 + int(cutoff[3:])
    official, minimum, status, complete, rows, _ = _TEAMS[team]
    states = [
        later
        if later and changed <= minute
        else first
        if start <= minute
        else "not yet entered"
        for first, start, later, changed in rows
    ]
    count = states.count(status)
    missing = minute != official or not complete
    return {
        "states": ", ".join(states),
        "count": str(count),
        "coverage": "partial" if missing else "complete",
        "finding": "not established from partial coverage"
        if missing
        else "met"
        if count >= minimum
        else "not met",
    }


def _bulletin(team, cutoff):
    if cutoff != _policy(team)["cutoff"]:
        raise InvalidCombination
    return {"count": str(_TEAMS[team][-1])}


def _compare(tally, bulletin):
    return {"finding": "matches" if tally == bulletin else "differs from"}


def _draft(team, cutoff):
    if _snapshot(team, cutoff)["finding"] != "met":
        raise InvalidCombination
    return {"draft": f"Open registration for {team}", "effect": "draft only"}


def _cases(finding=None, *, coverage=None, apparent_minimum=False):
    candidates = []
    for team, (_, minimum, _, complete, _, _) in _TEAMS.items():
        if coverage is not None and complete != coverage:
            continue
        if finding is not None or apparent_minimum:
            snapshot = _snapshot(team, _policy(team)["cutoff"])
            if finding is not None and snapshot["finding"] != finding:
                continue
            if apparent_minimum and int(snapshot["count"]) < minimum:
                continue
        candidates.append(team)

    def cases(rng, count):
        for team in rng.sample(candidates, count):
            yield {"team": team, "cutoff": _policy(team)["cutoff"]}

    return cases


_TEAM = Parameter(("team", "team_ref"))
_CUTOFF = Parameter(("cutoff", "cutoff_local"))
_POLICY = Call("policy", save_as="rule", team="{team}")
_VERIFY = User(
    (
        "Start with {team}'s posted count for {cutoff} local and verify it against the roster tally.",
        "Pull the bulletin for {team} at {cutoff} local, then compare its tally with the cutoff roster.",
        "Does the posted {cutoff} local count for {team} agree with the rebuilt tally? Read the bulletin first.",
    )
)
_CUT = Call("snapshot", save_as="roster", team="{team}", cutoff="{rule.cutoff}")
_ROSTER = Call("snapshot", save_as="roster", team="{team}", cutoff="{cutoff}")
_BULLETIN = Call("bulletin", save_as="notice", team="{team}", cutoff="{cutoff}")
_DRAFT_REQUEST = User(
    (
        "For {team}, draft an opening notice only if the complete roster met the minimum at the official cutoff. Don't publish.",
        "Use {team}'s cutoff rule. If a complete tally shows enough qualifying entries, draft the opening notice; leave it unpublished.",
        "Check the official cutoff for {team}. I'd like an unpublished opening notice only if the complete count clears the minimum.",
    )
)
_SUMMARY = "At {rule.cutoff} local, {roster.count} were {rule.status}; the minimum was {rule.minimum}. Minimum: {roster.finding}."


SCHEMA = Schema(
    "recreation_registration_team_minimum_cutoff",
    (
        Tool(
            "policy",
            ("team_cutoff_rule", "read_minimum_rule"),
            (
                "Read the inclusive local cutoff, minimum and single qualifying status.",
                "Find the team rule: threshold, exact cutoff and which status to count.",
            ),
            (_TEAM,),
        ),
        Tool(
            "snapshot",
            ("roster_at_cutoff", "count_cutoff_roster"),
            (
                "Rebuild roster states through a local time, inclusive. Report qualifying count and coverage.",
                "Replay roster changes up to and including the local cutoff; count the team's qualifying status.",
            ),
            (_TEAM, _CUTOFF),
        ),
        Tool(
            "bulletin",
            ("posted_cutoff_count", "read_team_bulletin"),
            (
                "Read the separately posted headcount for the team's official local cutoff.",
                "Fetch the cutoff tally from the team bulletin, not the live roster.",
            ),
            (_TEAM, _CUTOFF),
        ),
        Tool(
            "compare",
            ("reconcile_team_counts", "compare_cutoff_tallies"),
            (
                "Compare a complete roster tally with the bulletin tally.",
                "Check numerical agreement between the rebuilt count and the posted count.",
            ),
            (
                Parameter(("tally", "ledger_count")),
                Parameter(("bulletin", "posted_count")),
            ),
        ),
        Tool(
            "draft",
            ("draft_opening_notice", "stage_team_opening"),
            (
                "Create an unpublished opening draft only for a complete, qualifying official snapshot.",
                "Stage a simulated opening notice after the complete cutoff tally meets the rule; never publish.",
            ),
            (_TEAM, _CUTOFF),
        ),
    ),
    (
        Task(
            "draft_if_met",
            (
                (
                    _DRAFT_REQUEST,
                    _POLICY,
                    _CUT,
                    Call(
                        "draft",
                        save_as="opening",
                        team="{team}",
                        cutoff="{rule.cutoff}",
                    ),
                    Assistant((_SUMMARY + ' Unpublished draft: "{opening.draft}."',)),
                ),
            ),
            _cases("met"),
        ),
        Task(
            "draft_below_minimum",
            (
                (
                    _DRAFT_REQUEST,
                    _POLICY,
                    _CUT,
                    Assistant((_SUMMARY + " No opening notice drafted.",)),
                ),
            ),
            _cases("not met"),
        ),
        Task(
            "draft_incomplete",
            (
                (
                    _DRAFT_REQUEST,
                    _POLICY,
                    _CUT,
                    Assistant(
                        (
                            "The partial roster shows {roster.count} entries marked {rule.status} "
                            "at {rule.cutoff} local. That doesn't establish the full tally against "
                            "the minimum of {rule.minimum}. No opening notice drafted.",
                        )
                    ),
                ),
            ),
            _cases("not established from partial coverage", apparent_minimum=True),
        ),
        Task(
            "rules_only",
            (
                (
                    User(
                        (
                            "What's {team}'s official cutoff rule? No roster lookup.",
                            "Give me the qualifying status, threshold and cutoff for {team}.",
                            "Read the cutoff policy for {team}, without counting anybody.",
                        )
                    ),
                    _POLICY,
                    Assistant(
                        (
                            "Count {rule.status} through {rule.cutoff} local, inclusive. Minimum: {rule.minimum}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "roster_only",
            (
                (
                    User(
                        (
                            "Rebuild {team}'s roster at {cutoff} local. Give me the qualifying tally and coverage.",
                            "Show the as-of roster count and whether it's complete for {team}, {cutoff} local.",
                            "Use the roster, not the bulletin: what was {team}'s qualifying count at {cutoff} local? Flag partial coverage.",
                        )
                    ),
                    _ROSTER,
                    Assistant(
                        (
                            "Observed qualifying count: {roster.count}; roster coverage: {roster.coverage}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "verify_bulletin",
            (
                (
                    _VERIFY,
                    _BULLETIN,
                    _ROSTER,
                    Call(
                        "compare",
                        save_as="audit",
                        tally="{roster.count}",
                        bulletin="{notice.count}",
                    ),
                    Assistant(
                        (
                            "The roster tally of {roster.count} {audit.finding} the posted {notice.count}.",
                        )
                    ),
                ),
            ),
            _cases(coverage=True),
        ),
        Task(
            "withhold_partial_verification",
            (
                (
                    _VERIFY,
                    _BULLETIN,
                    _ROSTER,
                    Assistant(
                        (
                            "The bulletin posts {notice.count}, but the roster is "
                            "partial. Its observed {roster.count} can't verify the posted tally.",
                        )
                    ),
                ),
            ),
            _cases(coverage=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "snapshot": (direct_case, _snapshot),
    "bulletin": (direct_case, _bulletin),
    "compare": (direct_case, _compare),
    "draft": (direct_case, _draft),
}
