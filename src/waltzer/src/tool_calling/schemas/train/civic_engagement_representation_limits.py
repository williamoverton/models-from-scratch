"""Describe fictional consultation participation without inferring population opinion."""

from dataclasses import dataclass
from functools import partial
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


GROUPS = ("garden members", "stallholders", "shift volunteers")


@dataclass(frozen=True)
class Segment:
    respondents: frozenset[int]
    reached_on_roster: int
    roster_size: int | None


@dataclass(frozen=True)
class Round:
    segments: dict[str, Segment]
    published_count: int
    intake: str


def _distinct_count(groups):
    return len(set().union(*groups))


def _rounds():
    rng = Random(69821)
    for number in rng.sample(range(10000, 99999), 360):
        earlier_counts = {group: rng.randrange(5, 35) for group in GROUPS}
        transcription_error = rng.choice((0, 0, 0, -2, 1))
        # Every group draws from the same round-local ID pool: tags can overlap.
        membership_rng = Random(f"engagement/respondents/{number}")
        pool = range(max(earlier_counts.values()) + 15)
        earlier_groups = []
        segments = {}
        for group, baseline in earlier_counts.items():
            distinct = baseline + rng.choice((-2, -1, 0, 0, 0, 1, 2))
            matched = rng.randint(distinct // 2, distinct)
            roster = rng.randint(matched, matched + 40) if rng.random() < 0.65 else None
            members = membership_rng.sample(pool, max(baseline, distinct))
            earlier_groups.append(frozenset(members[:baseline]))
            segments[group] = Segment(frozenset(members[:distinct]), matched, roster)
        # The handout freezes the earlier observation and may also contain a transcription error.
        published = _distinct_count(earlier_groups) + transcription_error
        yield (
            f"E{number}",
            Round(
                segments,
                published,
                rng.choice(("drop-in table", "open web form", "reply postcards")),
            ),
        )


ROUNDS = dict(_rounds())


def tally(round_ref):
    segments = ROUNDS[round_ref].segments
    return {
        "total": _distinct_count(s.respondents for s in segments.values()),
        "breakdown": "; ".join(
            f"{group} {len(s.respondents)}" for group, s in segments.items()
        ),
    }


def coverage(round_ref, group):
    segment = ROUNDS[round_ref].segments[group]
    count = len(segment.respondents)
    if segment.roster_size is None:
        return {
            "finding": f"{count} distinct respondents tagged {group}; no verified roster denominator"
        }
    ratio = f"{segment.reached_on_roster}/{segment.roster_size}"
    return {
        "ratio": ratio,
        "finding": f"{ratio} roster members responded; {count} total tagged {group}",
    }


def design(round_ref):
    return {
        "channel": ROUNDS[round_ref].intake,
        "selection": "voluntary",
        "population_sample": "none",
    }


def save(round_ref, group, ratio):
    if coverage(round_ref, group).get("ratio") != ratio:
        return {"status": "not saved: no matching verified roster figure"}
    return {
        "note": f"{group}: {ratio} roster members responded. Participation only; not a measure of opinion."
    }


def audit(round_ref):
    entry = ROUNDS[round_ref]
    handout = entry.published_count
    register = _distinct_count(s.respondents for s in entry.segments.values())
    return {
        "handout": handout,
        "register": register,
        "finding": "match" if handout == register else "mismatch",
    }


def cases(rng, count, *, roster=None):
    keys = [
        (key, group)
        for key, entry in ROUNDS.items()
        for group, segment in entry.segments.items()
        if roster is None or (segment.roster_size is not None) == roster
    ]
    for round_ref, group in rng.sample(keys, count):
        yield {"round_ref": round_ref, "group": group}


ROUND = Parameter(("round_ref", "engagement_round"))
GROUP = Parameter(("group", "roster_group"))
MEASURE = User(
    (
        "Check roster participation for {group} in {round_ref}. No edits and no population extrapolation.",
        "What coverage can we report for {group} in {round_ref}? Check for a verified denominator before any write.",
        "For {round_ref}, assess how many of the {group} roster responded. Just check the evidence for now.",
    )
)
COVERAGE_CALL = Call(
    "coverage", save_as="measured", round_ref="{round_ref}", group="{group}"
)
COVERAGE_REPLY = Assistant(("{measured.finding}. That's participation, not opinion.",))
APPROVAL = User(
    (
        "Save a participation note only if there's a verified fraction. Otherwise read the collection method without saving.",
        "I approve saving the roster fraction if it is supported. If there's no denominator, just look up recruitment.",
        "Record that group's observed coverage only if verified. If you can't, leave notes untouched and check how replies were gathered.",
    )
)
DESIGN_CALL = Call("design", round_ref="{round_ref}")


SCHEMA = Schema(
    id="civic_engagement_representation_limits",
    offer_all_tools=True,
    tools=(
        Tool(
            "tally",
            ("count_engagement_respondents", "read_distinct_response_counts"),
            (
                "Read unique respondent counts by overlapping group tag and deduplicated overall.",
                "Count each respondent once overall and once in each tagged group; no population estimates.",
            ),
            (ROUND,),
        ),
        Tool(
            "coverage",
            ("measure_roster_coverage", "read_group_participation"),
            (
                "Check one group's roster-member respondents and verified roster size, if available.",
                "Read group counts and roster fraction only where the denominator is verified.",
            ),
            (ROUND, GROUP),
        ),
        Tool(
            "design",
            ("read_collection_design", "lookup_recruitment_limits"),
            (
                "Read intake channel, selection method and population sampling design.",
                "Check how responses were gathered and whether they support population inference.",
            ),
            (ROUND,),
        ),
        Tool(
            "save",
            ("save_roster_participation_note", "record_verified_coverage"),
            (
                "With approval, save a verified numerator/denominator for the named roster only.",
                "Record the supported roster fraction without drawing a population conclusion.",
            ),
            (ROUND, GROUP, Parameter(("ratio", "roster_fraction"))),
        ),
        Tool(
            "audit",
            ("audit_engagement_handout", "compare_printed_and_registered_counts"),
            (
                "Compare printed respondent count to the current register's distinct count.",
                "Check the saved handout against the independent register tally without edits.",
            ),
            (ROUND,),
        ),
    ),
    tasks=(
        Task(
            "verified_note",
            (
                (
                    MEASURE,
                    COVERAGE_CALL,
                    COVERAGE_REPLY,
                    APPROVAL,
                    Call(
                        "save",
                        round_ref="{round_ref}",
                        group="{group}",
                        ratio="{measured.ratio}",
                    ),
                    Assistant(("Saved: {result.note}",)),
                ),
            ),
            partial(cases, roster=True),
        ),
        Task(
            "no_denominator",
            (
                (
                    MEASURE,
                    COVERAGE_CALL,
                    COVERAGE_REPLY,
                    APPROVAL,
                    DESIGN_CALL,
                    Assistant(
                        (
                            "Nothing saved. Collection: {result.selection}, via {result.channel}; no population sample.",
                        )
                    ),
                ),
            ),
            partial(cases, roster=False),
        ),
        Task("coverage_only", ((MEASURE, COVERAGE_CALL, COVERAGE_REPLY),), cases),
        Task(
            "distinct_counts",
            (
                (
                    User(
                        (
                            "How many distinct people replied in {round_ref}, overall and by group? Just counts.",
                            "Give me the respondent tally for {round_ref} by group tag and in total; don't turn it into shares.",
                            "For {round_ref}, report actual distinct replies by group and overall, not a population estimate.",
                        )
                    ),
                    Call("tally", round_ref="{round_ref}"),
                    Assistant(
                        (
                            "{result.total} distinct respondents overall. By group tag (tags can overlap): {result.breakdown}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "population_claim_check",
            (
                (
                    User(
                        (
                            "Could we say this reflects the whole town? Check the recruitment design in {round_ref}; don't issue a finding on public opinion.",
                            "For {round_ref}, look up collection and explain whether I can generalize to all residents.",
                            "Check how {round_ref} recruited respondents before we claim their views represent the town. Read only.",
                        )
                    ),
                    DESIGN_CALL,
                    Assistant(
                        (
                            "The {result.channel} was {result.selection}; population sample: {result.population_sample}. Describe respondents only, not the town's views.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "audit_handout",
            (
                (
                    User(
                        (
                            "Compare {round_ref}'s printed respondent count against the current register. No changes.",
                            "Has the handout for {round_ref} got the same distinct-person total as the register? Report both.",
                            "Audit the published count for {round_ref} against the independent register tally; don't correct it.",
                        )
                    ),
                    Call("audit", round_ref="{round_ref}"),
                    Assistant(
                        (
                            "Handout: {result.handout}; register: {result.register}. {result.finding}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "tally": (direct_case, tally),
    "coverage": (direct_case, coverage),
    "design": (direct_case, design),
    "save": (direct_case, save),
    "audit": (direct_case, audit),
}
