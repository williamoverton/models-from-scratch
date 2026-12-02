"""Resolve fictional divided motions without treating a vote on one clause as a vote on another."""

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


RULES = {
    "Beryl": (
        1,
        2,
        True,
        False,
        "More than half of yes plus no; abstentions excluded.",
    ),
    "Larch": (
        2,
        3,
        False,
        False,
        "At least two thirds of yes plus no; abstentions excluded.",
    ),
    "Mica": (
        3,
        4,
        False,
        True,
        "At least three quarters of all present, including abstentions.",
    ),
}


def _fixtures():
    rng = Random(682741)
    refs = iter(rng.sample(range(1000, 10000), 5 * 360))
    for _ in range(360):
        motion, bundle, division, other, draft = (str(next(refs)) for _ in range(5))
        clauses = rng.choice(
            (("Access", "Hours"), ("Rates", "Waiver"), ("Signs", "Lighting"))
        )
        rule = rng.choice(tuple(RULES))
        # Include counts that separate the rules, not just counts on which all agree.
        tallies = [
            rng.choice(
                (
                    (5, 3, 0),
                    (6, 2, 2),
                    (6, 3, 2),
                    (8, 4, 0),
                    (5, 5, 1),
                    (3, 6, 1),
                    (9, 2, 1),
                    (6, 2, 0),
                )
            )
            for _ in clauses
        ]
        if rng.random() < 0.27:
            tallies[rng.randrange(len(tallies))] = None
        # The clerk's draft is a separately recorded source, not an alias for the results.
        draft_labels = tuple(rng.choice(("carried", "lost", "blank")) for _ in clauses)
        indexed = rng.random() < 0.5
        yield (
            motion,
            bundle,
            division,
            other,
            draft,
            clauses,
            rule,
            tallies,
            draft_labels,
            indexed,
        )


MOTIONS = {}
DIVISIONS = {}
BUNDLES = {}
DRAFTS = {}
for (
    motion,
    bundle,
    division,
    other,
    draft,
    clauses,
    rule,
    tallies,
    draft_labels,
    indexed,
) in _fixtures():
    links = tuple(
        key if tally is not None or indexed else None
        for key, tally in zip((division, other), tallies)
    )
    MOTIONS[motion] = (bundle, clauses, links)
    BUNDLES[bundle] = (clauses, links, rule, draft)
    for clause, key, tally in zip(clauses, links, tallies):
        if key is not None:
            DIVISIONS[key] = (clause, tally)
    DRAFTS[draft] = tuple(zip(clauses, draft_labels))


def _index(motion):
    bundle, clauses, links = MOTIONS[motion]
    return {
        "bundle": bundle,
        "split": "; ".join(
            f"{clause}: {key or 'no division entry'}"
            for clause, key in zip(clauses, links)
        ),
    }


def _division(division):
    clause, tally = DIVISIONS[division]
    if tally is None:
        return f"{clause}: division entered; tally missing."
    yes, no, abstained = tally
    return f"{clause}: {yes} yes, {no} no, {abstained} abstained."


def _rule(rule):
    return RULES[rule][-1]


def _assess(bundle):
    clauses, links, rule, draft = BUNDLES[bundle]
    num, den, strict, include_abstentions, _ = RULES[rule]
    findings = []
    shown = []
    for clause, key in zip(clauses, links):
        tally = DIVISIONS[key][1] if key is not None else None
        if tally is None:
            findings.append(f"{clause}=unresolved")
            shown.append(f"{clause}: {'tally' if key else 'division'} missing")
            continue
        yes, no, abstained = tally
        base = yes + no + (abstained if include_abstentions else 0)
        needed = base * num // den + 1 if strict else (base * num + den - 1) // den
        outcome = "carried" if yes >= needed else "lost"
        findings.append(f"{clause}={outcome}")
        shown.append(f"{clause}: {outcome} ({yes}/{base}, need {needed})")
    return {
        "outcomes": "; ".join(shown),
        "labels": ",".join(findings),
        "draft": draft,
        "rule": rule,
    }


def _compare(draft, labels):
    computed = dict(label.split("=", 1) for label in labels.split(","))
    notes = []
    for clause, recorded in DRAFTS[draft]:
        observed = computed[clause]
        if observed == "unresolved":
            note = f"unverified (draft: {recorded}; division evidence incomplete)"
        elif recorded == "blank":
            note = f"draft blank; record supports {observed}"
        elif recorded != observed:
            note = f"mismatch: draft {recorded}, record {observed}"
        else:
            note = f"matches ({observed})"
        notes.append(f"{clause}: {note}")
    return "; ".join(notes)


def _cases(rng, count):
    motions = tuple(MOTIONS)
    for motion in rng.sample(motions, count):
        bundle, _, links = MOTIONS[motion]
        yield {
            "motion": motion,
            "division": rng.choice(tuple(key for key in links if key is not None)),
            "rule": BUNDLES[bundle][2],
        }


INDEX = Call("index", motion="{motion}", save_as="split_record")
ASSESS = Call("assess", bundle="{split_record.bundle}", save_as="findings")
SCHEMA = Schema(
    id="board_minutes_divided_motion_outcome",
    tools=(
        Tool(
            "index",
            ("get_motion_split", "find_clause_divisions"),
            (
                "List the clause-to-division links and vote bundle for a motion.",
                "Read the divided-motion index, including unlinked clauses.",
            ),
            (Parameter(("motion", "motion_ref")),),
        ),
        Tool(
            "division",
            ("read_division_tally", "get_recorded_count"),
            (
                "Read raw counts for one division number.",
                "Retrieve the clerk's tally entry, even if blank.",
            ),
            (Parameter(("division", "division_ref")),),
        ),
        Tool(
            "rule",
            ("get_division_threshold", "read_voting_rule"),
            (
                "Read a named rule's denominator and cutoff.",
                "Show the threshold wording for a rule code.",
            ),
            (Parameter(("rule", "rule_code")),),
        ),
        Tool(
            "assess",
            ("resolve_clause_votes", "compute_divided_outcomes"),
            (
                "Compute each clause's outcome from the vote bundle and its rule.",
                "Apply the bundle's threshold separately to its recorded divisions.",
            ),
            (Parameter(("bundle", "vote_bundle")),),
        ),
        Tool(
            "compare",
            ("check_clause_draft", "compare_minute_labels"),
            (
                "Compare computed clause labels with the separate minutes draft.",
                "Check a draft against verified or unresolved clause labels; do not edit.",
            ),
            (
                Parameter(("draft", "draft_ref")),
                Parameter(("labels", "computed_labels")),
            ),
        ),
    ),
    tasks=(
        Task(
            "resolve_split",
            (
                (
                    User(
                        (
                            "Which clauses of motion {motion} actually carried? Apply the recorded rule; leave gaps unresolved.",
                            "Resolve the split vote on motion {motion}, clause by clause. Don't fill missing counts.",
                            "Tell me the outcome of each clause in motion {motion} using its division records and cutoff.",
                        )
                    ),
                    INDEX,
                    ASSESS,
                    Assistant(("Under {findings.rule}: {findings.outcomes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_draft",
            (
                (
                    User(
                        (
                            "Compare the draft minutes for motion {motion} with the division outcomes. No edits.",
                            "Do the draft labels for split motion {motion} hold up against the recorded votes and its rule?",
                            "Audit motion {motion} in the draft against the clause votes; flag gaps and disagreements only.",
                        )
                    ),
                    INDEX,
                    ASSESS,
                    Call(
                        "compare", draft="{findings.draft}", labels="{findings.labels}"
                    ),
                    Assistant(("Draft check: {result}. No edits made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "list_links",
            (
                (
                    User(
                        (
                            "Which division numbers are linked to motion {motion}? Just give me the index.",
                            "Find the division links for each clause of {motion}; don't resolve the vote.",
                            "I need the split index for motion {motion}, including any unlinked clauses.",
                        )
                    ),
                    INDEX,
                    Assistant(("{split_record.split}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_tally",
            (
                (
                    User(
                        (
                            "Give me just the recorded tally for division {division}.",
                            "What numbers did the clerk enter for division {division}? No ruling needed.",
                            "Read division {division} as filed; say if the counts are blank.",
                        )
                    ),
                    Call("division", division="{division}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "explain_rule",
            (
                (
                    User(
                        (
                            "Read the vote threshold wording for rule {rule}.",
                            "Under rule {rule}, what counts toward the base and what fraction is needed?",
                            "Look up rule {rule}; I only need the denominator and cutoff, not a motion outcome.",
                        )
                    ),
                    Call("rule", rule="{rule}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "division": (direct_case, _division),
    "rule": (direct_case, _rule),
    "assess": (direct_case, _assess),
    "compare": (direct_case, _compare),
}
