"""Follow the tournament's ordered tie-breaks without filling gaps or naming a winner."""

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


CRITERIA = ("hints", "time", "clean")
LIMITS = {"hints": (0, 7), "time": (60, 180), "clean": (1, 12)}


def _brackets():
    rng = Random(54679)
    for number in rng.sample(range(10000, 99000), 360):
        order = rng.sample(CRITERIA, len(CRITERIA))
        entries, slips = {}, {}
        for criterion in CRITERIA:
            low, high = LIMITS[criterion]
            a = rng.randint(low, high)
            b = a if rng.random() < 0.55 else rng.randint(low, high)
            slips[criterion] = tuple(
                min(high, max(low, value + rng.choice((-1, 0, 0, 0, 1))))
                for value in (a, b)
            )
            recorded = (a, b)
            gap = rng.randrange(5)
            if gap == 0:
                recorded = (a, None)
            elif gap == 1:
                recorded = (None, b)
            entries[criterion] = recorded
        yield f"R{number}", (order, entries, slips)


BRACKETS = dict(_brackets())


def _encode(pairs):
    return "/".join("?" if value is None else str(value) for value in pairs)


def _summarize(entries):
    return " ".join(
        f"{key}:{'missing' if None in pair else 'tied' if pair[0] == pair[1] else 'split'}"
        for key, pair in entries.items()
    )


def _rules(round_ref):
    return {"order": "/".join(BRACKETS[round_ref][0])}


def _progress(round_ref):
    return {"progress": _summarize(BRACKETS[round_ref][1])}


def _entry(round_ref, criterion):
    return {"values": _encode(BRACKETS[round_ref][1][criterion])}


def _next(order, progress):
    states = dict(item.split(":") for item in progress.split())
    for criterion in order.split("/"):
        state = states.get(criterion, "missing")
        if state == "missing":
            return {
                "instruction": f"Obtain the missing {criterion} score(s) first; do not skip it"
            }
        if state == "split":
            return {
                "instruction": f"Stop at {criterion}; it already breaks the tie, so no later criterion applies"
            }
    return {
        "instruction": "No next criterion is listed; the recorded criteria are all tied"
    }


def _verify(official, slip):
    if "?" in official:
        finding = "cannot verify: a ledger value is missing"
    else:
        finding = "A/B values agree" if official == slip else "A/B values differ"
    return {"finding": finding}


def _cases(rng, count):
    for round_ref in rng.sample(tuple(BRACKETS), count):
        order, entries, slips = BRACKETS[round_ref]
        criterion = rng.choice(CRITERIA)
        yield {
            "round_ref": round_ref,
            "criterion": criterion,
            "order": "/".join(order),
            "progress": _summarize(entries),
            "slip": _encode(slips[criterion]),
        }


ROUND = Parameter(("round_ref", "bracket_id"))
CRITERION = Parameter(("criterion", "score_field"))
RULES = Call("rules", save_as="rulecard", round_ref="{round_ref}")
PROGRESS = Call("progress", round_ref="{round_ref}")
ENTRY = Call(
    "entry", save_as="record", round_ref="{round_ref}", criterion="{criterion}"
)

SCHEMA = Schema(
    id="riddle_tournament_tiebreak_sequence",
    offer_all_tools=True,
    tools=(
        Tool(
            "rules",
            ("read_tiebreak_order", "bracket_rulecard"),
            (
                "Read criterion order, first to last.",
                "Get the tournament's official tie-break sequence.",
            ),
            (ROUND,),
        ),
        Tool(
            "progress",
            ("read_tiebreak_progress", "score_ledger_status"),
            (
                "Read tied, split or missing status per criterion, not its order.",
                "Summarize which scores are equal, different or absent.",
            ),
            (ROUND,),
        ),
        Tool(
            "entry",
            ("read_criterion_scores", "ledger_pair_for_criterion"),
            (
                "Read A/B values for one criterion; ? means missing.",
                "Look up both recorded scores for a single tie-break field.",
            ),
            (ROUND, CRITERION),
        ),
        Tool(
            "next",
            ("next_tiebreak_step", "walk_criterion_order"),
            (
                "Walk order (slash-separated) over criterion:status pairs; stop at missing or split. No winner.",
                "Report the next score to obtain, or why no later criterion applies. Advance only through ties.",
            ),
            (
                Parameter(("order", "ordered_criteria")),
                Parameter(("progress", "criterion_statuses")),
            ),
        ),
        Tool(
            "verify",
            ("compare_riddle_score_pairs", "verify_criterion_entry"),
            (
                "Compare ledger A/B values with an independent judge slip; missing ledger data blocks verification.",
                "Audit two A/B score pairs for agreement without editing the ledger.",
            ),
            (Parameter(("official", "ledger_ab")), Parameter(("slip", "judge_ab"))),
        ),
    ),
    tasks=(
        Task(
            "read_rulebook",
            (
                (
                    User(
                        (
                            "What's the official tie-break order for {round_ref}? Don't open the scores.",
                            "Read {round_ref}'s tie-break sequence first to last. I only need the rulecard.",
                            "For {round_ref}, which criteria go in what order? Rules only, no standings.",
                        )
                    ),
                    RULES,
                    Assistant(("Official order, first to last: {rulecard.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_progress",
            (
                (
                    User(
                        (
                            "For {round_ref}, show tied, split or missing status for each criterion. Don't choose a next step.",
                            "What does the {round_ref} ledger show as equal, unequal or incomplete? Status only.",
                            "Read score completeness and ties for {round_ref}. I don't need the tie-break order.",
                        )
                    ),
                    PROGRESS,
                    Assistant(("Ledger status: {result.progress}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "single_criterion",
            (
                (
                    User(
                        (
                            "Pull up the A/B scores for {criterion} in {round_ref}. Don't fill in blanks.",
                            "For {round_ref}, what values are recorded for {criterion} for A and B? No tie-break decision.",
                            "Read the {criterion} row for {round_ref}, A then B. Leave any missing values marked.",
                        )
                    ),
                    ENTRY,
                    Assistant(
                        ("{criterion}, A/B: {record.values} (? means missing).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "step_from_supplied_evidence",
            (
                (
                    User(
                        (
                            "Main score tied. Order: {order}. Evidence: {progress}. Only say what criterion to check next, or why to stop. Never skip missing data.",
                            "Use {order} in that order. Criterion statuses: {progress}. Advance through ties only. What's the next check, if any? Don't name a winner.",
                            "Here's the tie-break order, {order}, and score log, {progress}. Stop on missing data or a split; tell me the next step only.",
                        )
                    ),
                    Call("next", order="{order}", progress="{progress}"),
                    Assistant(("{result.instruction}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "step_from_bracket",
            (
                (
                    User(
                        (
                            "Main score is tied at {round_ref}. Use the official order and ledger to tell me only the next criterion to check, or why there isn't one.",
                            "Check {round_ref}'s rulecard and scores. We advance only on a tied criterion. Which score is needed next, if any? No winner.",
                            "For {round_ref}, follow the official tie-break order. Report the first missing criterion, or stop at a split. Don't post a result.",
                        )
                    ),
                    RULES,
                    PROGRESS,
                    Call(
                        "next",
                        save_as="step",
                        order="{rulecard.order}",
                        progress="{result.progress}",
                    ),
                    Assistant(("{step.instruction}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_score_slip",
            (
                (
                    User(
                        (
                            "My judge slip for {round_ref} has {criterion} A/B scores {slip}. Compare with the ledger; no corrections.",
                            "Check the {criterion} row in {round_ref} against my separately recorded A/B pair {slip}. Does it match?",
                            "For {round_ref}, verify the {criterion} ledger entry using judge slip A/B {slip}. Keep any discrepancy unresolved.",
                        )
                    ),
                    ENTRY,
                    Call("verify", official="{record.values}", slip="{slip}"),
                    Assistant(
                        (
                            "Ledger A/B: {record.values}; judge slip: {slip}. Check: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_unpublished_order",
            (
                (
                    User(
                        (
                            "The officials haven't published an order for {round_ref}. Read the ledger statuses, but don't suggest the next criterion.",
                            "For {round_ref}, the order isn't confirmed. Show which criteria are tied, split or missing while we wait; no result.",
                            "Read the score-status ledger for {round_ref}. We don't have a confirmed rulecard, so don't advance the tie-break.",
                        )
                    ),
                    PROGRESS,
                    Assistant(
                        (
                            "Ledger status: {result.progress}. Confirm the official order before taking another step.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "rules": (direct_case, _rules),
    "progress": (direct_case, _progress),
    "entry": (direct_case, _entry),
    "next": (direct_case, _next),
    "verify": (direct_case, _verify),
}
