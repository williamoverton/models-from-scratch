"""Calculate fictional vote cutoffs without silently assigning unclassified ballots."""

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
    "Fern": (
        "cast",
        1,
        2,
        True,
        "More than half of yes plus no; exclude abstentions and absences.",
    ),
    "Reed": (
        "present",
        2,
        3,
        False,
        "At least two thirds of all present; exclude absences.",
    ),
    "Yew": (
        "seats",
        2,
        3,
        False,
        "At least two thirds of all members, including absences.",
    ),
    "Alder": (
        "present",
        1,
        2,
        True,
        "More than half of all present, including abstentions.",
    ),
}


def _fixtures():
    rng = Random(815728)
    refs = iter(rng.sample(range(1000, 10000), 3 * 360))
    for _ in range(360):
        item, sheet, draft = (str(next(refs)) for _ in range(3))
        rule = rng.choice(tuple(RULES))
        kind = rng.choice(
            (
                "ordinary",
                "ordinary",
                "near cutoff",
                "unknown",
                "abstain",
                "absent",
                "empty",
            )
        )
        absent = rng.randrange(5)
        if kind == "empty":
            counts = (0, 0, 0, absent, 0)
        elif kind == "absent":
            counts = (0, 0, 0, rng.randint(1, 9), 0)
        elif kind == "abstain":
            counts = (0, 0, rng.randint(1, 7), absent, 0)
        elif kind == "unknown":
            counts = (
                rng.randrange(5),
                rng.randrange(4),
                rng.randrange(3),
                absent,
                rng.randint(1, 3),
            )
        elif kind == "near cutoff":
            no = rng.randint(2, 5)
            counts = (rng.choice((no, no + 1, 2 * no)), no, rng.randrange(3), absent, 0)
        else:
            counts = (
                rng.randint(2, 12),
                rng.randint(1, 8),
                rng.randrange(5),
                absent,
                0,
            )
        yield item, sheet, draft, rule, counts, rng.choice(("carried", "lost", "blank"))


ITEMS = {}
SHEETS = {}
DRAFTS = {}
for item, sheet, draft, rule, counts, recorded in _fixtures():
    ITEMS[item] = (sheet, draft, rule)
    SHEETS[sheet] = (rule, counts, draft)
    DRAFTS[draft] = recorded


def _counts(item):
    sheet, _, rule = ITEMS[item]
    _, (yes, no, abstain, absent, unknown), _ = SHEETS[sheet]
    return {
        "sheet": sheet,
        "rule": rule,
        "counts": f"{yes} yes, {no} no, {abstain} abstained, {absent} absent, {unknown} unclassified (present)",
    }


def _rule(rule):
    return f"{RULES[rule][-1]} A zero denominator gives no calculated outcome."


def _span(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def _calculate(sheet):
    rule, (yes, no, abstain, absent, unknown), draft = SHEETS[sheet]
    basis, num, den, strict, _ = RULES[rule]
    results, bases, cutoffs = set(), [], []
    for extra_yes in range(unknown + 1):
        for extra_no in range(unknown - extra_yes + 1):
            if basis == "cast":
                base = yes + no + extra_yes + extra_no
            else:
                base = (
                    yes + no + abstain + unknown + (absent if basis == "seats" else 0)
                )
            bases.append(base)
            if not base:
                results.add("undefined")
                continue
            need = base * num // den + 1 if strict else (base * num + den - 1) // den
            cutoffs.append(need)
            results.add("carried" if yes + extra_yes >= need else "lost")
    if results == {"undefined"}:
        status, detail = "undefined", "zero denominator; no outcome can be calculated"
    else:
        status = next(iter(results)) if len(results) == 1 else "unresolved"
        detail = f"{basis} denominator {_span(bases)}, need {_span(cutoffs)} yes at positive bases; {status}"
        if status == "unresolved":
            detail += " pending ballot classification"
    return {"detail": detail, "status": status, "draft": draft}


def _draft(draft):
    return DRAFTS[draft]


def _check(draft, status):
    recorded = DRAFTS[draft]
    if status in ("undefined", "unresolved"):
        return f"Draft says {recorded}; the tally does not establish a verdict. Leave the draft unchanged."
    if recorded == status:
        return f"The independently entered draft matches the tally ({status})."
    if recorded == "blank":
        return f"The draft is blank; the tally supports {status}."
    return f"Disagreement: draft says {recorded}; the tally supports {status}."


def _cases(rng, count):
    for item in rng.sample(tuple(ITEMS), count):
        _, draft, rule = ITEMS[item]
        yield {"item": item, "draft": draft, "rule": rule}


COUNTS = Call("counts", item="{item}", save_as="ballots")
CALCULATE = Call("calculate", sheet="{ballots.sheet}", save_as="verdict")
SCHEMA = Schema(
    id="board_minutes_abstention_threshold_denominator",
    tools=(
        Tool(
            "counts",
            ("read_ballot_categories", "get_motion_vote_sheet"),
            (
                "Read one item's yes, no, abstention, absence and unclassified counts.",
                "Retrieve the original category totals and tabulation reference.",
            ),
            (Parameter(("item", "item_ref")),),
        ),
        Tool(
            "rule",
            ("read_denominator_rule", "get_cutoff_text"),
            (
                "Show the cutoff and denominator for a named rule.",
                "Fetch rule wording without applying it.",
            ),
            (Parameter(("rule", "rule_name")),),
        ),
        Tool(
            "calculate",
            ("tabulate_vote_outcome", "apply_ballot_threshold"),
            (
                "Apply the sheet's rule and bound outcomes over unclassified ballots.",
                "Calculate the vote base, yes cutoff and status for a tabulation sheet.",
            ),
            (Parameter(("sheet", "tabulation_ref")),),
        ),
        Tool(
            "draft",
            ("read_draft_verdict", "get_minutes_label"),
            (
                "Read the draft's entered outcome without recalculating it.",
                "Return the filed draft label as-is.",
            ),
            (Parameter(("draft", "draft_ref")),),
        ),
        Tool(
            "check",
            ("compare_draft_verdict", "audit_vote_label"),
            (
                "Check the independently entered draft against a computed status; no edits.",
                "Compare a draft's vote label to a calculated outcome or evidence gap.",
            ),
            (
                Parameter(("draft", "draft_ref")),
                Parameter(("status", "computed_outcome")),
            ),
        ),
    ),
    tasks=(
        Task(
            "compute_outcome",
            (
                (
                    User(
                        (
                            "Calculate the vote base, yes cutoff and outcome for item {item}. Don't guess any ballot categories.",
                            "Under the rule filed for item {item}, how many yes votes were needed and did it carry? Include the denominator.",
                            "Work out item {item}'s denominator, threshold and verdict. Flag anything classification could change.",
                        )
                    ),
                    COUNTS,
                    CALCULATE,
                    Assistant(("Under {ballots.rule}: {verdict.detail}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_outcome",
            (
                (
                    User(
                        (
                            "Check item {item}'s draft verdict against the rule and tally. Don't edit it.",
                            "Does the draft outcome for item {item} match what the counts actually establish? Just report.",
                            "Before any change to the minutes, audit the draft vote label for item {item}. Flag uncertainty.",
                        )
                    ),
                    COUNTS,
                    CALCULATE,
                    Call("check", draft="{verdict.draft}", status="{verdict.status}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_counts",
            (
                (
                    User(
                        (
                            "What's on the raw vote sheet for item {item}? No calculation.",
                            "Read the recorded category counts for item {item}, including absences and unclear ballots.",
                            "I need the clerk's raw yes, no, abstention, absence and unclassified totals for item {item}.",
                        )
                    ),
                    COUNTS,
                    Assistant(("Item {item}: {ballots.counts}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_wording",
            (
                (
                    User(
                        (
                            "Quote the denominator and cutoff for rule {rule}.",
                            "Look up rule {rule}. Which members count toward the threshold?",
                            "What does rule {rule} require? Don't apply it to any vote.",
                        )
                    ),
                    Call("rule", rule="{rule}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_draft",
            (
                (
                    User(
                        (
                            "What outcome is written in draft {draft}? Just read it back.",
                            "Read the verdict as entered in minutes draft {draft}; don't check the count yet.",
                            "Give me the existing vote label in draft {draft}, including if it's blank.",
                        )
                    ),
                    Call("draft", draft="{draft}"),
                    Assistant(("Draft {draft}: {result}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "counts": (direct_case, _counts),
    "rule": (direct_case, _rule),
    "calculate": (direct_case, _calculate),
    "draft": (direct_case, _draft),
    "check": (direct_case, _check),
}
