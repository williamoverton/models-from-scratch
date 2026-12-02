"""Resolve swatch ballots across all allowed treatments of disputed votes."""

from itertools import product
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

LABELS = ("Flax", "Fern", "Moss", "Slate", "Clay", "Dune", "Pearl", "Mist")
# Denominator, threshold numerator/denominator, inclusive threshold, co-winners.
RULES = {
    "Oak": ("votes", 1, 2, True, True),
    "Elm": ("votes", 1, 2, False, False),
    "Ash": ("submitted", 1, 3, True, False),
    "Beech": ("eligible", 1, 3, False, True),
    "Birch": ("submitted", 1, 2, True, True),
    "Pine": ("eligible", 2, 5, True, False),
}
DENOMINATORS = {
    "votes": "valid choices",
    "submitted": "valid choices + abstentions",
    "eligible": "all eligible",
}


def _fixtures():
    rng = Random(918)
    sheets, receipts, disputes = {}, {}, {}
    for i, number in enumerate(rng.sample(range(10_000), 900)):
        labels = tuple(rng.sample(LABELS, 3))
        first, second, third = rng.randint(1, 6), rng.randint(0, 6), rng.randint(0, 3)
        if i % 4 == 0:
            second = first
        elif i % 4 == 1:
            second = first - 1
        votes = (first, second, third)
        abstain = rng.randrange(4)
        challenged = tuple(rng.choices(range(3), k=i % 3))
        rule = rng.choice(tuple(RULES))
        eligible = sum(votes) + abstain + len(challenged) + rng.randrange(4)
        box = f"B{number:04}"
        receipt = f"R{rng.getrandbits(36):09x}"
        sheets[box] = (labels, votes, abstain, challenged, eligible, rule, receipt)
        check = list(votes)
        if rng.random() < 0.36:
            check[rng.randrange(3)] += rng.choice((1, 2))
        receipts[receipt] = (labels, check)
        reasons = ("signature unclear", "mark unclear", "duplicate entry under review")
        disputes[box] = tuple(
            (labels[pick], rng.choice(reasons)) for pick in challenged
        )
    return sheets, receipts, disputes


SHEETS, RECEIPTS, DISPUTES = _fixtures()


def _display(labels, counts):
    return ", ".join(f"{label}:{n}" for label, n in zip(labels, counts, strict=True))


def _sheet(box):
    labels, votes, abstain, challenged, eligible, rule, receipt = SHEETS[box]
    return {
        "votes": _display(labels, votes),
        "abstain": abstain,
        "disputed": ", ".join(labels[pick] for pick in challenged) or "none",
        "eligible": eligible,
        "rule": rule,
        "receipt": receipt,
    }


def _rules(rule):
    denominator, num, den, inclusive, co_winners = RULES[rule]
    op = ">=" if inclusive else ">"
    tie = "qualifying leaders share" if co_winners else "tied leaders do not win"
    return {
        "criterion": f"Top count; {op}{num}/{den} of {DENOMINATORS[denominator]}; {tie}. "
        "Each disputed vote can count as marked or be void."
    }


def _turnout(box):
    _, votes, abstain, challenged, eligible, _, _ = SHEETS[box]
    return {
        "submitted": sum(votes) + abstain + len(challenged),
        "eligible": eligible,
        "abstained": abstain,
    }


def _receipt(receipt):
    return {"votes": _display(*RECEIPTS[receipt])}


def _flags(box):
    return {
        "flags": "; ".join(f"{label}: {reason}" for label, reason in DISPUTES[box])
        or "none"
    }


def _outcomes(sheet):
    labels, votes, abstain, challenged, eligible, rule, _ = sheet
    denominator, num, den, inclusive, co_winners = RULES[rule]
    worlds = []
    for accepted in product((False, True), repeat=len(challenged)):
        counts = list(votes)
        for pick, valid in zip(challenged, accepted, strict=True):
            counts[pick] += valid
        total = {
            "votes": sum(counts),
            "submitted": sum(counts) + abstain,
            "eligible": eligible,
        }[denominator]
        top = max(counts)
        leaders = {
            label for label, count in zip(labels, counts, strict=True) if count == top
        }
        margin = top * den - total * num
        if top == 0 or margin < 0 or (margin == 0 and not inclusive):
            worlds.append((set(), "threshold not met"))
        elif len(leaders) > 1 and not co_winners:
            worlds.append((set(), "tie blocks award"))
        else:
            worlds.append((leaders, "award"))
    definite = set.intersection(*(winners for winners, _ in worlds))
    possible = set.union(*(winners for winners, _ in worlds))
    reasons = sorted({reason for _, reason in worlds if reason != "award"})
    groups = (definite, possible - definite, set(labels) - possible)
    return {
        "winners": ", ".join(sorted(groups[0])) or "none",
        "pending": ", ".join(sorted(groups[1])) or "none",
        "out": ", ".join(sorted(groups[2])) or "none",
        "no_award": ", ".join(reasons) or "not possible",
    }


def _cases(rng, count):
    for box in rng.sample(tuple(SHEETS), count):
        sheet = SHEETS[box]
        labels, votes, _, _, _, rule, receipt = sheet
        changes = [
            f"{label} ({a} vs {b})"
            for label, a, b in zip(labels, votes, RECEIPTS[receipt][1], strict=True)
            if a != b
        ]
        audit = (
            "Journal vs receipt differs: " + ", ".join(changes) + "."
            if changes
            else "Confirmed counts match the clerk receipt."
        )
        yield {"box": box, "rule": rule, "audit": audit, **_outcomes(sheet)}


BOX = Parameter(("box", "ballot_ref"))
RULE = Parameter(("rule", "rule_key"))
SHEET = Call("sheet", box="{box}")
SCHEMA = Schema(
    id="paint_swatch_journal_comparison_ballot_denominator",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("swatch_ballot_sheet", "read_comparison_votes"),
            (
                "Read marked, disputed and abstained ballots with the rule pin.",
                "Read the box's vote counts and linked rule.",
            ),
            (BOX,),
        ),
        Tool(
            "rules",
            ("swatch_award_rule", "lookup_vote_criterion"),
            (
                "Read exact denominator, threshold and tie policy by rule key.",
                "Get the named winner rule.",
            ),
            (RULE,),
        ),
        Tool(
            "turnout",
            ("swatch_ballot_turnout", "count_box_participation"),
            (
                "Report participation without deciding a winner.",
                "Read submitted, eligible and abstention counts.",
            ),
            (BOX,),
        ),
        Tool(
            "receipt",
            ("clerk_vote_receipt", "read_ballot_copy"),
            (
                "Read the clerk's independent confirmed-vote counts.",
                "Get counts from the separate ballot receipt.",
            ),
            (Parameter(("receipt", "clerk_ref")),),
        ),
        Tool(
            "flags",
            ("swatch_ballot_flags", "list_vote_challenges"),
            (
                "Read reasons why votes are under review.",
                "List pending ballot challenges without resolving them.",
            ),
            (BOX,),
        ),
    ),
    tasks=(
        Task(
            "winner_review",
            (
                (
                    User(
                        (
                            "Apply the bound rule to {box}. Tell me definite and possible winners across disputes; don't certify anything.",
                            "For {box}, who must win, who could win, and who can't? Account for ties, abstentions and disputed votes.",
                            "Evaluate all admissible outcomes for {box} under its own rule, including possible non-awards. Read only.",
                        )
                    ),
                    SHEET,
                    Call("rules", rule="{result.rule}", save_as="policy"),
                    Assistant(
                        (
                            "Definite winners: {winners}. Possible only: {pending}. Cannot win: {out}. "
                            "Possible reasons for no award: {no_award}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_votes",
            (
                (
                    User(
                        (
                            "Read the vote sheet in {box}; don't decide a winner.",
                            "Give me confirmed votes, abstentions and disputed marks for {box} as entered.",
                            "Show the raw comparison ballot entries in {box}, not a result.",
                        )
                    ),
                    SHEET,
                    Assistant(
                        (
                            "Confirmed: {result.votes}; abstained: {result.abstain}; disputed: {result.disputed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rule",
            (
                (
                    User(
                        (
                            "What's the denominator, threshold and tie rule for {rule}?",
                            "Read the exact winner criterion named {rule}.",
                            "Show {rule}'s award policy without applying it to a ballot.",
                        )
                    ),
                    Call("rules", rule="{rule}"),
                    Assistant(("{result.criterion}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "participation",
            (
                (
                    User(
                        (
                            "How many eligible voters submitted in {box}, and how many abstained?",
                            "Show turnout in {box}, including abstentions; no tally.",
                            "Just give me the submitted and eligible totals and abstentions for {box}.",
                        )
                    ),
                    Call("turnout", box="{box}"),
                    Assistant(
                        (
                            "{result.submitted} of {result.eligible} submitted; {result.abstained} abstained.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt_check",
            (
                (
                    User(
                        (
                            "Compare confirmed vote counts for {box} against its clerk's receipt.",
                            "Does the independent clerk copy agree with the {box} confirmed tally?",
                            "Cross-check {box} against its linked count receipt; report discrepancies.",
                        )
                    ),
                    SHEET,
                    Call("receipt", receipt="{result.receipt}", save_as="copy"),
                    Assistant(("{audit}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "challenge_reasons",
            (
                (
                    User(
                        (
                            "Why are the challenged votes in {box} under review? Leave them as-is.",
                            "Show the dispute flags in {box}; do not resolve them.",
                            "List ballot challenges with their recorded reasons for {box}.",
                        )
                    ),
                    Call("flags", box="{box}"),
                    Assistant(("Challenge log: {result.flags}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "rules": (direct_case, _rules),
    "turnout": (direct_case, _turnout),
    "receipt": (direct_case, _receipt),
    "flags": (direct_case, _flags),
}
