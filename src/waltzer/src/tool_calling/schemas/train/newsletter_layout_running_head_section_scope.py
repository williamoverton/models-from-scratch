"""Resolve page running heads from article order or measured editorial area."""

from collections import Counter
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


def _records(page):
    rng = Random(f"running head:{page}")
    a, b, c = rng.sample(("Arts", "Local", "Books", "Nature", "Sport"), 3)
    first_area = rng.randint(3, 16)
    extra_area = rng.randint(2, 10)
    same_section = rng.randrange(5) == 0
    second_area = first_area + extra_area + rng.choice((-4, -2, 0, 0, 3, 8))
    planned = [
        ("A", a, first_area),
        ("B", a if same_section else b, second_area),
        ("C", a, extra_area),
    ]
    rng.shuffle(planned)
    observed = planned.copy()
    # A proof reader can log a different reading order or a different section tag.
    if rng.randrange(3) == 0:
        observed[0], observed[1] = observed[1], observed[0]
    if rng.randrange(5) == 0:
        key, section, area = observed[-1]
        observed[-1] = (key, b if section == a else a, area)
    current = rng.choice((a, b, c, "blank"))
    rule = rng.choice(("first", "first", "majority", "majority", "unset"))
    return planned, observed, current, rule, rng.randint(12, 35)


def _labels(items):
    totals = Counter()
    for _, section, area in items:
        totals[section] += area
    largest = max(totals.values())
    winners = [section for section, area in totals.items() if area == largest]
    return items[0][1], winners[0] if len(winners) == 1 else "tie", totals


def policy(page):
    _, _, _, rule, _ = _records(page)
    return {"rule": rule}


def blocks(page):
    planned, _, current, _, ad_area = _records(page)
    return {
        "head": current,
        "reading_order": " > ".join(key for key, _, _ in planned),
        "blocks": "; ".join(
            f"{key} {section}:{area}" for key, section, area in sorted(planned)
        )
        + f"; ad:{ad_area}",
    }


def labels(page, method):
    planned, _, current, _, _ = _records(page)
    first, majority, totals = _labels(planned)
    area = ", ".join(
        f"{section} {amount}" for section, amount in sorted(totals.items())
    )
    if method == "both":
        return {"first": first, "majority": majority, "area": area}
    if method == "first":
        return {
            "proposed": first,
            "current": current,
            "basis": f"first article block {planned[0][0]}",
        }
    return {"proposed": majority, "current": current, "basis": area}


def proof(page, method):
    _, observed, _, _, _ = _records(page)
    first, majority, _ = _labels(observed)
    return {"label": first if method == "first" else majority}


def draft(page, method, label):
    if policy(page)["rule"] == method and method in ("first", "majority"):
        plan = labels(page, method)
        if (
            label not in ("tie", plan["current"])
            and label == plan["proposed"] == proof(page, method)["label"]
        ):
            return {"local_head": label}
    return {"status": "left unchanged"}


def _outcome(page, method):
    if method == "unset":
        return "unset"
    plan = labels(page, method)
    if plan["proposed"] == "tie":
        return "tie"
    if plan["proposed"] == plan["current"]:
        return "current"
    return "agree" if plan["proposed"] == proof(page, method)["label"] else "disagree"


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            page = f"H{rng.randrange(10000, 100000)}"
            rule = policy(page)["rule"]
            if branch is None or _outcome(page, rule) == branch:
                yield {"page": page, "method": rng.choice(("first", "majority"))}
                break


PAGE = Parameter(("page", "layout_ref"))
METHOD = Parameter(("method", "label_rule"))
LABEL = Parameter(("label", "section"))
POLICY = Call("policy", page="{page}", save_as="policy")
LABELS = Call("labels", page="{page}", method="{policy.rule}", save_as="proposal")
PROOF = Call("proof", page="{page}", method="{policy.rule}", save_as="proof")
CHANGE = User(
    (
        "For {page}, use its assigned running-head rule. Change the local draft only if the layout gives a unique different label and the proof reader agrees.",
        "Update {page}'s draft head only if its own policy yields a new unambiguous section that matches the independent proof.",
        "Check the running head on {page}. Use the assigned rule and draft a replacement only if needed and confirmed by the proof reader.",
    )
)


def change(name, branch, answer, *steps):
    return Task(
        name,
        ((CHANGE, POLICY, *steps, Assistant((answer,))),),
        partial(cases, branch=branch),
    )


SCHEMA = Schema(
    "newsletter_layout_running_head_section_scope",
    (
        Tool(
            "policy",
            ("running_head_rule", "read_section_policy"),
            (
                "Read the page rule: first article, area majority, or unset.",
                "Get the assigned method for this page's head.",
            ),
            (PAGE,),
        ),
        Tool(
            "blocks",
            ("editorial_block_map", "read_page_geometry"),
            (
                "Read block order, section, area and current head.",
                "List article and ad areas plus the article reading order.",
            ),
            (PAGE,),
        ),
        Tool(
            "labels",
            ("section_label_candidates", "tally_head_options"),
            (
                "Compute label by first article, area majority, or both; ignore ads.",
                "Get first or majority section, or both methods side by side.",
            ),
            (PAGE, METHOD),
        ),
        Tool(
            "proof",
            ("proof_reader_section", "observed_running_label"),
            (
                "Get the independent proof reader's first or majority label.",
                "Apply the given rule to the proof reader's block observations.",
            ),
            (PAGE, METHOD),
        ),
        Tool(
            "draft",
            ("draft_running_head", "set_local_section_label"),
            (
                "Set a verified different head in the local draft only.",
                "Stage the confirmed section label under the assigned page rule.",
            ),
            (PAGE, METHOD, LABEL),
        ),
    ),
    (
        Task(
            "assigned_method",
            (
                (
                    User(
                        (
                            "What running-head rule is assigned to {page}?",
                            "Read {page}'s policy, not its current label.",
                            "Does {page} use first article or area majority for its head?",
                        )
                    ),
                    POLICY,
                    Assistant(("Assigned rule: {policy.rule}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_geometry",
            (
                (
                    User(
                        (
                            "Show the article reading order, block areas and current head on {page}.",
                            "Read {page}'s layout blocks, including the ad area and the printed head.",
                            "List {page}'s block map and head without proposing a change.",
                        )
                    ),
                    Call("blocks", page="{page}"),
                    Assistant(
                        (
                            "Order: {result.reading_order}. Areas: {result.blocks}. Current head: {result.head}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "compare_methods",
            (
                (
                    User(
                        (
                            "For {page}, compare first-article and majority-area head labels. Leave the draft alone.",
                            "Show both running-head candidates for {page}, by article order and by area. No edit.",
                            "What head would each method choose on {page}? Compare first and majority without changing anything.",
                        )
                    ),
                    Call("labels", page="{page}", method="both"),
                    Assistant(
                        (
                            "First article: {result.first}. Majority by area: {result.majority}; editorial totals: {result.area}. No edit.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "proof_reading",
            (
                (
                    User(
                        (
                            "What's the proof reader's label on {page} under the {method} method?",
                            "Use {method} on the independent proof reading for {page}; don't change the head.",
                            "Read the {method} result for {page} from the proof reader, not the layout.",
                        )
                    ),
                    Call("proof", page="{page}", method="{method}"),
                    Assistant(("The proof reader got {result.label}.",)),
                ),
            ),
            cases,
        ),
        change(
            "verified_replacement",
            "agree",
            "The {policy.rule} rule picks {proposal.proposed} ({proposal.basis}), and the proof agrees. Draft head: {result.local_head}.",
            LABELS,
            PROOF,
            Call("draft", page="{page}", method="{policy.rule}", label="{proof.label}"),
        ),
        change(
            "already_current",
            "current",
            "The {policy.rule} rule picks {proposal.proposed}, already the head. Nothing changed.",
            LABELS,
        ),
        change(
            "majority_tie",
            "tie",
            "No unique area winner: {proposal.basis}. The head stays as it is.",
            LABELS,
        ),
        change(
            "proof_disagreement",
            "disagree",
            "Layout gives {proposal.proposed}; proof gives {proof.label}. No change.",
            LABELS,
            PROOF,
        ),
        change(
            "unassigned_rule",
            "unset",
            "No rule is assigned. Should this page use its first article or the most editorial area? Nothing changed.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("policy", policy),
        ("blocks", blocks),
        ("labels", labels),
        ("proof", proof),
        ("draft", draft),
    )
}
