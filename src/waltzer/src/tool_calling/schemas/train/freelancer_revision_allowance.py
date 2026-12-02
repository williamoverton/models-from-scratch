"""Count delivered feedback under the project's actual revision clause."""

from functools import partial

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


CLAUSES = {
    "per-window": "feedback in the same review window counts as one round",
    "per-packet": "each delivered feedback packet counts as one round",
    "unstated": "no counting method stated",
}


def _cases(rng, count, *, defined=True):
    for _ in range(count):
        rule = rng.choice(("per-window", "per-packet"))
        windows = rng.sample(("proof", "layout", "copy", "art", "final", "preview"), 3)
        packets = sorted(rng.choices(windows, k=rng.randint(2, 6)))
        cap = rng.randint(1, 5)
        used = len(set(packets)) if rule == "per-window" else len(packets)
        yield {
            "project": rng.choice(
                (
                    "menu",
                    "poster",
                    "landing page",
                    "brochure",
                    "brand kit",
                    "slide deck",
                )
            ),
            "clause": f"{cap} included; {CLAUSES[rule if defined else 'unstated']}",
            "packets": ", ".join(packets),
            "rule": rule,
            "cap": str(cap),
            "used": str(used),
            "logged": str(used + rng.choice((-1, 0, 0, 1, 2))),
        }


def _read_terms(clause):
    limit, method = clause.split("; ")
    rule = next(rule for rule, text in CLAUSES.items() if text == method)
    return {"cap": limit.removesuffix(" included"), "rule": rule}


def _count_rounds(rule, packets):
    windows = packets.split(", ")
    if rule == "per-window":
        return {"used": len(set(windows))}
    if rule == "per-packet":
        return {"used": len(windows)}
    return {"status": "counting method not stated"}


def _allowance(cap, used):
    remaining = int(cap) - int(used)
    summary = (
        f"{remaining} included rounds left"
        if remaining >= 0
        else f"{-remaining} rounds beyond the allowance"
    )
    return {"summary": summary}


def _audit_usage(used, logged):
    return {"finding": "matches" if int(used) == int(logged) else "doesn't match"}


def _stage_note(project, cap, used):
    return {
        "project": project,
        "used": used,
        "balance": _allowance(cap, used)["summary"],
        "status": "unsent draft",
    }


CLAUSE = Parameter(("clause", "contract_term"))
USED = Parameter(("used", "verified_rounds"))
CAP = Parameter(("cap", "included_rounds"))
TOOLS = (
    Tool(
        "terms",
        ("read_revision_terms", "parse_round_clause"),
        (
            "Extract allowance and counting rule from the contract.",
            "Find the included limit and how rounds are defined.",
        ),
        (CLAUSE,),
    ),
    Tool(
        "count",
        ("count_feedback_rounds", "apply_feedback_rule"),
        (
            "Count packet window labels under per-window or per-packet rules.",
            "Turn delivered packets into rounds using the contract rule.",
        ),
        (
            Parameter(("rule", "counting_method")),
            Parameter(("packets", "packet_windows")),
        ),
    ),
    Tool(
        "balance",
        ("calculate_round_balance", "check_revision_allowance"),
        (
            "Compare used rounds to the contract limit.",
            "Report included rounds left or rounds beyond the allowance.",
        ),
        (CAP, USED),
    ),
    Tool(
        "audit",
        ("audit_revision_log", "compare_round_bookkeeping"),
        (
            "Compare an independent round count to the dashboard total.",
            "Check logged usage against separately counted rounds.",
        ),
        (USED, Parameter(("logged", "dashboard_rounds"))),
    ),
    Tool(
        "draft",
        ("stage_allowance_note", "save_revision_draft"),
        (
            "Stage an unsent allowance note from the limit and used rounds.",
            "Save a draft balance summary without changing the round log.",
        ),
        (Parameter(("project", "job_name")), CAP, USED),
    ),
)

DRAFT = User(
    (
        "For {project}, contract: {clause}. Delivered packet windows: {packets}. Draft the allowance note if the rule is clear; otherwise ask how to count. Don't send.",
        "Leave an unsent revision balance draft for {project} only if you can count from the contract ({clause}). The delivered packets are labeled by window: {packets}.",
        "Review {project}: '{clause}'. One window label per delivered packet: {packets}. Stage a balance note if the clause defines a count; don't guess at an undefined rule.",
    )
)
TERMS = Call("terms", clause="{clause}", save_as="contract")

SCHEMA = Schema(
    "freelancer_revision_allowance",
    TOOLS,
    (
        Task(
            "draft_under_clear_terms",
            (
                (
                    DRAFT,
                    TERMS,
                    Call(
                        "count",
                        rule="{contract.rule}",
                        packets="{packets}",
                        save_as="usage",
                    ),
                    Call(
                        "draft",
                        project="{project}",
                        cap="{contract.cap}",
                        used="{usage.used}",
                    ),
                    Assistant(
                        (
                            "{result.project}, {result.status}: {result.used} rounds used; {result.balance}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_draft_without_rule",
            (
                (
                    DRAFT,
                    TERMS,
                    Assistant(
                        (
                            "The clause includes {contract.cap} rounds but doesn't say how to count them. Does each packet count, or is feedback consolidated per window? Nothing staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, defined=False),
        ),
        Task(
            "read_contract_terms",
            (
                (
                    User(
                        (
                            "What limit and counting rule does this clause set? {clause}.",
                            "For {project}, translate these revision terms without counting any feedback: {clause}.",
                            "Read the contract allowance for {project}: '{clause}'. No draft needed.",
                        )
                    ),
                    TERMS,
                    Assistant(
                        (
                            "The contract includes {contract.cap} rounds and uses a {contract.rule} counting rule.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_packet_history",
            (
                (
                    User(
                        (
                            "Use {rule} counting. These are the window labels of delivered packets: {packets}. How many rounds used?",
                            "Apply the {rule} rule to the delivered packets (window labels: {packets}). Count rounds only.",
                            "Calculate rounds used on {project}: method {rule}; one review-window label per delivered packet: {packets}.",
                        )
                    ),
                    Call("count", rule="{rule}", packets="{packets}"),
                    Assistant(("The {rule} rule gives {result.used} used rounds.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_remaining_allowance",
            (
                (
                    User(
                        (
                            "{project} includes {cap} rounds and has used {used}. What balance does that leave?",
                            "Compare {used} verified rounds with the {cap} included in {project}. Just report the allowance balance.",
                            "With a cap of {cap} and {used} rounds already used, is there any included revision room left?",
                        )
                    ),
                    Call("balance", cap="{cap}", used="{used}"),
                    Assistant(
                        ("Allowance balance: {result.summary}. Nothing staged.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_dashboard_usage",
            (
                (
                    User(
                        (
                            "Independent check counted {used} rounds, dashboard shows {logged}. Do they agree? Don't change the log.",
                            "For {project}, compare the logged {logged} rounds to the producer's separate count of {used}. Report only.",
                            "Audit {project} usage: dashboard {logged}, independent count {used}. Don't overwrite either total.",
                        )
                    ),
                    Call("audit", used="{used}", logged="{logged}"),
                    Assistant(
                        (
                            "The dashboard {result.finding} the independent count. No log changes.",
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
    "terms": (direct_case, _read_terms),
    "count": (direct_case, _count_rounds),
    "balance": (direct_case, _allowance),
    "audit": (direct_case, _audit_usage),
    "draft": (direct_case, _stage_note),
}
