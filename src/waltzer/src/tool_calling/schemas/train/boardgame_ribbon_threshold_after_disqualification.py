"""Separate eligibility, standings and the award rule after disqualification."""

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


HIGHEST = "highest eligible scorer"
FLOOR = "highest eligible scorer at or above "
TIE = "; leave ties unresolved"


def _fixtures():
    rng = Random(490402)
    rows = {}
    names = ("Ash", "Fern", "Lark", "Moss", "Pike", "Wren", "Flint", "Bramble")
    for ref in rng.sample(range(1000, 9999), 320):
        entrants = rng.sample(names, 3)
        scores = rng.sample(range(67, 92), 3)
        leader = scores.index(max(scores))
        if rng.randrange(3) == 0:
            tied_score = rng.randint(66, scores[leader] - 1)
            scores = [
                score if i == leader else tied_score for i, score in enumerate(scores)
            ]
        eligible = [rng.random() < 0.72 for _ in entrants]
        eligible[leader] = False
        standings = ", ".join(
            f"{name}:{score}:{'in' if active else 'out'}"
            for name, score, active in zip(entrants, scores, eligible)
        )
        policy = rng.choice((HIGHEST, f"{FLOOR}{rng.randint(69, 91)}")) + TIE
        posted = rng.choice((*entrants, "no award", "unresolved tie"))
        rows[f"R{ref}"] = (standings, policy, posted)
    return rows


ROWS = _fixtures()


def _standings(round_ref):
    return {"entries": ROWS[round_ref][0]}


def _policy(round_ref):
    return {"rule": ROWS[round_ref][1]}


def _posting(round_ref):
    return {"recipient": ROWS[round_ref][2]}


def _recommend(entries, rule):
    ranking = rule.removesuffix(TIE)
    floor = None if ranking == HIGHEST else int(ranking.removeprefix(FLOOR))
    candidates = []
    for row in entries.split(", "):
        name, raw_score, status = row.split(":")
        score = int(raw_score)
        if status == "in" and (floor is None or score >= floor):
            candidates.append((score, name))
    if candidates:
        score = max(value for value, _ in candidates)
        leaders = sorted(name for value, name in candidates if value == score)
        if len(leaders) > 1:
            return {
                "recipient": "unresolved tie",
                "reason": f"{' and '.join(leaders)} tie at {score} and qualify. No tie-break is specified.",
            }
        name = leaders[0]
        return {
            "recipient": name,
            "reason": f"{name} is the highest qualifying eligible entry ({score}).",
        }
    reason = (
        "Nobody is eligible."
        if floor is None
        else f"No eligible entry reaches the inclusive {floor} minimum."
    )
    return {"recipient": "no award", "reason": reason}


def _verify(expected, posted):
    if expected == posted:
        finding = (
            f"The posting agrees with the eligible standings and policy: {posted}."
        )
    else:
        finding = f"Discrepancy: the posting says {posted}; the eligible standings and policy imply {expected}."
    return {"finding": finding}


def _cases(rng, count):
    for round_ref in rng.sample(list(ROWS), count):
        yield {"round_ref": round_ref}


def _supplied(rng, count):
    ledgers = list(ROWS.values())
    for case in _cases(rng, count):
        entries, rule, _ = rng.choice(ledgers)
        yield dict(case, entries=entries, rule=rule)


R = Parameter(("round_ref", "round_id"))
E = Parameter(("entries", "eligibility_scores"))
P = Parameter(("rule", "award_policy"))
STANDINGS = Call("standings", round_ref="{round_ref}", save_as="official")
POLICY = Call("policy", round_ref="{round_ref}", save_as="policy")
POSTING = Call("posting", round_ref="{round_ref}", save_as="posted")
RECOMMEND = Call(
    "recommend", entries="{official.entries}", rule="{policy.rule}", save_as="pick"
)
REASON = Assistant(("{pick.reason}",))

SCHEMA = Schema(
    id="boardgame_ribbon_threshold_after_disqualification",
    tools=(
        Tool(
            "standings",
            ("get_eligible_standings", "read_round_ledger"),
            (
                "Read scores and in/out eligibility.",
                "Get round entries as name:score:in/out.",
            ),
            (R,),
        ),
        Tool(
            "policy",
            ("read_award_policy", "get_ribbon_rule"),
            (
                "Read the rank, minimum and tie rule.",
                "Get the highest-eligible policy and any inclusive minimum.",
            ),
            (R,),
        ),
        Tool(
            "posting",
            ("read_ribbon_posting", "get_announced_recipient"),
            ("Get the posted recipient.", "Read the notice, not the standings."),
            (R,),
        ),
        Tool(
            "recommend",
            ("rank_eligible_entries", "derive_ribbon_recipient"),
            (
                "Apply an award rule to name:score:in/out entries.",
                "Distinguish a winner, an unresolved tie, or no award.",
            ),
            (E, P),
        ),
        Tool(
            "verify",
            ("compare_announced_ribbon", "audit_recipient_notice"),
            (
                "Compare a derived recipient to the posting.",
                "Flag a mismatch between the expected and posted outcome.",
            ),
            (
                Parameter(("expected", "derived_pick")),
                Parameter(("posted", "announced_pick")),
            ),
        ),
    ),
    tasks=(
        Task(
            "eligibility_ledger",
            (
                (
                    User(
                        (
                            "Who is still in contention in {round_ref}? Show the filed scores and eligibility, not a winner.",
                            "Pull the score ledger and in/out marks for {round_ref}. Don't assign the ribbon.",
                            "Read the entries for {round_ref} with their current eligibility flags.",
                        )
                    ),
                    STANDINGS,
                    Assistant(
                        ("Filed entries (name:score:in/out): {official.entries}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_only",
            (
                (
                    User(
                        (
                            "For {round_ref}, is it highest eligible or is there a hard minimum? Just look up the rule.",
                            "Read the award policy for {round_ref}. I'm not asking who gets the ribbon.",
                            "Which rule governs the vacant ribbon in {round_ref}? Give me the wording, not a pick.",
                        )
                    ),
                    POLICY,
                    Assistant(("Rule: {policy.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "recompute_after_removal",
            (
                (
                    User(
                        (
                            "The leader is out in {round_ref}. Who should get the ribbon under the filed rule, if anyone?",
                            "Work out the next ribbon recipient for {round_ref}; check both eligibility and the award policy.",
                            "Based on the ledger and rule for {round_ref}, does the ribbon pass down or stay unawarded?",
                        )
                    ),
                    STANDINGS,
                    POLICY,
                    RECOMMEND,
                    REASON,
                ),
            ),
            _cases,
        ),
        Task(
            "verify_posting",
            (
                (
                    User(
                        (
                            "Audit the posted recipient for {round_ref} against a fresh calculation from the ledger and rule.",
                            "Does the ribbon notice for {round_ref} match who should win after the removal? Don't change it.",
                            "Start with the {round_ref} posting, then check whether the eligible scores and policy support it.",
                        )
                    ),
                    POSTING,
                    STANDINGS,
                    POLICY,
                    RECOMMEND,
                    Call(
                        "verify",
                        expected="{pick.recipient}",
                        posted="{posted.recipient}",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "apply_supplied_standings",
            (
                (
                    User(
                        (
                            "For {round_ref}, use my entries ({entries}) and rule '{rule}'. Who gets the ribbon, if anyone?",
                            "Apply '{rule}' to this name:score:in/out list for {round_ref}: {entries}. No lookup needed.",
                            "My working ledger for {round_ref} is {entries}. Under '{rule}', tell me whether there is a recipient.",
                        )
                    ),
                    Call(
                        "recommend", entries="{entries}", rule="{rule}", save_as="pick"
                    ),
                    REASON,
                ),
            ),
            _supplied,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("standings", _standings),
        ("policy", _policy),
        ("posting", _posting),
        ("recommend", _recommend),
        ("verify", _verify),
    )
}
