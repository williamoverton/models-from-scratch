"""Review private poster credit proofs for anonymous fictional team codes."""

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


def _groups(direction, marks):
    buckets = {}
    for code, mark in marks:
        buckets.setdefault(mark, []).append(code)
    return tuple(
        tuple(buckets[mark])
        for mark in sorted(buckets, reverse=direction == "high first")
    )


def _display(groups):
    return " > ".join(" = ".join(group) for group in groups)


def _records():
    rng = Random(71148)
    printer = Random(91366)
    refs = iter(rng.sample(range(10000, 99999), 1050))
    teams, signatures, proofs = {}, {}, {}
    for _ in range(350):
        team, signed, proof = (str(next(refs)) for _ in range(3))
        codes = [f"Q{value:02d}" for value in rng.sample(range(100), 4)]
        marks = tuple((code, rng.randint(1, rng.choice((3, 5, 7)))) for code in codes)
        direction = rng.choice(("low first", "high first"))
        teams[team] = {"signed": signed, "proof": proof}
        signatures[signed] = (team, direction, marks)
        # The proof compositor transcribes into separate groups, with independent entry errors.
        groups = [list(group) for group in _groups(direction, marks)]
        for group in groups:
            printer.shuffle(group)
        change = printer.choice(("none", "none", "reverse", "flatten", "omit"))
        if change == "reverse":
            groups.reverse()
        elif change == "flatten":
            groups = [[code] for group in groups for code in group]
        elif change == "omit":
            groups[-1].pop()
        proofs[proof] = (team, tuple(tuple(group) for group in groups if group))
    return teams, signatures, proofs


_TEAMS, _SIGNATURES, _PROOFS = _records()


def _index(team):
    return _TEAMS[team]


def _signed(signed):
    team, direction, marks = _SIGNATURES[signed]
    return {
        "team": team,
        "rule": f"{direction}; equal marks share credit",
        "marks": ", ".join(f"{code}:{mark}" for code, mark in marks),
    }


def _proof(proof):
    team, observed = _PROOFS[proof]
    return {"team": team, "credits": _display(observed)}


def _order(signed):
    _, direction, marks = _SIGNATURES[signed]
    return {"credits": _display(_groups(direction, marks))}


def _diff(signed, proof):
    team, direction, marks = _SIGNATURES[signed]
    owner, observed = _PROOFS[proof]
    if owner != team:
        return {
            "finding": "The proof and signed convention belong to different teams; do not approve this proof."
        }
    expected = _groups(direction, marks)
    if tuple(map(frozenset, expected)) == tuple(map(frozenset, observed)):
        return {
            "finding": f"Proof matches the signed groups: {_display(observed)}. Order within a tie is immaterial."
        }
    return {
        "finding": f"Proof differs: {_display(observed)}; signed order is {_display(expected)}. '=' means a shared rank."
    }


def _cases(rng, count):
    for team in rng.sample(tuple(_TEAMS), count):
        refs = _TEAMS[team]
        other = rng.choice([key for key in _TEAMS if key != team])
        yield {
            "team": team,
            **refs,
            "supplied": rng.choice(
                (refs["proof"], refs["proof"], _TEAMS[other]["proof"])
            ),
        }


_SIGNED = Parameter(("signed", "signoff_ref"))
_PROOF = Parameter(("proof", "draft_ref"))

SIMULATIONS = {
    "index": (direct_case, _index),
    "signed": (direct_case, _signed),
    "proof": (direct_case, _proof),
    "order": (direct_case, _order),
    "diff": (direct_case, _diff),
}

SCHEMA = Schema(
    id="science_fair_poster_team_credit_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("find_team_credit_refs", "look_up_private_credit_records"),
            (
                "Find signed convention and proof refs by team.",
                "Locate a team's two private credit records.",
            ),
            (Parameter(("team", "team_code")),),
        ),
        Tool(
            "signed",
            ("read_signed_credit_rules", "view_credit_signoff"),
            (
                "Read the signed ordering convention and marks.",
                "Open the signed credit instructions and per-code marks.",
            ),
            (_SIGNED,),
        ),
        Tool(
            "proof",
            ("read_credit_proof", "show_printed_credit_groups"),
            (
                "Read the private proof as printed; '=' denotes a tie.",
                "List observed credit groups in the proof.",
            ),
            (_PROOF,),
        ),
        Tool(
            "order",
            ("derive_signed_credit_order", "preview_credit_groups"),
            (
                "Apply the signed convention; '=' marks a shared rank.",
                "Preview ordered groups without breaking equal marks.",
            ),
            (_SIGNED,),
        ),
        Tool(
            "diff",
            ("compare_credit_proof", "audit_private_team_credits"),
            (
                "Compare independently printed groups against the signed order.",
                "Check proof ownership, grouping and rank against signoff.",
            ),
            (_SIGNED, _PROOF),
        ),
    ),
    tasks=(
        Task(
            "preview_signed_order",
            (
                (
                    User(
                        (
                            "For anonymous team {team}, derive the private credit order from its signed convention. Keep true ties.",
                            "What order should the codes for team {team} appear in under the signed rule? Show shared ranks.",
                            "Preview team {team}'s credits from signoff, not the print proof. Don't break ties.",
                        )
                    ),
                    Call("index", team="{team}", save_as="refs"),
                    Call("order", signed="{refs.signed}"),
                    Assistant(
                        ("Private preview: {result.credits}. '=' means a shared rank.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_current_proof",
            (
                (
                    User(
                        (
                            "Does team {team}'s current credit proof follow its signed order, including ties? Check privately.",
                            "Compare the signed convention with the current print proof for team {team}. Report whether it differs; no edits.",
                            "Audit proof order and shared ranks for team {team} against its signoff.",
                        )
                    ),
                    Call("index", team="{team}", save_as="refs"),
                    Call("diff", signed="{refs.signed}", proof="{refs.proof}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_supplied_proof",
            (
                (
                    User(
                        (
                            "Check supplied proof {supplied} against signoff {signed}; verify they belong together first.",
                            "Compare proof {supplied} and signed convention {signed}. Report a mismatched team or credit order.",
                            "Is proof {supplied} consistent with {signed} in team, rank order and ties? No edits.",
                        )
                    ),
                    Call("diff", signed="{signed}", proof="{supplied}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_record",
            (
                (
                    User(
                        (
                            "Read the rule and marks on credit signoff {signed}. Don't sort the codes yet.",
                            "What convention and per-code marks were signed in record {signed}?",
                            "Show the signed instructions and original marks on {signed}, not a proof or sorted preview.",
                        )
                    ),
                    Call("signed", signed="{signed}"),
                    Assistant(("{result.rule}. Recorded marks: {result.marks}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_alone_not_signoff",
            (
                (
                    User(
                        (
                            "Only read proof {proof}. Can the printed order alone establish that it meets the team's signed rule?",
                            "Only look at proof {proof}, not the signoff. What does it display, and can we treat that as approved?",
                            "Read the groups on proof {proof} only. Can I sign off on the order without checking the signed convention?",
                        )
                    ),
                    Call("proof", proof="{proof}"),
                    Assistant(
                        (
                            "The proof shows {result.credits} ('=' means shared rank). It shows what was printed, not what was signed. Withhold signoff until the signed record is compared.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
