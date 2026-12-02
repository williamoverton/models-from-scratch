"""Compare exercise scope and counterexample review metadata, never examples or solutions."""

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


CLAIMS = ("C1", "C2", "C3", "C4")
DOMAINS = ("all groups", "finite groups", "abelian groups")
QUANTIFIERS = ("forall", "exists")


def _scopes(pair):
    rng = Random(f"equivalence/catalog/{pair}")
    labels = (CLAIMS, DOMAINS, QUANTIFIERS)
    left = [rng.choice(values) for values in labels]
    right = left.copy()
    changed = rng.choice((None, None, None, 0, 1, 2))
    if changed is not None:
        right[changed] = rng.choice(
            [value for value in labels[changed] if value != left[changed]]
        )
    return {"left": "/".join(left), "right": "/".join(right)}


def _index(scope):
    rng = Random(f"equivalence/refutations/{scope}")
    status = rng.choice(("confirmed", "confirmed", "pending", "not indexed"))
    return {"status": status}


def _file(pair, scope):
    proof = _scopes(pair)
    if (
        proof["left"] != scope
        or proof["right"] != scope
        or _index(scope)["status"] != "confirmed"
    ):
        return {"status": "not filed"}
    return {"status": "filed"}


def _decision(pair):
    rng = Random(f"equivalence/stored-desk/{pair}")
    return {
        "finding": rng.choice(("equivalent scope", "different scope", "unresolved"))
    }


def _referee(pair, expected):
    rng = Random(f"equivalence/referee-notes/{pair}")
    scopes = _scopes(pair)
    observed = (
        "unresolved"
        if rng.randrange(4) == 0
        else "equivalent scope"
        if scopes["left"] == scopes["right"]
        else "different scope"
    )
    return {
        "finding": observed,
        "comparison": "matches" if expected == observed else "differs",
    }


def _cases(rng, count, *, branch=None):
    while count:
        pair = f"P{rng.randrange(10000, 99999)}"
        scopes = _scopes(pair)
        exact = scopes["left"] == scopes["right"]
        outcome = "different" if not exact else _index(scopes["left"])["status"]
        if branch is not None and outcome not in branch:
            continue
        yield {
            "pair": pair,
            "scope": f"{rng.choice(CLAIMS)}/{rng.choice(DOMAINS)}/{rng.choice(QUANTIFIERS)}",
        }
        count -= 1


PAIR = Parameter(("pair", "pair_ref"))
SCOPE = Parameter(("scope", "claim_domain_quantifier"))
FILE = User(
    (
        "For {pair}, file a shared refutation only if claim, domain and quantifier match and the exact index entry is confirmed.",
        "Mark both exercises in {pair} as refuted only if they have the same full scope with confirmed counterexample metadata.",
        "If {pair} shares the exact claim, domain and quantifier with a confirmed status in the index, file that finding. No examples.",
    )
)
PAIR_READ = User(
    (
        "Read the claim/domain/quantifier keys for both exercises in {pair}. Don't file anything.",
        "Show the two exercise scopes in {pair}, without consulting the counterexample index.",
        "Give me the catalog scope of each exercise in {pair}. This is a read, not a shared ruling.",
    )
)
INDEX_READ = User(
    (
        "What's the counterexample review status for exact scope {scope}? No example text.",
        "Look up {scope} in the counterexample index, status only.",
        "For {scope}, just report the index's review label. Don't change any pair findings.",
    )
)
DESK_READ = User(
    (
        "What finding does the desk already have on file for {pair}? Don't review it again.",
        "Read the saved comparison decision for {pair}, not the referee's notes.",
        "Show just the filed scope ruling for {pair}.",
    )
)
AUDIT = User(
    (
        "Does the filed finding for {pair} agree with the independent referee's scope ruling?",
        "Audit {pair}'s saved scope decision against what the referee independently found.",
        "Compare the desk finding for {pair} to the referee's comparison. No filing or amendment.",
    )
)

SCHEMA = Schema(
    id="math_group_exercise_equivalence_counterexample_index",
    tools=(
        Tool(
            "scopes",
            ("read_pair_scopes", "get_exercise_scope_pair"),
            (
                "Read both claim/domain/quantifier keys.",
                "Get exact scope metadata for the exercises in a pair.",
            ),
            (PAIR,),
        ),
        Tool(
            "index",
            ("read_counterexample_status", "lookup_refutation_index"),
            (
                "Read review status for one exact scope without example content.",
                "Get the counterexample index label for a claim/domain/quantifier key.",
            ),
            (SCOPE,),
        ),
        Tool(
            "file",
            ("file_shared_refutation", "mark_pair_refuted"),
            (
                "File shared refutation only for exact matching scopes with a confirmed index entry.",
                "Record confirmed refutation metadata for both exercises at their shared exact scope.",
            ),
            (PAIR, SCOPE),
        ),
        Tool(
            "decision",
            ("read_filed_scope_finding", "get_desk_pair_ruling"),
            (
                "Read the existing desk finding on scope equivalence.",
                "Get the filed pair comparison without reassessing it.",
            ),
            (PAIR,),
        ),
        Tool(
            "referee",
            ("compare_referee_ruling", "check_independent_pair_review"),
            (
                "Compare the independent referee's scope finding to an expected one.",
                "Check the referee record against a supplied desk ruling.",
            ),
            (PAIR, Parameter(("expected", "desk_finding"))),
        ),
    ),
    tasks=(
        Task(
            "file_confirmed_shared_refutation",
            (
                (
                    FILE,
                    Call("scopes", save_as="keys", pair="{pair}"),
                    Call("index", save_as="entry", scope="{keys.left}"),
                    Call("file", pair="{pair}", scope="{keys.left}"),
                    Assistant(
                        (
                            "Shared refutation {result.status}; the exact-scope index entry is {entry.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("confirmed",)),
        ),
        Task(
            "hold_mismatched_scope",
            (
                (
                    FILE,
                    Call("scopes", pair="{pair}"),
                    Assistant(
                        (
                            "Not filed: the scopes differ ({result.left} vs. {result.right}).",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("different",)),
        ),
        Task(
            "hold_unconfirmed_refutation",
            (
                (
                    FILE,
                    Call("scopes", save_as="keys", pair="{pair}"),
                    Call("index", scope="{keys.left}"),
                    Assistant(
                        (
                            "The scopes match, but the index says {result.status}. I didn't file a shared refutation.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("pending", "not indexed")),
        ),
        Task(
            "preview_pair_scopes",
            (
                (
                    PAIR_READ,
                    Call("scopes", pair="{pair}"),
                    Assistant(("First scope: {result.left}. Second: {result.right}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exact_index_status",
            (
                (
                    INDEX_READ,
                    Call("index", scope="{scope}"),
                    Assistant(("Counterexample index status: {result.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_saved_finding",
            (
                (
                    DESK_READ,
                    Call("decision", pair="{pair}"),
                    Assistant(("Filed scope ruling: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_scope_ruling",
            (
                (
                    AUDIT,
                    Call("decision", save_as="desk", pair="{pair}"),
                    Call("referee", pair="{pair}", expected="{desk.finding}"),
                    Assistant(
                        (
                            "Referee: {result.finding}; desk: {desk.finding}. The referee ruling {result.comparison}.",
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
    "scopes": (direct_case, _scopes),
    "index": (direct_case, _index),
    "file": (direct_case, _file),
    "decision": (direct_case, _decision),
    "referee": (direct_case, _referee),
}
