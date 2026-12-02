"""Reason about fixture-table joins before producing detached results."""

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


_MODES = ("inner", "left")


def _matched_pairs(left, right, mode, *, match_missing=False):
    pairs = []
    for i, key in enumerate(left):
        matches = [
            j
            for j, candidate in enumerate(right)
            if key == candidate and (key or match_missing)
        ]
        if matches:
            pairs.extend((i, j) for j in matches)
        elif mode == "left":
            pairs.append((i, None))
    return pairs


def _build_pairs():
    rng = Random(69878)
    fixtures = {}
    for number in rng.sample(range(1000, 10000), 222):
        key = rng.choice(("site_code", "item_id", "route_key"))
        common, left_only, right_only, extra = rng.sample(
            ("A", "B", "C", "D", "E", "F", "G"), 4
        )
        left = (
            [common] * rng.randint(1, 4)
            + [left_only] * rng.randint(1, 2)
            + [None] * rng.randint(1, 2)
        )
        right = [common] * rng.randint(1, 3) + [right_only] + [None] * rng.randint(1, 2)
        if rng.randrange(2):
            left.append(extra)
            right.append(extra)
        rng.shuffle(left)
        rng.shuffle(right)
        archived_mode = rng.choice(_MODES)
        archived_rows = len(
            _matched_pairs(
                left,
                right,
                rng.choice((archived_mode, archived_mode, *_MODES)),
                match_missing=bool(rng.randrange(3) == 0),
            )
        )
        fixtures[f"JP-{number}"] = (
            key,
            tuple(left),
            tuple(right),
            archived_mode,
            archived_rows,
        )
    return fixtures


FIXTURES = _build_pairs()


def _histogram(rows):
    return Counter(key for key in rows if key is not None)


def _key_counts(counts):
    return ", ".join(f"{key}×{count}" for key, count in sorted(counts.items()))


def _profile(pair):
    key, left, right, _, _ = FIXTURES[pair]
    right_counts = _histogram(right)
    duplicates = {value: n for value, n in right_counts.items() if n > 1}
    return {
        "key": key,
        "left": _key_counts(_histogram(left)),
        "right": _key_counts(right_counts),
        "missing": f"{left.count(None)} left, {right.count(None)} right",
        "right_duplicates": _key_counts(duplicates) if duplicates else "none",
    }


def _predict(pair, mode):
    if mode not in _MODES:
        return {"status": "invalid join specification"}
    _, left, right, _, _ = FIXTURES[pair]
    left_counts, right_counts = _histogram(left), _histogram(right)
    matched = sum(n * right_counts[value] for value, n in left_counts.items())
    unmatched = len(left) - sum(
        n for value, n in left_counts.items() if value in right_counts
    )
    return {
        "pairs": matched,
        "unmatched_left": unmatched,
        "rows": matched + (unmatched if mode == "left" else 0),
    }


def _unmatched(pair):
    _, left, right, _, _ = FIXTURES[pair]
    absent = _histogram(left).keys() - _histogram(right).keys()
    return {"absent": ", ".join(sorted(absent)), "missing": left.count(None)}


def _execute(pair, key, mode):
    recorded_key, left, right, _, _ = FIXTURES[pair]
    if key != recorded_key or mode not in _MODES:
        return {"status": "invalid join specification"}
    pairs = _matched_pairs(left, right, mode)
    lines = (f"{i + 1},{j + 1 if j is not None else ''}" for i, j in pairs)
    return {
        "output": f"{pair}-{mode}.csv",
        "rows": len(pairs),
        "csv": "\n".join(("left_row,right_row", *lines)),
    }


def _verify(pair, predicted):
    observed = FIXTURES[pair][-1]
    return {
        "observed": observed,
        "status": "matches prediction"
        if observed == int(predicted)
        else "does not match prediction",
    }


def _cases(rng, count, unique=None, archived=False):
    pool = tuple(
        pair
        for pair in FIXTURES
        if unique is None or (_profile(pair)["right_duplicates"] == "none") == unique
    )
    for _ in range(count):
        pair = rng.choice(pool)
        yield {
            "pair": pair,
            "mode": FIXTURES[pair][3] if archived else rng.choice(_MODES),
        }


PAIR = Parameter(("pair", "table_pair"))
MODE = Parameter(("mode", "join_kind"))
PROFILE = Call("profile", pair="{pair}", save_as="keys")
LOOKUP_REQUEST = User(
    (
        "Create a detached left join for {pair} using its declared key, only if right-side nonblank keys are unique. Never match missing keys.",
        "For {pair}, preserve every left row in a new left-join output. Use the declared key, keep blanks unmatched, and stop if any right key repeats.",
        "Build a left lookup of {pair} on the declared key if there can be at most one right match per key. Don't join blanks to each other or expand duplicates.",
    )
)
PREDICT = Call("predict", pair="{pair}", mode="{mode}", save_as="estimate")

SCHEMA = Schema(
    id="table_join_cardinality_explanation",
    offer_all_tools=True,
    tools=(
        Tool(
            "profile",
            ("profile_join_keys", "inspect_key_multiplicity"),
            (
                "Read the declared key, value frequencies and missing counts on both sides.",
                "Inspect duplicates and blanks before planning a join.",
            ),
            (PAIR,),
        ),
        Tool(
            "predict",
            ("predict_join_rows", "estimate_join_cardinality"),
            (
                "Predict inner or left join size on the declared key; blanks never match.",
                "Estimate row count from key multiplicities for an inner or left join, without materializing.",
            ),
            (PAIR, MODE),
        ),
        Tool(
            "unmatched",
            ("list_unmatched_left_keys", "find_right_lookup_gaps"),
            (
                "List nonblank left keys absent on the right, plus the blank left count.",
                "Find left lookup misses, separating absent keys from missing values.",
            ),
            (PAIR,),
        ),
        Tool(
            "execute",
            ("materialize_table_join", "build_detached_join"),
            (
                "Build a detached inner or left join on the explicit key; blanks stay unmatched.",
                "Write an inner or left join to a new result, matching only nonblank keys.",
            ),
            (PAIR, Parameter(("key", "join_column")), MODE),
        ),
        Tool(
            "verify",
            ("audit_archived_join_size", "compare_saved_row_count"),
            (
                "Compare a predicted row count to the saved historical output tally.",
                "Read the archived run's row count and compare it with an estimate.",
            ),
            (PAIR, Parameter(("predicted", "expected_rows"))),
        ),
    ),
    tasks=(
        Task(
            "materialize_unique_lookup",
            (
                (
                    LOOKUP_REQUEST,
                    PROFILE,
                    Call("predict", pair="{pair}", mode="left", save_as="estimate"),
                    Call("execute", pair="{pair}", key="{keys.key}", mode="left"),
                    Assistant(
                        (
                            "Right-side {keys.key} is unique among nonblank keys. Predicted {estimate.rows} rows, including {estimate.unmatched_left} unmatched left rows. {result.output} contains {result.rows} rows.",
                        )
                    ),
                ),
            ),
            partial(_cases, unique=True),
        ),
        Task(
            "duplicate_blocks_lookup",
            (
                (
                    LOOKUP_REQUEST,
                    PROFILE,
                    Assistant(
                        (
                            "I didn't run the join. Right-side {keys.key} repeats: {keys.right_duplicates}. Choose a duplicate-handling rule first.",
                        )
                    ),
                ),
            ),
            partial(_cases, unique=False),
        ),
        Task(
            "estimate_with_multiplicities",
            (
                (
                    User(
                        (
                            "Predict the row count for a {mode} join of {pair} on its declared key. All duplicate matches count; blanks don't match. Don't run it.",
                            "How big would an all-matches {mode} join of {pair} be with missing keys unmatched? Estimate only.",
                            "Estimate the {mode} join size for {pair}: retain every matching pair and never match missing values. No output file.",
                        )
                    ),
                    PREDICT,
                    Assistant(
                        (
                            "A {mode} join would yield {estimate.rows} rows: {estimate.pairs} matched pairs from multiplying key frequencies, with {estimate.unmatched_left} left rows having no match. Only a left join keeps those unmatched rows.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "find_lookup_gaps",
            (
                (
                    User(
                        (
                            "In {pair}, which filled left keys have no match on the right, and how many left keys are blank?",
                            "Find the left-side lookup misses in {pair}; distinguish absent codes from null keys.",
                            "List the nonempty left keys missing from the right in {pair}. Count blank left entries separately.",
                        )
                    ),
                    Call("unmatched", pair="{pair}"),
                    Assistant(
                        (
                            "Nonblank left keys absent on the right: {result.absent}. Blank left keys: {result.missing}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_key_shape",
            (
                (
                    User(
                        (
                            "Read the key frequencies and blank counts on each side of {pair}. No join yet.",
                            "Show how often each key occurs in both tables of {pair}, with missing values separate.",
                            "Before we choose a join, tell me the declared key, multiplicities and missing counts for {pair}.",
                        )
                    ),
                    PROFILE,
                    Assistant(
                        (
                            "Key: {keys.key}. Left: {keys.left}. Right: {keys.right}. Blank keys: {keys.missing}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_archived_cardinality",
            (
                (
                    User(
                        (
                            "The archived output for {pair} was supposed to be a {mode} join on the declared key, preserving duplicate matches and never matching blanks. Check its row count without re-running it.",
                            "For {pair}, compare the saved output size with the prediction for a {mode} join. Count all nonblank-key matches. Don't create a new output.",
                            "Audit the saved row tally of {pair} against a {mode} join estimate. Use all duplicate matches, but no blank-to-blank matches.",
                        )
                    ),
                    PREDICT,
                    Call("verify", pair="{pair}", predicted="{estimate.rows}"),
                    Assistant(
                        (
                            "Predicted {estimate.rows} rows; the archive recorded {result.observed}. The archive {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, archived=True),
        ),
    ),
)

SIMULATIONS = {
    "profile": (direct_case, _profile),
    "predict": (direct_case, _predict),
    "unmatched": (direct_case, _unmatched),
    "execute": (direct_case, _execute),
    "verify": (direct_case, _verify),
}
