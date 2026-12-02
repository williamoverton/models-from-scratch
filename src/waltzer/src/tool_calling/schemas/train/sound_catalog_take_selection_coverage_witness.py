"""Choose minimal sets of fictional takes using witnessed feature coverage."""

from functools import partial
from itertools import combinations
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


TAKES = "ABC"


def _minimum(features, matrix, allowed):
    for size in range(1, len(TAKES) + 1):
        sets = [
            takes
            for takes in combinations(TAKES, size)
            if all(
                any(matrix[take][i] in allowed for take in takes)
                for i in range(len(features))
            )
        ]
        if sets:
            return sets
    return []


def _witness(features, matrix, takes):
    return ",".join(
        f"{feature}={next((t for t in takes if matrix[t][i] == '+'), 'unwitnessed')}"
        for i, feature in enumerate(features)
    )


def _describe_sets(features, matrix, sets):
    return "; ".join(
        f"{''.join(group)} ({_witness(features, matrix, group)})" for group in sets
    )


def _files():
    rng = Random(934273)
    for number in rng.sample(range(1000, 10000), 520):
        features = tuple(
            rng.sample(("creak", "hiss", "drip", "hum", "rustle", "chime", "squeak"), 2)
        )
        matrix = {
            take: tuple(rng.choices("+-?", weights=(4, 5, 1), k=2)) for take in TAKES
        }
        second = {
            take: tuple(rng.choices("+-?", weights=(7, 2, 1), k=2)) for take in TAKES
        }
        yield (
            f"takes-{number}",
            (features, matrix, second, f"L{rng.randrange(10000, 90000)}"),
        )


FILES = dict(_files())


def _matrix(session):
    features, matrix, _, _ = FILES[session]
    return {
        "columns": ",".join(features),
        "rows": " ".join(t + ":" + "".join(row) for t, row in matrix.items()),
        "key": "+ heard, - checked absent, ? unchecked",
    }


def _gaps(session):
    features, matrix, _, _ = FILES[session]
    missing = ", ".join(
        f
        for i, f in enumerate(features)
        if all(row[i] == "-" for row in matrix.values())
    )
    unchecked = ", ".join(
        f
        for i, f in enumerate(features)
        if not any(row[i] == "+" for row in matrix.values())
        and any(row[i] == "?" for row in matrix.values())
    )
    return {"absent": missing or "none", "unconfirmed": unchecked or "none"}


def _solve(session):
    features, matrix, _, _ = FILES[session]
    known = _minimum(features, matrix, "+")
    possible = _minimum(features, matrix, "+?")
    if not possible:
        return {"status": "absent", "absent": _gaps(session)["absent"]}
    if known != possible:
        witnessed = (
            _describe_sets(features, matrix, known)
            if known
            else f"no complete set ({_witness(features, matrix, TAKES)})"
        )
        return {
            "status": "unsettled",
            "witnessed": witnessed,
            "possible": ", ".join("".join(group) for group in possible),
        }
    if len(known) > 1:
        return {"status": "tie", "choices": _describe_sets(features, matrix, known)}
    return {
        "status": "unique",
        "takes": "".join(known[0]),
        "witness": _witness(features, matrix, known[0]),
    }


def _listen(session, witness):
    features, _, second, ref = FILES[session]
    findings = []
    agrees = True
    labels = {"+": "heard", "-": "absent", "?": "unchecked"}
    for pair in witness.split(","):
        feature, take = pair.split("=")
        observed = second[take][features.index(feature)]
        findings.append(f"{pair} {labels[observed]}")
        agrees = agrees and observed == "+"
    return {"ref": ref, "findings": "; ".join(findings), "agrees": agrees}


def _record(session, takes, review):
    solution = _solve(session)
    if solution["status"] == "unique" and takes == solution["takes"]:
        listen = _listen(session, solution["witness"])
        if listen["agrees"] and listen["ref"] == review:
            return {"saved": takes}
    return {"saved": "none"}


def _outcome(session):
    solution = _solve(session)
    if solution["status"] != "unique":
        return solution["status"]
    return "agrees" if _listen(session, solution["witness"])["agrees"] else "disagrees"


def _cases(rng, count, *, outcome=None):
    pool = [
        session for session in FILES if outcome is None or _outcome(session) == outcome
    ]
    for session in rng.choices(pool, k=count):
        features, matrix, _, _ = FILES[session]
        index = rng.randrange(len(features))
        take = rng.choice(TAKES)
        yield {
            "session": session,
            "features": " and ".join(features),
            "probe": f"{features[index]}={take}",
            "screening": matrix[take][index],
        }


SESSION = Parameter(("session", "recording_id"))
CHOOSE = User(
    (
        "For {session}, find the smallest take set covering {features}, with one witness per sound. Save only a unique minimum whose witnesses pass a second listen.",
        "Select as few takes as possible in {session} for {features}. Show the feature witnesses and any ties or gaps; file it only if unique and independently confirmed.",
        "Which smallest set from {session} covers {features}? Give the witnesses, and record the selection only if no equally small alternative remains and the second listen agrees.",
    )
)


def _conditional(outcome):
    trace = (CHOOSE, Call("solve", session="{session}", save_as="minimum"))
    if outcome in ("agrees", "disagrees"):
        trace += (
            Call(
                "listen",
                session="{session}",
                witness="{minimum.witness}",
                save_as="review",
            ),
        )
        if outcome == "agrees":
            trace += (
                Call(
                    "record",
                    session="{session}",
                    takes="{minimum.takes}",
                    review="{review.ref}",
                ),
            )
            reply = "Saved the unique minimum {result.saved}. Second listen confirms {minimum.witness}."
        else:
            reply = "Did not save {minimum.takes}. The proposed witnesses were {minimum.witness}; second listen: {review.findings}."
    elif outcome == "tie":
        reply = "Tied minimum sets and their witnesses: {minimum.choices}. None saved."
    elif outcome == "absent":
        reply = "No set covers both sounds. Checked absent from every take: {minimum.absent}. Nothing saved."
    else:
        reply = "Not settled. Screened evidence: {minimum.witnessed}. Optimistic minimum if unchecked sounds count: {minimum.possible}. Nothing saved."
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="sound_catalog_take_selection_coverage_witness",
    tools=(
        Tool(
            "matrix",
            ("read_take_matrix", "list_screened_features"),
            (
                "Show recorded per-take feature checks.",
                "List heard, absent and unchecked features by take.",
            ),
            (SESSION,),
        ),
        Tool(
            "gaps",
            ("check_feature_gaps", "summarize_missing_sounds"),
            (
                "Distinguish confirmed absent features from unchecked gaps.",
                "Check which features still lack a witnessed take.",
            ),
            (SESSION,),
        ),
        Tool(
            "solve",
            ("find_minimal_takes", "solve_take_coverage"),
            (
                "Find minimal witnessed sets, ties and unsettled coverage.",
                "Compute smallest covering take sets with witnesses.",
            ),
            (SESSION,),
        ),
        Tool(
            "listen",
            ("check_take_witness", "read_second_listen"),
            (
                "Check feature=take pairs in independent listening notes.",
                "Look up a comma-separated feature=take witness in second-pass notes.",
            ),
            (SESSION, Parameter(("witness", "feature_take_pairs"))),
        ),
        Tool(
            "record",
            ("record_take_selection", "save_covering_takes"),
            (
                "Save the unique minimum using agreeing second-listen evidence.",
                "File corroborated covering takes with their review reference.",
            ),
            (
                SESSION,
                Parameter(("takes", "selection")),
                Parameter(("review", "review_ref")),
            ),
        ),
    ),
    tasks=(
        Task(
            "raw_checks",
            (
                (
                    User(
                        (
                            "Show the screening grid for {session}, not a recommendation.",
                            "Which sounds were checked on each individual take in {session}? Include the unchecked cells.",
                            "Pull the original per-take feature matrix for {session}.",
                        )
                    ),
                    Call("matrix", session="{session}"),
                    Assistant(("{result.columns}: {result.rows}. {result.key}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "coverage_gaps",
            (
                (
                    User(
                        (
                            "Which target sounds in {session} are missing outright, and which are still unconfirmed?",
                            "Check whether any feature is absent from every take of {session}; keep unchecked gaps separate.",
                            "For {session}, summarize known and suspected coverage gaps without picking takes.",
                        )
                    ),
                    Call("gaps", session="{session}"),
                    Assistant(
                        (
                            "Confirmed absent: {result.absent}. Unconfirmed: {result.unconfirmed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "listen_note",
            (
                (
                    User(
                        (
                            "Read only the second listening note for {session} pair {probe} (sound=take).",
                            "For {session}, did the independent listener witness {probe}? Give the source ref.",
                            "Check the separate listening record for {probe} in {session}; do not choose a set.",
                        )
                    ),
                    Call("listen", session="{session}", witness="{probe}"),
                    Assistant(("{result.ref}: {result.findings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_witnesses",
            (
                (
                    User(
                        (
                            "Compare both listening records for {probe} in {session} (sound=take), without selecting any takes.",
                            "Show what initial screening and independent review each say about {probe} in {session}.",
                            "For {session}, check the two evidence sources for {probe}. Report both observations only.",
                        )
                    ),
                    Call("matrix", session="{session}", save_as="primary"),
                    Call("listen", session="{session}", witness="{probe}"),
                    Assistant(
                        (
                            "First pass {probe}: {screening} ({primary.key}). Second pass {result.ref}: {result.findings}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            _conditional(outcome)
            for outcome in ("agrees", "disagrees", "tie", "absent", "unsettled")
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("matrix", _matrix),
        ("gaps", _gaps),
        ("solve", _solve),
        ("listen", _listen),
        ("record", _record),
    )
}
