"""Keep original toy receipts immutable and distinguish replacement totals from deltas."""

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


def _fixtures():
    rng = Random(46103)
    policies = {"v2": "replacement", "v3": "delta", "v4": "delta", "v5": "replacement"}
    originals, stubs, proofs = {}, {}, {}
    keys = iter(rng.sample(range(100000, 999999), 5400))
    for index in range(1800):
        receipt, stub, proof = (f"{prefix}{next(keys)}" for prefix in ("r", "s", "p"))
        version = rng.choice(tuple(policies))
        total = rng.randint(12, 85)
        originals[receipt] = {
            "points": total,
            "policy": version,
            "stub": stub,
            "proof": proof,
        }
        stub_points = total + rng.choice((-4, -2, 3, 5)) if index % 4 == 0 else total
        stub_policy = (
            rng.choice(tuple(v for v in policies if v != version))
            if index % 4 == 1
            else version
        )
        stubs[stub] = {"receipt": receipt, "points": stub_points, "policy": stub_policy}
        proofs[proof] = receipt
    return originals, stubs, policies, proofs


_ORIGINALS, _STUBS, _POLICIES, _PROOFS = _fixtures()


def _original(receipt):
    return {key: value for key, value in _ORIGINALS[receipt].items() if key != "proof"}


def _stub(stub):
    return _STUBS[stub]


def _policy(version):
    mode = _POLICIES[version]
    meaning = (
        "input is the corrected total"
        if mode == "replacement"
        else "input is the signed change to the original total"
    )
    return {"mode": mode, "meaning": meaning, "minimum": 0}


def _verify(receipt, stub, version):
    original = _ORIGINALS[receipt]
    if (stub, version) != (original["stub"], original["policy"]):
        return {"status": "not the linked stub and policy"}
    observed = _STUBS[stub]
    differences = [
        f"{key}: original {original[key]}, stub {observed[key]}"
        for key in ("points", "policy")
        if original[key] != observed[key]
    ]
    if observed["receipt"] != receipt:
        differences.append(f"stub names {observed['receipt']}, not {receipt}")
    if differences:
        return {"status": "conflict", "differences": "; ".join(differences)}
    return {
        "status": "matched",
        "before": original["points"],
        **_policy(version),
        "proof": original["proof"],
    }


def _corrected(mode, before, value):
    return value if mode == "replacement" else before + value


def _propose(proof, value):
    receipt = _PROOFS[proof]
    original = _ORIGINALS[receipt]
    verified = _verify(receipt, original["stub"], original["policy"])
    if verified["status"] != "matched":
        return {"status": "blocked"}
    before = verified["before"]
    after = _corrected(verified["mode"], before, int(value))
    if after < verified["minimum"]:
        return {"status": "negative total; no proposal"}
    return {
        "status": "proposal only",
        "original": before,
        "proposed": after,
        "delta": after - before,
    }


def _inputs(rng, before):
    # Both modes draw from the same pool, including literal and relative boundaries.
    return (0, 1, -1, rng.randint(2, 100), -rng.randint(2, 100), -before, -before - 1)


def _cases(rng, count, matched=None, accepted=None):
    options = [
        receipt
        for receipt, original in _ORIGINALS.items()
        if matched is None
        or (
            _verify(receipt, original["stub"], original["policy"])["status"]
            == "matched"
        )
        == matched
    ]
    for receipt in rng.sample(options, count):
        original = _ORIGINALS[receipt]
        before, version = original["points"], original["policy"]
        policy = _policy(version)
        candidates = [
            (value, _corrected(policy["mode"], before, value))
            for value in _inputs(rng, before)
        ]
        value, corrected = rng.choice(
            [
                (value, total)
                for value, total in candidates
                if accepted is None or (total >= policy["minimum"]) == accepted
            ]
        )
        yield {
            "receipt": receipt,
            "stub": original["stub"],
            "version": version,
            "value": value,
            "corrected": corrected,
        }


def _valid_proposal(rng, count):
    yield from _cases(rng, count, matched=True, accepted=True)


def _negative_proposal(rng, count):
    yield from _cases(rng, count, matched=True, accepted=False)


def _matched(rng, count):
    yield from _cases(rng, count, True)


def _conflict(rng, count):
    yield from _cases(rng, count, False)


_PROPOSE = User(
    (
        "Use {value} as the correction input for {receipt} under its pinned policy. Cross-check the carbon stub first and make a proposal only.",
        "If the original and stub agree for {receipt}, propose a correction with input {value} as defined by that policy. Keep the original untouched.",
        "For toy receipt {receipt}, the correction form input is {value}. Verify the original total and exact revision against its stub before drafting; don't apply it.",
    )
)
_AUDIT = User(
    (
        "Can the original total and policy on {receipt} be corroborated from the carbon stub? No correction needed.",
        "Cross-check the points and exact rule for {receipt}, but don't draft a correction.",
        "Verify the original and stub agree for {receipt}; I only want the evidence check.",
    )
)
_LOOKUP = Call("original", save_as="original", receipt="{receipt}")
_VERIFY = Call(
    "verify",
    save_as="check",
    receipt="{receipt}",
    stub="{original.stub}",
    version="{original.policy}",
)
_CONFLICT = Assistant(
    (
        "The sources don't agree ({check.differences}). I left the original alone and made no correction proposal.",
    )
)
_P_RECEIPT = Parameter(("receipt", "original_key"))
_P_STUB = Parameter(("stub", "carbon_ref"))
_P_VERSION = Parameter(("version", "policy_revision"))

SCHEMA = Schema(
    "timebank_receipt_correction_delta_preserves_original",
    (
        Tool(
            "original",
            ("read_original_receipt", "receipt_archive_entry"),
            (
                "Read the immutable original points, pinned policy version and linked carbon stub.",
                "Look up which version and independent stub the original receipt references.",
            ),
            (_P_RECEIPT,),
        ),
        Tool(
            "stub",
            ("read_carbon_stub", "original_stub_entry"),
            (
                "Read the independently retained stub's receipt, total and printed rule.",
                "Show what was recorded on the carbon stub, without reconciling it.",
            ),
            (_P_STUB,),
        ),
        Tool(
            "policy",
            ("read_correction_policy", "correction_input_rule"),
            (
                "Explain whether one exact revision interprets input as a replacement total or signed delta.",
                "Look up the correction input convention for a version, without reading a receipt.",
            ),
            (_P_VERSION,),
        ),
        Tool(
            "verify",
            ("corroborate_original", "check_stub_and_policy"),
            (
                "Compare original receipt ID, points and pinned policy to the linked stub; issue proof on agreement.",
                "Check a receipt, stub and exact rule against independent evidence and return the matching input mode.",
            ),
            (_P_RECEIPT, _P_STUB, _P_VERSION),
        ),
        Tool(
            "propose",
            ("propose_receipt_correction", "preview_points_adjustment"),
            (
                "Use verified proof and the raw correction input to propose a new total; preserve the original.",
                "Draft a separate correction from corroboration proof and policy-defined value; never apply it.",
            ),
            (
                Parameter(("proof", "corroboration_ref")),
                Parameter(("value", "form_input")),
            ),
        ),
    ),
    (
        Task(
            "propose_corroborated",
            (
                (
                    _PROPOSE,
                    _LOOKUP,
                    _VERIFY,
                    Call("propose", proof="{check.proof}", value="{value}"),
                    Assistant(
                        (
                            "{original.policy} uses {check.mode}. Proposal: {result.proposed} points (change {result.delta}); the original {result.original} points remain intact.",
                        )
                    ),
                ),
            ),
            _valid_proposal,
        ),
        Task(
            "propose_negative_total",
            (
                (
                    _PROPOSE,
                    _LOOKUP,
                    _VERIFY,
                    Assistant(
                        (
                            "Both sources confirm {check.before} original points and {original.policy} ({check.mode}). Input {value} would yield {corrected} points, below the minimum of {check.minimum}. No proposal; the original is unchanged.",
                        )
                    ),
                ),
            ),
            _negative_proposal,
        ),
        Task("propose_disputed", ((_PROPOSE, _LOOKUP, _VERIFY, _CONFLICT),), _conflict),
        Task(
            "audit_matched",
            (
                (
                    _AUDIT,
                    _LOOKUP,
                    _VERIFY,
                    Assistant(
                        (
                            "Both sources confirm {check.before} points and policy {original.policy}, which uses {check.mode}. No correction proposed.",
                        )
                    ),
                ),
            ),
            _matched,
        ),
        Task("audit_disputed", ((_AUDIT, _LOOKUP, _VERIFY, _CONFLICT),), _conflict),
        Task(
            "missing_value",
            (
                (
                    User(
                        (
                            "Get {receipt} ready for a correction, but I haven't settled on the number.",
                            "I'm considering a correction to {receipt}. What does the original show? I don't have an input yet.",
                            "Pull up {receipt} so I can figure out the correction value; don't guess it.",
                        )
                    ),
                    _LOOKUP,
                    Assistant(
                        (
                            "The original records {original.points} points under {original.policy}. I need your correction input before proposing anything.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "original_entry",
            (
                (
                    User(
                        (
                            "Read {receipt} as originally recorded, including its policy and stub reference.",
                            "What does the immutable original for {receipt} say? Don't reconcile it yet.",
                            "Which points, version and carbon reference are attached to {receipt}?",
                        )
                    ),
                    _LOOKUP,
                    Assistant(
                        (
                            "Original: {original.points} points, rule {original.policy}, carbon stub {original.stub}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "stub_entry",
            (
                (
                    User(
                        (
                            "What is printed on carbon stub {stub}?",
                            "Read the independent stub {stub} without opening the original.",
                            "Show the receipt, points and exact rule recorded on stub {stub}.",
                        )
                    ),
                    Call("stub", stub="{stub}"),
                    Assistant(
                        (
                            "Stub: {result.receipt}, {result.points} points, rule {result.policy}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_mode",
            (
                (
                    User(
                        (
                            "Is a correction input under {version} a replacement or a delta?",
                            "Explain how exact revision {version} reads the correction value.",
                            "Look up {version}: does the number replace the total or change it by that amount?",
                        )
                    ),
                    Call("policy", version="{version}"),
                    Assistant(("Mode: {result.mode}; {result.meaning}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "original": (direct_case, _original),
    "stub": (direct_case, _stub),
    "policy": (direct_case, _policy),
    "verify": (direct_case, _verify),
    "propose": (direct_case, _propose),
}
