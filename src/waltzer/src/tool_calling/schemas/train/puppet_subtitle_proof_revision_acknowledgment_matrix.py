"""Carry only approvals whose exact language/cue content survived a proof revision."""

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

LANGUAGES = ("en", "fr", "es", "de", "it", "nl", "pt")
OUTCOMES = ("one_changed", "both_unchanged", "none_approved", "no_ledger")


def _fixtures():
    rng = Random(58739)
    revisions, ledgers, shows, recorded = {}, {}, {}, {}
    pools = {status: [] for status in OUTCOMES}
    audit_pools = {True: [], False: []}
    for i in range(256 * len(OUTCOMES)):
        outcome = OUTCOMES[i % len(OUTCOMES)]
        show, prior, proof, alternate = (
            f"{prefix}-{rng.getrandbits(40):010x}"
            for prefix in ("show", "proof", "proof", "proof")
        )
        lang_a, lang_b = rng.sample(LANGUAGES, 2)
        cue = rng.randrange(12, 98)
        scopes = (f"{lang_a}/{cue}", f"{lang_b}/{cue if rng.randrange(2) else cue + 1}")
        before = tuple(rng.getrandbits(48) for _ in scopes)
        changed = (
            rng.randrange(2)
            if outcome in ("one_changed", "none_approved", "no_ledger")
            else None
        )
        after = tuple(
            value ^ 1 if j == changed else value for j, value in enumerate(before)
        )
        revisions[show, proof] = (prior, scopes, before, after)
        revisions[show, alternate] = (prior, scopes, before, before[::-1])
        approvals = () if outcome == "none_approved" else scopes
        ledgers[show, prior] = None if outcome == "no_ledger" else approvals
        shows[show] = (proof, alternate)
        pools[outcome].append((show, prior, proof))
        expected = tuple(
            key
            for key, old, new in zip(scopes, before, after)
            if old == new and key in approvals
        )
        matches = (i // len(OUTCOMES)) % 2 == 0
        recorded[show, proof] = (
            expected if matches else tuple(key for key in scopes if key not in expected)
        )
        recorded[show, alternate] = ()
        if outcome != "no_ledger":
            audit_pools[matches].append((show, prior, proof))
    return revisions, ledgers, shows, recorded, pools, audit_pools


REVISIONS, LEDGERS, SHOWS, RECORDED, POOLS, AUDIT_POOLS = _fixtures()


def _line(items):
    return ", ".join(items) or "none"


def _diff(show, proof):
    prior, scopes, before, after = REVISIONS[show, proof]
    return {
        "base": prior,
        "rows": ", ".join(
            f"{key} {'same' if a == b else 'changed'}"
            for key, a, b in zip(scopes, before, after)
        ),
    }


def _review(show, base):
    approved = LEDGERS.get((show, base))
    return {"status": "missing"} if approved is None else {"approved": _line(approved)}


def _matrix_rows(scopes, carried):
    return {
        "carried": _line(carried),
        "pending": _line(key for key in scopes if key not in carried),
    }


def _record(show, proof, base):
    prior, scopes, before, after = REVISIONS[show, proof]
    approved = LEDGERS.get((show, base))
    if base != prior or approved is None:
        return {"status": "not recorded"}
    carried = tuple(
        key for key, a, b in zip(scopes, before, after) if a == b and key in approved
    )
    return {"status": "recorded", **_matrix_rows(scopes, carried)}


def _drafts(show):
    return {"candidates": _line(SHOWS[show])}


def _matrix(show, proof):
    return _matrix_rows(REVISIONS[show, proof][1], RECORDED[show, proof])


def _cases(rng, count, *, outcome=None, require_ledger=False, audit=None):
    if audit is not None:
        pool = AUDIT_POOLS[audit]
    elif outcome:
        pool = POOLS[outcome]
    else:
        pool = tuple(
            row
            for key, group in POOLS.items()
            if not require_ledger or key != "no_ledger"
            for row in group
        )
    for show, base, proof in rng.sample(pool, count):
        yield {"show": show, "base": base, "proof": proof}


CARRY = User(
    (
        "For {show}, record the approval matrix on {proof}: carry prior approvals only for unchanged language/cue rows; leave the rest pending. Don't write without the base ledger.",
        "Update {show} proof {proof} acknowledgments from its immediate base. Keep exact unchanged approvals, mark other rows pending, and stop if the base ledger is missing.",
        "Save carryover for {show} / {proof} only with its base review ledger: carry unchanged approved rows; everything else remains pending.",
    )
)


def _carry(outcome):
    steps = (
        CARRY,
        Call("diff", show="{show}", proof="{proof}", save_as="diff"),
        Call("review", show="{show}", base="{diff.base}", save_as="review"),
    )
    if outcome == "no_ledger":
        trace = (
            *steps,
            Assistant(
                (
                    "The base ledger for {diff.base} is missing. Nothing was recorded on {proof}.",
                )
            ),
        )
    else:
        trace = (
            *steps,
            Call("record", show="{show}", proof="{proof}", base="{diff.base}"),
            Assistant(
                (
                    "Recorded on {proof}: carried {result.carried}; pending {result.pending}. The base ledger was left intact.",
                )
            ),
        )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


AUDIT = User(
    (
        "Verify the saved carryover on {show} / {proof} against its cue diff and base approvals. Don't rewrite it.",
        "Read-only audit of {show} proof {proof}: were the right language/cue approvals carried from its base?",
        "Check whether {proof} on {show} kept exactly the unchanged approved rows. Report any disagreement, no changes.",
    )
)


def _audit(matches):
    finding = (
        "The carried set matches the unchanged rows approved on {diff.base}."
        if matches
        else "The carried set does not match the unchanged rows approved on {diff.base}."
    )
    trace = (
        AUDIT,
        Call("matrix", show="{show}", proof="{proof}", save_as="stored"),
        Call("diff", show="{show}", proof="{proof}", save_as="diff"),
        Call("review", show="{show}", base="{diff.base}", save_as="review"),
        Assistant(
            (
                finding
                + " Saved: carried {stored.carried}; pending {stored.pending}. No changes made.",
            )
        ),
    )
    return Task(
        "audit_match" if matches else "audit_disagreement",
        (trace,),
        partial(_cases, audit=matches),
    )


def _lookup(tool, prompts, reply, *, require_ledger=False, **args):
    return Task(
        tool,
        ((User(prompts), Call(tool, **args), Assistant((reply,))),),
        partial(_cases, require_ledger=require_ledger),
    )


SHOW = Parameter(("show", "performance"))
PROOF = Parameter(("proof", "revision_ref"))
BASE = Parameter(("base", "prior_proof"))

SCHEMA = Schema(
    id="puppet_subtitle_proof_revision_acknowledgment_matrix",
    tools=(
        Tool(
            "diff",
            ("compare_proof_rows", "subtitle_revision_diff"),
            (
                "Compare language/cue content to its base.",
                "Read proof lineage and exact row changes.",
            ),
            (SHOW, PROOF),
        ),
        Tool(
            "review",
            ("read_prior_acknowledgments", "proof_review_ledger"),
            (
                "Read approvals pinned to a prior proof.",
                "Get approved rows from a base review ledger.",
            ),
            (SHOW, BASE),
        ),
        Tool(
            "record",
            ("record_approval_carryover", "save_proof_matrix"),
            (
                "Write inherited approvals on the destination only.",
                "Persist carried and pending rows against the checked base.",
            ),
            (SHOW, PROOF, BASE),
        ),
        Tool(
            "drafts",
            ("list_draft_proofs", "proof_candidates"),
            (
                "List a show's draft destinations.",
                "Find candidate subtitle proof revisions.",
            ),
            (SHOW,),
        ),
        Tool(
            "matrix",
            ("read_current_approval_matrix", "saved_carryover_rows"),
            (
                "Read carried and pending rows on a draft proof.",
                "Inspect the saved destination matrix as recorded.",
            ),
            (SHOW, PROOF),
        ),
    ),
    tasks=(
        *(_carry(outcome) for outcome in OUTCOMES),
        _audit(True),
        _audit(False),
        _lookup(
            "diff",
            (
                "Which language/cue rows actually changed in {show} / {proof}? Don't touch approvals.",
                "Read the differences between {proof} and its base for {show}, without carrying anything.",
                "Tell me where subtitle content differs from the base of {show} proof {proof}.",
            ),
            "Versus {result.base}: {result.rows}.",
            show="{show}",
            proof="{proof}",
        ),
        _lookup(
            "review",
            (
                "What did reviewers approve on {show} proof {base}? Read only.",
                "Look up existing sign-offs on {base} for {show} without transferring them.",
                "Give me the approved language/cue rows on the {show} ledger for {base}.",
            ),
            "Approved on {base}: {result.approved}.",
            require_ledger=True,
            show="{show}",
            base="{base}",
        ),
        _lookup(
            "drafts",
            (
                "I need acknowledgments carried on {show}, but we haven't picked a destination. What are the candidates?",
                "List the {show} draft proofs before I choose where approvals should go.",
                "Which proof could receive carryover for {show}? Don't choose or record it for me.",
            ),
            "Candidate proofs: {result.candidates}. Choose a destination before carryover; nothing was recorded.",
            show="{show}",
        ),
        _lookup(
            "matrix",
            (
                "What carryover is currently recorded on {show} / {proof}?",
                "Read the saved matrix on {proof} for {show}; don't compare it to its base.",
                "Which rows are marked carried or pending on {show} proof {proof}? No audit.",
            ),
            "Saved on {proof}: carried {result.carried}; pending {result.pending}.",
            show="{show}",
            proof="{proof}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "diff": (direct_case, _diff),
    "review": (direct_case, _review),
    "record": (direct_case, _record),
    "drafts": (direct_case, _drafts),
    "matrix": (direct_case, _matrix),
}
