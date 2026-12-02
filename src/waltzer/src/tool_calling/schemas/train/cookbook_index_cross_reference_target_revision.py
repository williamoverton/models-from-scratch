"""Resolve split cookbook references using a pinned proof and stable target IDs."""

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


def _fixtures():
    rng = Random(43913)
    worlds = [
        (split, side, printed)
        for split in (False, True)
        for side in range(2)
        for printed in range(3)
    ] * 180
    rng.shuffle(worlds)
    refs = rng.sample(range(1000, 9999), len(worlds))
    ids = iter(rng.sample(range(1000, 9999), 3 * len(refs)))
    for ref, (split, side, printed) in zip(refs, worlds):
        retired, left, right = (f"E{next(ids)}" for _ in range(3))
        older = rng.randint(2, 8)
        pinned = older + rng.randint(1, 3)
        new_target, older_target = (left, right) if side == 0 else (right, left)
        if split:
            pinned_targets = rng.sample([left, right], 2)
        else:
            pinned_targets = [new_target]
        galley = (left, right, retired)[printed]
        proofs = {older: [older_target], pinned: pinned_targets}
        if rng.getrandbits(1):
            proofs[pinned + rng.randint(1, 3)] = [rng.choice((left, right))]
        yield f"X{ref}", (retired, pinned, proofs, galley)


_REFS = dict(_fixtures())


def _ticket(ref):
    retired, pinned, _, _ = _REFS[ref]
    return {"retired": retired, "pinned": pinned}


def _proof(ref, revision):
    _, _, proofs, _ = _REFS[ref]
    targets = proofs.get(int(revision), ())
    if len(targets) == 1:
        return {"target": targets[0]}
    return {"candidates": ", ".join(targets) or "none"}


def _history(ref):
    _, pinned, proofs, _ = _REFS[ref]
    return {"revisions": ", ".join(map(str, sorted(proofs))), "pinned": pinned}


def _galley(ref):
    return {"target": _REFS[ref][3]}


def _retarget(ref, revision, target):
    _, pinned, _, _ = _REFS[ref]
    if str(pinned) != revision or _proof(ref, revision).get("target") != target:
        return {"status": "not saved: no unique pinned proof for that target"}
    return {"target": target}


def _cases(rng, count, *, branch=None):
    pool = []
    for ref, (_, pinned, proofs, galley) in _REFS.items():
        targets = proofs[pinned]
        split = len(targets) > 1
        if split:
            status = "split_possible" if galley in targets else "split_excluded"
        else:
            status = "match" if galley == targets[0] else "mismatch"
        if branch not in (None, "split" if split else "unique", status):
            continue
        pool.append(dict(ref=ref, revision=str(min(proofs))))
    return rng.sample(pool, count)


REF = Parameter(("ref", "xref_id"))
REV = Parameter(("revision", "proof_rev"))
TARGET = Parameter(("target", "entry_id"))
TICKET = Call("ticket", ref="{ref}", save_as="ticket")
PROOF = Call("proof", ref="{ref}", revision="{ticket.pinned}", save_as="proof")
GALLEY = Call("galley", ref="{ref}", save_as="galley")
FIX = User(
    (
        "Update cookbook cross-reference {ref} in the draft if its pinned proof names one successor. If it splits, leave it alone.",
        "Retarget {ref} using the proof revision pinned on its ticket. Save only a uniquely supported entry ID.",
        "Please reconcile {ref} in the draft: use the exact pinned revision, and make no edit when more than one successor is listed.",
    )
)
VERIFY = User(
    (
        "Does the galley target for {ref} agree with the pinned proof? Leave the draft untouched.",
        "Check {ref} in the galley against the ticket's exact proof revision, without editing.",
        "Compare the actual galley link for {ref} with its pinned proof. Flag an ambiguous proof rather than guessing.",
    )
)


def _fix_trace(split):
    if split:
        return (
            FIX,
            TICKET,
            PROOF,
            Assistant(
                (
                    "Revision {ticket.pinned} lists {proof.candidates}; I left {ref} unchanged.",
                )
            ),
        )
    return (
        FIX,
        TICKET,
        PROOF,
        Call(
            "retarget", ref="{ref}", revision="{ticket.pinned}", target="{proof.target}"
        ),
        Assistant(
            (
                "Saved {ref} → {result.target} in the draft, using proof revision {ticket.pinned}.",
            )
        ),
    )


def _verify_trace(branch):
    if branch in ("split_possible", "split_excluded"):
        verdict = (
            "The galley target is a candidate, but the proof doesn't verify it uniquely."
            if branch == "split_possible"
            else "The galley target is not a candidate: definite mismatch, even though the split is unresolved."
        )
        reply = (
            "Galley: {galley.target}. Proof {ticket.pinned} lists {proof.candidates}. "
            + verdict
        )
    else:
        verdict = "They agree." if branch == "match" else "They disagree."
        reply = (
            "Galley: {galley.target}. Proof {ticket.pinned}: {proof.target}. " + verdict
        )
    return VERIFY, GALLEY, TICKET, PROOF, Assistant((reply,))


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("ticket", _ticket),
        ("proof", _proof),
        ("history", _history),
        ("galley", _galley),
        ("retarget", _retarget),
    )
}
SCHEMA = Schema(
    id="cookbook_index_cross_reference_target_revision",
    tools=(
        Tool(
            "ticket",
            ("read_xref_ticket", "xref_pin"),
            (
                "Read the retired target and pinned revision.",
                "Find which proof the split ticket pins.",
            ),
            (REF,),
        ),
        Tool(
            "proof",
            ("read_target_proof", "proof_successors"),
            (
                "Get supported target IDs in one exact proof.",
                "Read the split candidates at the supplied revision.",
            ),
            (REF, REV),
        ),
        Tool(
            "history",
            ("list_proof_revisions", "xref_proof_history"),
            (
                "List archived revisions and the active pin.",
                "Show which proof versions exist for a reference.",
            ),
            (REF,),
        ),
        Tool(
            "galley",
            ("read_galley_target", "typeset_xref"),
            (
                "Read the target actually linked in the galley.",
                "Inspect the typeset link independently of the proof.",
            ),
            (REF,),
        ),
        Tool(
            "retarget",
            ("save_xref_target", "draft_repoint"),
            (
                "Save a target supported by the pinned proof.",
                "Update the draft link using its exact proof revision.",
            ),
            (REF, REV, TARGET),
        ),
    ),
    tasks=(
        Task(
            "older_proof",
            (
                (
                    User(
                        (
                            "What target ID does revision {revision} name for {ref}? Use that revision only.",
                            "Read proof {revision} for {ref} and tell me which entry ID it supports.",
                            "I need the successor from the archived {ref} proof, revision {revision}.",
                        )
                    ),
                    Call("proof", ref="{ref}", revision="{revision}"),
                    Assistant(("Revision {revision} names {result.target}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "history",
            (
                (
                    User(
                        (
                            "Which proof revisions are on file for {ref}, and which one is pinned?",
                            "List the archived proofs for {ref} by revision and show the pin.",
                            "Give me the proof revision inventory for {ref}, marking its pinned revision.",
                        )
                    ),
                    Call("history", ref="{ref}"),
                    Assistant(
                        ("On file: {result.revisions}. Pinned: {result.pinned}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "galley_only",
            (
                (
                    User(
                        (
                            "Which target is the galley actually linking for {ref}? Don't look up the intended correction.",
                            "Read the typeset link for {ref}; I want the actual destination ID.",
                            "Show me the current galley target for {ref}, not a proposed successor.",
                        )
                    ),
                    GALLEY,
                    Assistant(("The galley links to {galley.target}.",)),
                ),
            ),
            _cases,
        ),
        Task("fix_unique", (_fix_trace(False),), partial(_cases, branch="unique")),
        Task("fix_split", (_fix_trace(True),), partial(_cases, branch="split")),
        *(
            Task(
                f"verify_{branch}",
                (_verify_trace(branch),),
                partial(_cases, branch=branch),
            )
            for branch in ("match", "mismatch", "split_possible", "split_excluded")
        ),
    ),
    offer_all_tools=True,
)
