"""Approve only the current component proof, never the production job."""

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


_COMPONENTS = ("cover", "insert", "map", "reply card")
_SCOPES = ("contrast", "reading order", "label clarity")
_BRANCHES = {
    "approve": "",
    "wrong_job": "The proof belongs to {proof.job}, not {job}.",
    "wrong_component": "The proof is for {proof.component}, not {component}.",
    "superseded": "The proof is {proof.rev}; the current {component} is {current.rev}.",
    "wrong_scope": "The proof covers {proof.scope}, not {scope}.",
    "not_pending": "The proof is {proof.state}, not pending sign-off.",
}


def _fixtures():
    rng = Random(64871)
    branches = list(_BRANCHES) * 205
    rng.shuffle(branches)
    jobs = rng.sample(range(10000, 99999), 2 * len(branches))
    proofs = rng.sample(range(10000, 99999), len(branches))
    revisions, cards, history, release, cases = {}, {}, {}, {}, []
    for i, branch in enumerate(branches):
        job, other_job = f"J{jobs[2 * i]}", f"J{jobs[2 * i + 1]}"
        proof = f"P{proofs[i]}"
        component, neighbor = rng.sample(_COMPONENTS, 2)
        scope, other_scope = rng.sample(_SCOPES, 2)
        rev = rng.randint(3, 16)
        # A neighbor may share either revision number; its revision cannot clear this gate.
        revisions[job, component] = str(rev)
        revisions[job, neighbor] = str(rng.choice((rev - 1, rev, rev + 1)))
        cards[proof] = {
            "job": other_job if branch == "wrong_job" else job,
            "component": neighbor if branch == "wrong_component" else component,
            "rev": str(rev - rng.choice((1, 2)) if branch == "superseded" else rev),
            "scope": other_scope if branch == "wrong_scope" else scope,
            "state": rng.choice(("withdrawn", "awaiting review", "already signed"))
            if branch == "not_pending"
            else "pending",
        }
        if cards[proof]["state"] == "already signed":
            history[job, component] = f"r{rev} ({scope})"
        else:
            history[job, component] = (
                f"r{rev - rng.randint(1, 2)} ({rng.choice(_SCOPES)})"
            )
        release[job] = rng.choice(
            ("not requested", "awaiting press check", "held for stock", "cleared")
        )
        cases.append(
            (branch, dict(job=job, component=component, scope=scope, ref=proof))
        )
    return revisions, cards, history, release, cases


_REVISIONS, _CARDS, _HISTORY, _RELEASE, _CASES = _fixtures()


def _cases(rng, count, *, branch=None):
    return rng.sample(
        [case for kind, case in _CASES if branch is None or kind == branch], count
    )


def _proof(ref):
    return _CARDS[ref]


def _current(job, component):
    return {"rev": _REVISIONS[job, component]}


def _history(job, component):
    return {"signed": _HISTORY[job, component]}


def _release(job):
    return {"status": _RELEASE[job]}


def _approve(ref, job, component, revision, scope):
    expected = dict(
        job=job, component=component, rev=revision, scope=scope, state="pending"
    )
    if _CARDS[ref] != expected or _REVISIONS.get((job, component)) != revision:
        return {"status": "refused"}
    return {"status": "proof signed"}


JOB = Parameter(("job", "print_job"))
COMPONENT = Parameter(("component", "piece"))
REF = Parameter(("ref", "proof_id"))
SCOPE = Parameter(("scope", "review_scope"))
REV = Parameter(("revision", "rev"))

PROOF = Call("proof", ref="{ref}", save_as="proof")
CURRENT = Call("current", job="{job}", component="{component}", save_as="current")
REVIEW = User(
    (
        "Sign {ref} only if it is pending sign-off for {scope} on the current {component} of {job}. No production release.",
        "For {job}'s {component}, approve proof {ref} for {scope} only if it is current and pending sign-off. Leave production alone.",
        "If {ref} is the pending {scope} proof for the current {component} in {job}, sign just that proof. Don't release the job.",
    )
)


def _review(branch, reason):
    steps = (REVIEW, PROOF, CURRENT)
    if branch == "approve":
        steps += (
            Call(
                "approve",
                ref="{ref}",
                job="{job}",
                component="{component}",
                revision="{current.rev}",
                scope="{scope}",
            ),
            Assistant(
                (
                    "{ref}: {result.status} for {component} r{current.rev} ({scope}) only. Production unchanged.",
                )
            ),
        )
    else:
        steps += (Assistant((reason + " No new sign-off; production unchanged.",)),)
    return Task(branch, (steps,), partial(_cases, branch=branch))


SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("proof", _proof),
        ("current", _current),
        ("history", _history),
        ("release", _release),
        ("approve", _approve),
    )
}
SCHEMA = Schema(
    "community_print_accessible_proof_approval_scope",
    (
        Tool(
            "proof",
            ("read_proof_card", "get_proof_brief"),
            (
                "Read a proof's remit and state.",
                "Find the job, piece, revision and review remit for a proof.",
            ),
            (REF,),
        ),
        Tool(
            "current",
            ("get_piece_revision", "read_component_head"),
            (
                "Find a job component's current revision.",
                "Read the issued revision of a single piece.",
            ),
            (JOB, COMPONENT),
        ),
        Tool(
            "history",
            ("last_piece_signoff", "read_proof_history"),
            (
                "Read the last scoped sign-off for a piece.",
                "Find an earlier signed component proof.",
            ),
            (JOB, COMPONENT),
        ),
        Tool(
            "release",
            ("read_press_status", "production_gate"),
            (
                "Read the job's production release status.",
                "Check press clearance without altering it.",
            ),
            (JOB,),
        ),
        Tool(
            "approve",
            ("sign_piece_proof", "record_scoped_approval"),
            (
                "Sign a current pending component proof, not the job.",
                "Record approval for one revision and remit only.",
            ),
            (REF, JOB, COMPONENT, REV, SCOPE),
        ),
    ),
    tuple(_review(branch, reason) for branch, reason in _BRANCHES.items())
    + (
        Task(
            "proof_details",
            (
                (
                    User(
                        (
                            "What revision and review remit are on proof {ref}?",
                            "Read the proof card for {ref}: which piece and what scope?",
                            "For {ref}, tell me what's under review and whether sign-off is pending.",
                        )
                    ),
                    PROOF,
                    Assistant(
                        (
                            "{proof.job}, {proof.component} r{proof.rev}: {proof.scope}; {proof.state}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "current_piece",
            (
                (
                    User(
                        (
                            "What is the current revision of the {component} in {job}?",
                            "For {job}, read the issued revision of just the {component}.",
                            "Which revision of the {component} is active on {job}?",
                        )
                    ),
                    CURRENT,
                    Assistant(("{job}'s {component} is on r{current.rev}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "prior_signoff",
            (
                (
                    User(
                        (
                            "For {job}'s {component}, tell me what the last signed proof covered.",
                            "Find the previous sign-off and remit for the {component} on {job}.",
                            "Which revision and scope were last signed for {job}'s {component}?",
                        )
                    ),
                    Call("history", job="{job}", component="{component}"),
                    Assistant(("Last signed for the {component}: {result.signed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "press_readiness",
            (
                (
                    User(
                        (
                            "What's the production release status of {job}? Don't sign anything.",
                            "Check press clearance for {job}, not proof approval.",
                            "Has {job} cleared the production gate? Read only.",
                        )
                    ),
                    Call("release", job="{job}"),
                    Assistant(("Production release for {job}: {result.status}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
