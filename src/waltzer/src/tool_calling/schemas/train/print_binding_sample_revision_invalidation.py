"""Invalidate only a binding sample whose checked job parameters changed."""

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


_VALUES = (
    ("saddle-stitch", "loop-stitch", "PUR-bind", "thread-sewn"),
    (80, 90, 95, 100, 105, 110, 120, 125),
    (32, 36, 40, 44, 48, 52, 56, 60, 64),
    ("dock A", "dock B", "counter pickup", "courier desk", "client pickup"),
)
_FIELDS = ("method", "caliper_um", "pages", "pickup")
_LABELS = ("binding method", "text stock caliper", "page count")
_SUFFIXES = ("", " um", " pages")


def _records():
    """Generate approval snapshots, current tickets, and an unrelated approval."""
    rng = Random(84751)
    masks = [mask for mask in range(32) for _ in range(190 if mask < 16 else 25)]
    rng.shuffle(masks)
    ids = iter(rng.sample(range(0x10000, 0x100000), 7 * len(masks)))
    for mask in masks:
        job, approval, current_binding, cover, old_rev, new_rev, other_job = (
            f"{next(ids):05X}" for _ in range(7)
        )
        before = tuple(rng.choice(domain) for domain in _VALUES)
        after = tuple(
            rng.choice(tuple(value for value in domain if value != old))
            if mask & (1 << i)
            else old
            for i, (domain, old) in enumerate(zip(_VALUES, before))
        )
        if mask & 16:
            owner = other_job
        else:
            current_binding = approval
            owner = job
        # Even unchanged binding parameters can occur on a new job revision.
        rev = new_rev if mask or rng.choice((True, False)) else old_rev
        yield (
            job,
            (approval, current_binding, cover, (owner, old_rev, before), (rev, after)),
        )


_JOBS = dict(_records())
_SNAPSHOTS = {approval: snapshot for approval, _, _, snapshot, _ in _JOBS.values()}
_SNAPSHOTS.update(
    {
        binding: (job, *latest)
        for job, (approval, binding, _, _, latest) in _JOBS.items()
        if binding != approval
    }
)


def _snapshot(approval):
    """Read what the approved sample actually covered."""
    job, revision, values = _SNAPSHOTS[approval]
    return {"job": job, "revision": revision, **dict(zip(_FIELDS, values))}


def _latest(job):
    """Read the latest job revision independently of approval snapshots."""
    revision, values = _JOBS[job][4]
    return {"revision": revision, **dict(zip(_FIELDS, values))}


def _approval_index(job):
    """Read the separate binding and cover-proof approval references."""
    _, binding, cover, _, _ = _JOBS[job]
    return {"binding": binding, "cover_proof": cover}


def _changes(before, after):
    """Identify changes in binding-relevant fields only."""
    return tuple(i for i in range(len(_LABELS)) if before[i] != after[i])


def _invalidate(approval, revision):
    """Mark only the sample stale against the identified current revision."""
    job, _, before = _SNAPSHOTS[approval]
    if job not in _JOBS:
        return {"status": "refused"}
    current, after = _JOBS[job][4]
    if revision != current or not _changes(before, after):
        return {"status": "refused"}
    return {"status": "marked stale"}


def _cases(rng, count, *, branch=None):
    """Sample distinct jobs in each comparison branch without replacement."""
    eligible = []
    for job, (approval, _, _, (owner, _, before), (_, after)) in _JOBS.items():
        changed = _changes(before, after)
        if owner != job:
            route = "foreign_snapshot"
        elif len(changed) > 1:
            route = "multiple_binding_changes"
        elif changed:
            route = ("method_changed", "caliper_changed", "pagination_changed")[
                changed[0]
            ]
        else:
            route = "binding_unchanged"
        if branch is None or branch == route:
            details = "; ".join(
                f"{_LABELS[i]} {before[i]} to {after[i]}{_SUFFIXES[i]}" for i in changed
            )
            eligible.append({"job": job, "approval": approval, "changes": details})
    return rng.sample(eligible, count)


JOB = Parameter(("job", "print_order"))
APPROVAL = Parameter(("approval", "sample_approval"))
REVISION = Parameter(("revision", "current_revision"))
SNAPSHOT = Call("snapshot", approval="{approval}", save_as="approved")
LATEST = Call("latest", job="{job}", save_as="current")
REVIEW = User(
    (
        "Check binding sample approval {approval} against the latest ticket for {job}. Mark only that approval stale if it's for this job and method, stock caliper or page count changed. Leave other approvals alone.",
        "For {job}, compare the binding snapshot {approval} with the current revision. Invalidate that sample only for a matching job with a binding method, text stock caliper or pagination change. Don't touch cover proof approval.",
        "Does {approval} still cover binding on {job}? Mark it stale only if it belongs to this job and the current method, caliper or page count differs. Pickup and other approvals are out of scope.",
    )
)


def _review_trace(branch):
    """Check snapshot ownership and binding-relevant differences before writing."""
    steps = (REVIEW, SNAPSHOT, LATEST)
    if branch == "foreign_snapshot":
        return (
            *steps,
            Assistant(
                (
                    "No approval changed. {approval} belongs to {approved.job}, not {job}.",
                )
            ),
        )
    if branch == "binding_unchanged":
        return (
            *steps,
            Assistant(
                (
                    "Left {approval} in place: the method, text stock caliper and page count match the latest ticket. No other approval changed.",
                )
            ),
        )
    return (
        *steps,
        Call("invalidate", approval="{approval}", revision="{current.revision}"),
        Assistant(
            (
                "Marked binding approval {approval} stale: {changes}. Cover-proof and other approvals were left alone.",
            )
        ),
    )


SIMULATIONS = {
    "snapshot": (direct_case, _snapshot),
    "latest": (direct_case, _latest),
    "index": (direct_case, _approval_index),
    "invalidate": (direct_case, _invalidate),
}

SCHEMA = Schema(
    id="print_binding_sample_revision_invalidation",
    offer_all_tools=True,
    tools=(
        Tool(
            "snapshot",
            ("read_binding_snapshot", "approved_sample_spec"),
            (
                "Read the job and parameters saved at binding approval.",
                "Get the original job revision and approved binding sample settings.",
            ),
            (APPROVAL,),
        ),
        Tool(
            "latest",
            ("read_latest_print_ticket", "current_job_spec"),
            (
                "Read the revision and parameter values on the latest ticket.",
                "Get current binding settings and pickup instructions.",
            ),
            (JOB,),
        ),
        Tool(
            "index",
            ("read_job_approvals", "list_sample_signoffs"),
            (
                "Read binding and cover-proof approval references separately.",
                "List the job's two distinct approval records.",
            ),
            (JOB,),
        ),
        Tool(
            "invalidate",
            ("mark_binding_sample_stale", "invalidate_binding_approval"),
            (
                "Mark one binding approval stale against a current revision.",
                "Invalidate only the named binding sample approval.",
            ),
            (APPROVAL, REVISION),
        ),
        Tool(
            "approve",
            ("approve_new_binding_sample", "sign_binding_sample"),
            (
                "Approve a newly inspected binding sample for a job revision.",
                "Sign a physical binding sample, not an older approval.",
            ),
            (JOB, REVISION, Parameter(("sample", "sample_ref"))),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review_trace(branch),), partial(_cases, branch=branch))
            for branch in (
                "binding_unchanged",
                "method_changed",
                "caliper_changed",
                "pagination_changed",
                "multiple_binding_changes",
                "foreign_snapshot",
            )
        ),
        Task(
            "read_approved_binding",
            (
                (
                    User(
                        (
                            "What binding setup was approved in {approval}? Don't review the latest revision.",
                            "Show the original sample snapshot for {approval}, including its job and revision.",
                            "Get the recorded method, stock caliper and page count from approval {approval}.",
                        )
                    ),
                    SNAPSHOT,
                    Assistant(
                        (
                            "{approved.job} revision {approved.revision}: {approved.method}, {approved.caliper_um} um text stock, {approved.pages} pages.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_current_binding",
            (
                (
                    User(
                        (
                            "Read the current binding setup on {job}, not the one that was approved.",
                            "What method, text stock caliper and page count does the latest ticket for {job} specify?",
                            "Find the latest job revision and its binding settings for {job}; no changes.",
                        )
                    ),
                    LATEST,
                    Assistant(
                        (
                            "Revision {current.revision}: {current.method}, {current.caliper_um} um text stock, {current.pages} pages.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_separate_signoffs",
            (
                (
                    User(
                        (
                            "Which binding and cover proof approvals are on {job} now? Just list the references.",
                            "Pull the two approval IDs for {job}, one for the binding sample and one for the cover proof.",
                            "Find the separate signoffs for {job}; don't compare revisions or invalidate anything.",
                        )
                    ),
                    Call("index", job="{job}"),
                    Assistant(
                        (
                            "Binding sample approval {result.binding}; cover-proof approval {result.cover_proof}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
