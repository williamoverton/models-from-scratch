"""Apply course rules without treating a different argument as a revision."""

from functools import partial
from hashlib import sha256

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


def _policy(work):
    cutoff, attempts = sha256(work.encode()).digest()[:2]
    return {
        "replace_by": f"{14 + cutoff % 5:02d}:00",
        "separate_by": "21:00" if attempts % 3 else "closed",
    }


def _current(work):
    score, thesis = sha256(work.encode()).digest()[2:4]
    return {
        "submission": f"S-{work}",
        "score": 64 + score % 30,
        "argument": f"A{thesis % 4 + 1}",
    }


def _draft(work, draft):
    hour, minute, thesis = sha256(f"{work}/{draft}".encode()).digest()[:3]
    current = _current(work)
    return {
        "original": current["argument"],
        "draft_argument": ("undeclared" if thesis % 6 == 0 else f"A{thesis % 4 + 1}"),
        "received": f"{12 + hour % 11:02d}:{minute % 60:02d}",
        "submission": current["submission"],
    }


def _route(work, draft):
    evidence = _draft(work, draft)
    policy = _policy(work)
    if evidence["draft_argument"] == evidence["original"]:
        return 0 if evidence["received"] <= policy["replace_by"] else 2
    return (
        1
        if (
            evidence["draft_argument"] != "undeclared"
            and policy["separate_by"] != "closed"
            and evidence["received"] <= policy["separate_by"]
        )
        else 2
    )


def _replace(submission, draft):
    if _route(submission.removeprefix("S-"), draft) != 0:
        return {"status": "unchanged", "submission": submission}
    return {"status": "replaced", "submission": submission, "draft": draft}


def _separate(work, draft):
    if _route(work, draft) != 1:
        return {"status": "unchanged"}
    return {
        "status": "filed separately",
        "attempt": f"T-{work}-{draft}",
        "original": _current(work)["submission"],
    }


def _cases(rng, count, *, branch=None):
    for _ in range(count):
        while True:
            work = f"{rng.choice(('CIV', 'LIT', 'ETH', 'HIS'))}-{rng.randrange(1000, 9999)}"
            draft = f"D{rng.randrange(1000, 9999)}"
            if branch is None or _route(work, draft) == branch:
                yield {"work": work, "draft": draft}
                break


WORK = Parameter(("work", "assignment_ref"))
DRAFT = Parameter(("draft", "revision_ref"))
REVIEW = User(
    (
        "Handle draft {draft} for {work}. Replace the original only for the same argument by the replacement cutoff. File a known different argument separately only if policy allows and it arrived in time; otherwise leave it alone.",
        "For {work}, process {draft} under course rules: an on-time rewrite of the same argument replaces the submission; a different argument gets its own attempt only inside the separate-attempt window. Make no other changes.",
        "Review {draft} for {work}. Use the recorded arrival time. If policy permits it, replace for the same argument or file separately for a known new argument. If neither route qualifies, keep the original untouched.",
    )
)
POLICY = Call("policy", work="{work}", save_as="rules")
DRAFT_EVIDENCE = Call("draft", work="{work}", draft="{draft}", save_as="comparison")

SCHEMA = Schema(
    id="education_assignment_resubmission_rules",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_resubmission_policy", "get_attempt_windows"),
            (
                "Read replacement and separate-attempt deadlines for an assignment, in local time.",
                "Find course cutoffs for replacing work and submitting a separate argument.",
            ),
            (WORK,),
        ),
        Tool(
            "draft",
            ("compare_draft_arguments", "read_draft_intake"),
            (
                "Read draft arrival time and compare registered argument IDs against the current submission.",
                "Read the submission reference and both argument IDs; an undeclared argument cannot be classified.",
            ),
            (WORK, DRAFT),
        ),
        Tool(
            "current",
            ("read_graded_submission", "lookup_current_attempt"),
            (
                "Read the official submission reference, existing score and current argument ID.",
                "Look up the graded attempt without looking at a draft or changing anything.",
            ),
            (WORK,),
        ),
        Tool(
            "replace",
            ("replace_submitted_draft", "apply_ontime_revision"),
            (
                "Replace the named official submission with the supplied on-time revision of the same argument.",
                "Apply an eligible draft to the original submission rather than add another attempt.",
            ),
            (Parameter(("submission", "original_ref")), DRAFT),
        ),
        Tool(
            "separate",
            ("file_separate_argument", "add_new_argument_attempt"),
            (
                "File the draft as a distinct argument attempt, keeping the graded original.",
                "Create a separate attempt for an eligible new argument without replacing the existing submission.",
            ),
            (WORK, DRAFT),
        ),
    ),
    tasks=(
        Task(
            "process_a",
            (
                (
                    REVIEW,
                    POLICY,
                    DRAFT_EVIDENCE,
                    Call(
                        "replace", submission="{comparison.submission}", draft="{draft}"
                    ),
                    Assistant(
                        (
                            "{comparison.draft_argument} matches the original, and {comparison.received} meets the {rules.replace_by} cutoff. I replaced {result.submission} with {result.draft}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=0),
        ),
        Task(
            "process_b",
            (
                (
                    REVIEW,
                    POLICY,
                    DRAFT_EVIDENCE,
                    Call("separate", work="{work}", draft="{draft}"),
                    Assistant(
                        (
                            "{comparison.draft_argument} differs from {comparison.original} and arrived within the separate-attempt window. I filed {result.attempt}; {result.original} is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=1),
        ),
        Task(
            "process_c",
            (
                (
                    REVIEW,
                    POLICY,
                    DRAFT_EVIDENCE,
                    Assistant(
                        (
                            "I made no change to {comparison.submission}. The draft argument is {comparison.draft_argument} (original: {comparison.original}), received at {comparison.received}. Replacement cutoff: {rules.replace_by}; separate attempts: {rules.separate_by}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "For {work}, how long do we have to replace a submission or file a new argument? Don't file anything.",
                            "Read both resubmission windows for {work}; I just need the policy.",
                            "What are the revision and separate-attempt cutoffs for {work}? No draft action yet.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "Replacement cutoff: {rules.replace_by}. Separate-attempt cutoff: {rules.separate_by}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "draft_only",
            (
                (
                    User(
                        (
                            "Compare the registered argument for {draft} with the current one in {work}; include the arrival time. Don't submit it.",
                            "What did intake record for {draft} on {work}, and what argument is already on file? Just report.",
                            "Before I decide about {work}, show the argument IDs for {draft} and the original, plus the draft's arrival time.",
                        )
                    ),
                    DRAFT_EVIDENCE,
                    Assistant(
                        (
                            "Original: {comparison.original}. Draft: {comparison.draft_argument}, received at {comparison.received}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "grade_only",
            (
                (
                    User(
                        (
                            "What's the existing score and submission reference for {work}? Don't look up a draft.",
                            "Read the graded attempt for {work}; I want its reference and score, no changes.",
                            "I only need the recorded grade and submission ID for {work}.",
                        )
                    ),
                    Call("current", work="{work}"),
                    Assistant(("{result.submission} has a score of {result.score}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "draft": (direct_case, _draft),
    "current": (direct_case, _current),
    "replace": (direct_case, _replace),
    "separate": (direct_case, _separate),
}
