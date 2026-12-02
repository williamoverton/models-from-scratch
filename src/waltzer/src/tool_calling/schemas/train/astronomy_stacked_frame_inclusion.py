"""Present stack membership as a policy choice, not an exposure verdict."""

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


def _build_archive():
    rng = Random(83641)
    outcomes = ["agree"] * 210 + ["cut", "membership", "both"] * 70
    rng.shuffle(outcomes)
    codes = iter(map(str, rng.sample(range(1000, 10000), len(outcomes) * 6)))
    runs, reviews = {}, {}
    for outcome in outcomes:
        stack, ref, draft, *frames = (next(codes) for _ in range(6))
        limit = rng.randint(20, 36)  # Tenths of an arcsecond FWHM.
        offsets = [rng.randint(-10, 10) for _ in frames]
        boundary = rng.randrange(len(frames))
        offsets[boundary] = rng.randint(-1, 2)
        automated = tuple(limit + offset for offset in offsets)
        runs[stack] = limit, tuple(zip(frames, automated)), ref, draft

        review_limit = (
            limit + rng.choice((-2, -1, 1, 2)) if outcome in {"cut", "both"} else limit
        )
        operator = []
        for i, offset in enumerate(offsets):
            keep = offset <= 0
            if i == boundary and outcome in {"membership", "both"}:
                keep = not keep
            measured = offset + rng.choice((-1, 0, 1))
            operator.append(
                review_limit + (min(measured, 0) if keep else max(measured, 1))
            )
        reviews[ref] = review_limit, tuple(reversed(tuple(zip(frames, operator))))
    return runs, reviews


RUNS, REVIEWS = _build_archive()


def _members(rows, limit=None):
    return tuple(
        sorted(frame for frame, width in rows if limit is None or width <= limit)
    )


def _list(members):
    return ", ".join(members) or "none"


def _metrics(stack):
    limit, rows, _, _ = RUNS[stack]
    return {
        "cut": f"{limit / 10:.1f} arcsec",
        "fwhm": ", ".join(f"{frame}: {width / 10:.1f}" for frame, width in rows),
    }


def _compare(stack):
    limit, rows, ref, _ = RUNS[stack]
    return {
        "all": _list(_members(rows)),
        "sharp": _list(_members(rows, limit)),
        "cut": f"{limit / 10:.1f} arcsec",
        "review": ref,
    }


def _preview(stack, policy):
    limit, rows, _, _ = RUNS[stack]
    if policy not in {"all", "sharp"}:
        return {"error": "Unknown policy"}
    kept = _members(rows, limit if policy == "sharp" else None)
    return {
        "kept": _list(kept),
        "omitted": _list(_members(tuple(row for row in rows if row[0] not in kept))),
    }


def _review(ref):
    limit, rows = REVIEWS[ref]
    return {"sharp": _list(_members(rows, limit)), "cut": f"{limit / 10:.1f} arcsec"}


def _agrees(stack):
    automated = _compare(stack)
    operator = _review(automated["review"])
    return (automated["sharp"], automated["cut"]) == (
        operator["sharp"],
        operator["cut"],
    )


def _save(stack, policy, ref):
    if policy != "sharp" or ref != RUNS[stack][2] or not _agrees(stack):
        return {"error": "Sharp policy has no agreeing review"}
    return {"draft": RUNS[stack][3], "stack_rebuilt": False}


def _cases(rng, count, agrees=None):
    pool = tuple(stack for stack in RUNS if agrees is None or _agrees(stack) == agrees)
    for stack in rng.sample(pool, count):
        yield {
            "stack": stack,
            "ref": RUNS[stack][2],
            "policy": rng.choice(("all", "sharp")),
        }


STACK = Parameter(("stack", "stack_key"))
POLICY = Parameter(("policy", "inclusion_mode"))
REF = Parameter(("ref", "review_key"))
COMPARE = Call("compare", stack="{stack}", save_as="comparison")
VERIFY = (
    User(
        (
            "For {stack}, compare all and sharp. Save a sharp draft only if the independent review keeps the same frames at the same cut. Don't rebuild.",
            "Show me both inclusion policies on {stack}. If the operator's review agrees on the cut and the sharp frame list, save that draft, not a new image.",
            "Before saving a sharp-policy draft for {stack}, compare it with all and check the cut and sharp membership against the independent review. No restack.",
        )
    ),
    COMPARE,
    Call("review", ref="{comparison.review}", save_as="independent"),
)

SCHEMA = Schema(
    "astronomy_stacked_frame_inclusion",
    tools=(
        Tool(
            "metrics",
            ("read_stack_seeing", "registered_frame_widths"),
            (
                "Read automated FWHM and the configured sharp cutoff.",
                "List measured star widths and the stack's seeing limit.",
            ),
            (STACK,),
        ),
        Tool(
            "compare",
            ("compare_stack_policies", "stack_membership_options"),
            (
                "Compare all versus sharp membership and locate the operator review.",
                "Show both selectable frame sets and the independent review key.",
            ),
            (STACK,),
        ),
        Tool(
            "preview",
            ("preview_stack_policy", "stack_selection_preview"),
            (
                "Preview kept and omitted frames for one named policy: all or sharp.",
                "List membership for a chosen inclusion mode without changing it.",
            ),
            (STACK, POLICY),
        ),
        Tool(
            "review",
            ("read_operator_stack_review", "independent_seeing_selection"),
            (
                "Read the sharp selection from independent operator measurements by review key.",
                "Look up the operator's independently measured cut and membership.",
            ),
            (REF,),
        ),
        Tool(
            "save",
            ("save_stack_selection_draft", "stage_inclusion_policy"),
            (
                "Save the reviewed sharp policy as a draft; never rebuild.",
                "Record a verified inclusion draft without changing exposures.",
            ),
            (STACK, POLICY, REF),
        ),
    ),
    tasks=(
        Task(
            "measurements",
            (
                (
                    User(
                        (
                            "For {stack}, show the measured FWHM for each registered frame and the configured cut. Don't choose a policy.",
                            "What star widths and cutoff went into {stack}? I need numbers, not an inclusion decision.",
                            "Read {stack}'s automated seeing measurements and sharp limit. Don't touch the selection.",
                        )
                    ),
                    Call("metrics", stack="{stack}"),
                    Assistant(
                        ("FWHM in arcsec: {result.fwhm}. Sharp cut: {result.cut}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_only",
            (
                (
                    User(
                        (
                            "Compare all and sharp for {stack} so I can decide. Don't save a choice or call the excluded frames defective.",
                            "Which frames would all keep versus sharp in {stack}? Leave the selected policy alone.",
                            "Show both possible frame lists for {stack}, with no recommendation or changes.",
                        )
                    ),
                    COMPARE,
                    Assistant(
                        (
                            "All: {comparison.all}. Sharp (up to {comparison.cut}): {comparison.sharp}. That's a selection rule, not a defect judgment.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_one",
            (
                (
                    User(
                        (
                            "Preview just the {policy} policy for {stack}. Which frames would it keep and omit? Don't apply it.",
                            "I'd like a dry look at {policy} for {stack}, not a comparison or a rebuild.",
                            "List kept and omitted exposures if I chose {policy} for {stack}. This isn't approval to change anything.",
                        )
                    ),
                    Call("preview", stack="{stack}", policy="{policy}"),
                    Assistant(
                        (
                            "{policy} keeps {result.kept}; omits {result.omitted}. Selection wasn't changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "operator_view",
            (
                (
                    User(
                        (
                            "For {stack}, what membership and cut did the operator record in independent review {ref}?",
                            "Read note {ref} for {stack}. I need the operator's sharp list, not the pipeline's list.",
                            "From review {ref} on {stack}, tell me the separately measured sharp selection and its threshold.",
                        )
                    ),
                    Call("review", ref="{ref}"),
                    Assistant(
                        (
                            "The operator's review keeps {result.sharp} at a {result.cut} cut.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "review_agrees",
            (
                VERIFY
                + (
                    Call(
                        "save",
                        stack="{stack}",
                        policy="sharp",
                        ref="{comparison.review}",
                    ),
                    Assistant(
                        (
                            "All keeps {comparison.all}; sharp keeps {comparison.sharp} at {comparison.cut}. Review agrees. Saved draft {result.draft}; no rebuild.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "review_differs",
            (
                VERIFY
                + (
                    Assistant(
                        (
                            "All keeps {comparison.all}. Sharp keeps {comparison.sharp} at {comparison.cut}; the independent review keeps {independent.sharp} at {independent.cut}. They don't agree, so I didn't save a draft or rebuild.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "metrics": (direct_case, _metrics),
    "compare": (direct_case, _compare),
    "preview": (direct_case, _preview),
    "review": (direct_case, _review),
    "save": (direct_case, _save),
}
