from datetime import date, timedelta
from functools import partial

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


def cases(rng, count, *, relation="unresolved"):
    for _ in range(count):
        anchor, candidate, protected, tag, alt_tag = rng.sample(range(120, 980), 5)
        plot = rng.randrange(10, 70)
        other_plot = plot + rng.randrange(1, 6)
        first_day = date(2026, 4, 1) + timedelta(days=rng.randrange(120))
        second_day = first_day + timedelta(days=rng.randrange(1, 15))
        if relation == "same":
            second_tag, second_plot = f"T-{tag}", plot
        elif relation == "distinct":
            second_tag, second_plot, second_day = f"T-{alt_tag}", other_plot, first_day
        else:
            second_tag, second_plot = rng.choice(
                (
                    ("unreadable", plot),
                    (f"T-{tag}", other_plot),
                    (f"T-{alt_tag}", plot),
                    (f"T-{tag}", plot),
                )
            )
            if second_tag == f"T-{tag}" and second_plot == plot:
                second_day = first_day + timedelta(days=rng.randrange(15, 61))
        yield {
            "anchor": f"R-{anchor}",
            "candidate": f"R-{candidate}",
            "protected": f"P-{protected}",
            "anchor_note": f"T-{tag}/G{plot}/{first_day}",
            "other_note": f"{second_tag}/G{second_plot}/{second_day}",
        }


def compare(anchor, anchor_note, candidate, other_note, protected):
    tag_a, plot_a, day_a = anchor_note.split("/")
    tag_b, plot_b, day_b = other_note.split("/")
    gap = abs((date.fromisoformat(day_b) - date.fromisoformat(day_a)).days)
    if tag_a == tag_b != "unreadable" and plot_a == plot_b and gap <= 14:
        action, reason = "merge", f"same tag and plot, {gap} days apart"
    elif tag_b != "unreadable" and tag_a != tag_b and plot_a != plot_b and gap == 0:
        action, reason = "split", "different readable tags and plots on the same day"
    else:
        action, reason = "field check", "tag, plot and dates are inconclusive"
    return {
        "action": action,
        "reason": reason,
        "retain": protected,
        "anchor": anchor,
        "candidate": candidate,
    }


def merge(retain, candidate):
    return {
        "retained_identity": retain,
        "linked_observation": candidate,
        "receipt": f"L-{candidate.split('-')[1]}",
    }


def split(retain, candidate):
    return {
        "retained_identity": retain,
        "new_provisional_identity": f"Q-{candidate.split('-')[1]}",
    }


def read_field_queue(anchor, candidate):
    a, b = (int(key.split("-")[1]) for key in (anchor, candidate))
    crew = ("north arborist", "survey desk", "west arborist")[(a + b) % 3]
    return {
        "docket": f"F-{a}-{b}",
        "owner": crew,
        "next_observation": "re-read both tags at their plots",
    }


def protected_history(protected):
    index = int(protected.split("-")[1])
    return {
        "first_recorded": str(date(2019, 1, 1) + timedelta(days=index)),
        "program": ("heritage inventory", "civic grove register", "memorial inventory")[
            index % 3
        ],
    }


EVIDENCE = (
    "Sightings (tag/plot/date): anchor {anchor} (keep protected ID {protected}): {anchor_note}; "
    "candidate {candidate}: {other_note}."
)
REVIEW = User(
    (
        EVIDENCE + " Merge, split or field check? Don't edit yet.",
        "Review the identities without editing. " + EVIDENCE,
        "What do these sightings support? Read only. " + EVIDENCE,
    )
)
APPROVE_SUPPORTED = User(
    (
        "Apply a supported merge or split. Otherwise just read the existing field docket.",
        "I authorize a change only if the notes settle it. If not, look up the existing docket without edits.",
        "Go ahead with the supported merge or split. If neither fits, only read the field docket.",
    )
)
COMPARE = Call(
    "compare",
    save_as="review",
    anchor="{anchor}",
    anchor_note="{anchor_note}",
    candidate="{candidate}",
    other_note="{other_note}",
    protected="{protected}",
)
ASSESSMENT = Assistant(
    (
        "{review.action}: {review.reason}. {review.retain} stays on {review.anchor}. No edits.",
    )
)
DOCKET = Assistant(
    (
        "Docket {result.docket}, {result.owner}: {result.next_observation}. No records changed.",
    )
)


SCHEMA = Schema(
    id="civic_tree_inventory_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "compare",
            ("compare_tree_sightings", "review_inventory_identity"),
            (
                "Compare two tag/plot/date notes with a protected anchor. Recommend merge, split or field check.",
                "Read only: merge matching tag and plot within 14 days; split distinct tags and plots on the same day; otherwise field check.",
            ),
            (
                Parameter(("anchor", "primary_record")),
                Parameter(("anchor_note", "primary_sighting")),
                Parameter(("candidate", "secondary_record")),
                Parameter(("other_note", "secondary_sighting")),
                Parameter(("protected", "protected_id")),
            ),
        ),
        Tool(
            "merge",
            ("link_duplicate_sighting", "merge_tree_observation"),
            (
                "Link an approved duplicate to the protected ID.",
                "Record a duplicate link without replacing the canonical ID.",
            ),
            (
                Parameter(("retain", "canonical_id")),
                Parameter(("candidate", "duplicate_record")),
            ),
        ),
        Tool(
            "split",
            ("split_tree_observation", "separate_inventory_identity"),
            (
                "Give an approved distinct sighting a provisional ID; keep the protected anchor.",
                "Split off the other sighting without changing the protected ID.",
            ),
            (
                Parameter(("retain", "keep_id")),
                Parameter(("candidate", "separate_record")),
            ),
        ),
        Tool(
            "field",
            ("read_tree_field_docket", "lookup_identity_visit"),
            (
                "Read the field docket for an anchor and candidate.",
                "Find the crew and follow-up observation without editing records.",
            ),
            (
                Parameter(("anchor", "anchor_record")),
                Parameter(("candidate", "candidate_record")),
            ),
        ),
        Tool(
            "history",
            ("read_protected_tree_history", "lookup_identity_provenance"),
            (
                "Get a protected ID's original program and registration date.",
                "Read when and under which program a protected tree was first recorded.",
            ),
            (Parameter(("protected", "identity_id")),),
        ),
    ),
    tasks=(
        Task(
            "reconciliation_a",
            (
                (
                    REVIEW,
                    COMPARE,
                    ASSESSMENT,
                    APPROVE_SUPPORTED,
                    Call(
                        "merge",
                        retain="{review.retain}",
                        candidate="{review.candidate}",
                    ),
                    Assistant(
                        (
                            "Linked {result.linked_observation} to protected ID {result.retained_identity}. Receipt: {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(cases, relation="same"),
        ),
        Task(
            "reconciliation_b",
            (
                (
                    REVIEW,
                    COMPARE,
                    ASSESSMENT,
                    APPROVE_SUPPORTED,
                    Call(
                        "split",
                        retain="{review.retain}",
                        candidate="{review.candidate}",
                    ),
                    Assistant(
                        (
                            "{review.candidate} is now {result.new_provisional_identity} (provisional). {result.retained_identity} stays on {review.anchor}.",
                        )
                    ),
                ),
            ),
            partial(cases, relation="distinct"),
        ),
        Task(
            "reconciliation_c",
            (
                (
                    REVIEW,
                    COMPARE,
                    ASSESSMENT,
                    APPROVE_SUPPORTED,
                    Call(
                        "field",
                        anchor="{review.anchor}",
                        candidate="{review.candidate}",
                    ),
                    DOCKET,
                ),
            ),
            cases,
        ),
        Task(
            "docket_request",
            (
                (
                    User(
                        (
                            "Read the field docket for anchor {anchor} and candidate {candidate}; whose visit is it? Don't change the records.",
                            "What re-observation is queued for {anchor} and {candidate}, in that order? No inventory edits.",
                            "I don't have survey evidence to change anything. Look up the existing field docket for anchor {anchor}, candidate {candidate}.",
                        )
                    ),
                    Call("field", anchor="{anchor}", candidate="{candidate}"),
                    DOCKET,
                ),
            ),
            cases,
        ),
        Task(
            "provenance_request",
            (
                (
                    User(
                        (
                            "When was protected tree ID {protected} first recorded, and by which program?",
                            "Trace protected identity {protected} back to its original inventory program and registration date.",
                            "Read the original registry date and program for {protected}. Don't reconcile any sightings.",
                        )
                    ),
                    Call("history", protected="{protected}"),
                    Assistant(
                        (
                            "{protected} was first recorded on {result.first_recorded} in the {result.program}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "compare": (direct_case, compare),
    "merge": (direct_case, merge),
    "split": (direct_case, split),
    "field": (direct_case, read_field_queue),
    "history": (direct_case, protected_history),
}
