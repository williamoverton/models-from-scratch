"""Reconcile a continuation cue against exact fragment identities and current folios."""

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


def _records(story):
    rng = Random(f"continuation:{story}")
    opening, middle, end, other = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 4)
    first = rng.randint(3, 9)
    planned_next = first + rng.randint(2, 5)
    next_page = planned_next + rng.choice((-1, 0, 0, 1))
    tail_page = planned_next + rng.randint(2, 4)
    placements = [(opening, first), (end, tail_page), (other, planned_next)]
    geometry = rng.choice(("single", "single", "missing", "duplicate", "backward"))
    if geometry == "backward":
        next_page = first - 1
    if geometry != "missing":
        placements.append((middle, next_page))
    if geometry == "duplicate":
        placements.append((middle, tail_page + 1))
    rng.shuffle(placements)
    printed_cue = next_page if rng.randrange(4) == 0 else tail_page
    # A separate compositor reading is taken against the planned slot.
    witnessed = planned_next + rng.choice((-1, 0, 0, 1))
    return (opening, middle, end), placements, printed_cue, witnessed


def manuscript(story):
    ordered, _, _, _ = _records(story)
    return {"order": " > ".join(ordered)}


def proof(story):
    _, placements, cue, _ = _records(story)
    return {
        "placements": ", ".join(f"{key}:{page}" for key, page in placements),
        "cue": cue,
    }


def reconcile(story):
    (opening, target, _), placements, cue, _ = _records(story)
    start_page = next(page for fragment, page in placements if fragment == opening)
    matches = sorted(page for fragment, page in placements if fragment == target)
    placement = ", ".join(f"folio {page}" for page in matches) or "no placement"
    checked = {"target": target, "cue": cue, "placement": placement}
    if not matches:
        return {**checked, "issue": "missing from the layout"}
    if len(matches) != 1:
        return {**checked, "issue": "more than one placement"}
    page = matches[0]
    if page <= start_page:
        return {
            **checked,
            "placement": f"{placement}, before the opening on folio {start_page}",
            "issue": "placed before the opening",
        }
    return {**checked, "folio": page, "issue": "current" if page == cue else "stale"}


def witness(story, fragment):
    (_, target, _), _, _, witnessed = _records(story)
    return (
        {"folio": witnessed}
        if fragment == target
        else {"status": "no compositor reading"}
    )


def draft(story, fragment, folio):
    joined = reconcile(story)
    seen = witness(story, fragment)
    if (
        joined["issue"] == "stale"
        and joined["target"] == fragment
        and str(joined["folio"]) == folio == str(seen.get("folio"))
    ):
        return {"draft_cue": f"Continued on {folio}"}
    return {"status": "left unchanged"}


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            story = f"N{rng.randrange(10000, 100000)}"
            state = reconcile(story)
            outcome = state["issue"]
            if outcome == "stale" and branch in ("agree", "disagree"):
                outcome = (
                    "agree"
                    if witness(story, state["target"])["folio"] == state["folio"]
                    else "disagree"
                )
            if branch is None or branch == outcome:
                yield {"story": story, "fragment": state["target"]}
                break


STORY = Parameter(("story", "article_ref"))
FRAGMENT = Parameter(("fragment", "piece_id"))
FOLIO = Parameter(("folio", "page"))
JOIN = Call("join", story="{story}", save_as="join")
WITNESS = Call("witness", story="{story}", fragment="{join.target}", save_as="seen")
REPAIR = User(
    (
        "For {story}, correct the opening fragment's continuation in the local draft only if the exact next piece has one later placement and the compositor confirms it.",
        "Fix {story}'s opening cue in the draft only if the immediate manuscript successor has one forward folio confirmed by the compositor.",
        "Check the first jump in {story}. Draft a new page cue only for a unique later placement of the next exact fragment, with a matching compositor reading.",
    )
)


def branch(name, outcome, answer, *steps):
    return Task(
        name,
        ((REPAIR, JOIN, *steps, Assistant((answer,))),),
        partial(cases, branch=outcome),
    )


SCHEMA = Schema(
    "newsletter_layout_continuation_pointer_reconciliation",
    (
        Tool(
            "source",
            ("fragment_order", "manuscript_pieces"),
            (
                "Read exact fragment IDs in manuscript order.",
                "List the article's authoritative reading sequence.",
            ),
            (STORY,),
        ),
        Tool(
            "proof",
            ("placement_proof", "read_cue_sheet"),
            (
                "Read imposed fragment folios and the current opening cue.",
                "List proof placements and the displayed jump page.",
            ),
            (STORY,),
        ),
        Tool(
            "join",
            ("reconcile_jump", "check_continuation"),
            (
                "Join the opening's exact successor to proof placements.",
                "Compare the manuscript's next fragment and current cue against folios.",
            ),
            (STORY,),
        ),
        Tool(
            "witness",
            ("compositor_folio", "read_pasteup_page"),
            (
                "Read an independent compositor folio for an exact fragment.",
                "Get the separate paste-up reading for this article piece.",
            ),
            (STORY, FRAGMENT),
        ),
        Tool(
            "draft",
            ("draft_jump_cue", "set_local_continuation"),
            (
                "Draft the verified forward cue without publishing.",
                "Set a local continuation to the confirmed fragment folio.",
            ),
            (STORY, FRAGMENT, FOLIO),
        ),
    ),
    (
        Task(
            "manuscript_order",
            (
                (
                    User(
                        (
                            "What is the manuscript fragment order for {story}?",
                            "Give me {story}'s exact piece sequence, not page order.",
                            "List the source reading order for {story}.",
                        )
                    ),
                    Call("source", story="{story}"),
                    Assistant(("Manuscript order: {result.order}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "proof_placements",
            (
                (
                    User(
                        (
                            "Show me where the proof places each piece of {story} and what the opening cue says.",
                            "Read the placed folios and printed jump for {story}.",
                            "I need {story}'s current proof placements and cue, not the manuscript sequence.",
                        )
                    ),
                    Call("proof", story="{story}"),
                    Assistant(
                        (
                            "Fragment:folio placement: {result.placements}. The current cue points to {result.cue}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "compositor_reading",
            (
                (
                    User(
                        (
                            "Read the compositor's folio for fragment {fragment} of {story}.",
                            "What page did the compositor log for {story} piece {fragment}?",
                            "Check the separate paste-up reading for {story}, fragment {fragment}.",
                        )
                    ),
                    Call("witness", story="{story}", fragment="{fragment}"),
                    Assistant(("The compositor logged folio {result.folio}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "proof_only_check",
            (
                (
                    User(
                        (
                            "Check {story}'s first jump against the manuscript and layout proof only. No edit.",
                            "Is the opening jump for {story} right on the proof? Don't stage anything.",
                            "Audit the opening continuation for {story} from the current placements; leave the cue alone.",
                        )
                    ),
                    JOIN,
                    Assistant(
                        (
                            "Cue: folio {join.cue}. Exact successor {join.target}: {join.placement}. Finding: {join.issue}. No edit.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        branch(
            "verified_update",
            "agree",
            "{join.target} is on folio {join.folio} in both records. Local draft: {result.draft_cue}.",
            WITNESS,
            Call(
                "draft", story="{story}", fragment="{join.target}", folio="{seen.folio}"
            ),
        ),
        branch(
            "independent_disagreement",
            "disagree",
            "The proof places {join.target} on {join.folio}; the compositor read {seen.folio}. No change.",
            WITNESS,
        ),
        branch(
            "already_current",
            "current",
            "The current cue already points to {join.folio}, the placement of {join.target}. No change.",
        ),
        branch(
            "duplicate_placements",
            "more than one placement",
            "Exact successor {join.target} has two placements: {join.placement}. No change.",
        ),
        branch(
            "missing_placement",
            "missing from the layout",
            "Exact successor {join.target} is missing from the proof. No cue drafted.",
        ),
        branch(
            "reordered_placement",
            "placed before the opening",
            "{join.target}: {join.placement}. No forward cue drafted.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("source", manuscript),
        ("proof", proof),
        ("join", reconcile),
        ("witness", witness),
        ("draft", draft),
    )
}
