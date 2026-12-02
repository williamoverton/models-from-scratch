"""Repair list continuation links without editing neighboring lists."""

from functools import partial
from itertools import product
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


SECTIONS = (
    "Setup",
    "Intake",
    "Billing",
    "Delivery",
    "Training",
    "Support",
    "Handover",
    "Inventory",
    "Review",
    "Maintenance",
    "Closing",
    "Requests",
    "Escalation",
    "Records",
    "Follow-up",
)
AUDIENCES = (
    "Staff",
    "Visitors",
    "Members",
    "Vendors",
    "Editors",
    "Moderators",
    "Interns",
    "Applicants",
    "Leads",
    "Coordinators",
    "Supervisors",
    "Volunteers",
    "Hosts",
    "Operators",
    "Auditors",
)


def _fixtures():
    rng = Random(31845)
    states = ("wrong", "correct", "draft", "restart", "continue", "restart-current")
    worlds = list(product(range(3, 18), range(2, 17), states))
    rng.shuffle(worlds)
    captures = Random("list numbering captures").sample(range(1 << 24), len(worlds))
    for number, (last, count, state) in enumerate(worlds):
        target = f"L{number:03d}"
        first, prior, other = (f"L{n:04d}" for n in rng.sample(range(2000, 9000), 3))
        # Printed numbers always look continuous, including around intentional restarts.
        visual = {
            "above_last": last,
            "shown_first": last + 1,
            "shown_last": last + count,
        }
        semantic_start = rng.choice((1, 2, 3))
        restart = state in ("restart", "restart-current") or (
            state != "continue" and rng.choice((False, True))
        )
        expected = ("none", str(semantic_start)) if restart else (prior, str(last + 1))
        mode = "restart" if expected[0] == "none" else "continue"
        declared_mode = "undecided" if state == "draft" else mode
        plan = {
            "intent": declared_mode,
            "from": expected[0],
            "start": expected[1],
            "section": f"{SECTIONS[last - 3]} for {AUDIENCES[count - 2].lower()}",
        }
        choices = ((other, expected[1]), (expected[0], str(int(expected[1]) + 1)))
        old = (
            expected if state in ("correct", "restart-current") else rng.choice(choices)
        )
        if state == "draft":
            old = rng.choice((expected, *choices))
        neighbor = rng.choice(("none", first))
        neighbor_start = str(rng.choice((1, 2, 3)))
        tree = {
            "from": old[0],
            "start": old[1],
            "above": prior,
            "above_from": neighbor,
            "above_start": neighbor_start,
            "items": count,
        }
        actual = rng.choice((expected, expected, expected, old))
        above_from, above_start = rng.choice(
            ((neighbor, neighbor_start),) * 3 + ((other, neighbor_start),)
        )
        after = {
            "from": actual[0],
            "start": actual[1],
            "above_from": above_from,
            "above_start": above_start,
        }
        continued = (prior, str(visual["shown_first"]))
        stored = (
            "Stored settings continue the preceding list."
            if old == continued
            else "Stored settings do not continue that boundary."
        )
        intention = (
            "The editorial intent is undecided."
            if state == "draft"
            else "The editorial plan agrees with the printed continuation."
            if expected == continued
            else f"The editorial plan calls for a restart at {expected[1]}."
        )
        assessment = f"{stored} {intention}"
        mismatches = []
        if actual != expected:
            mismatches.append(
                f"target is {actual[0]} / {actual[1]}, expected {expected[0]} / {expected[1]}"
            )
        if (above_from, above_start) != (neighbor, neighbor_start):
            mismatches.append(
                f"neighbor is {above_from} / {above_start}, was {neighbor} / {neighbor_start}"
            )
        proof = (
            f"Verification failed: {'; '.join(mismatches)}."
            if mismatches
            else "Export confirms the target's link and start and that the neighboring list stayed unchanged."
        )
        yield (
            target,
            {
                "state": state,
                "position": (last, count),
                "view": visual,
                "tree": tree,
                "capture": f"{captures[number]:06x}"
                if state in ("wrong", "restart", "continue")
                else None,
                "plan": plan,
                "after": after,
                "proof": proof,
                "assessment": assessment,
            },
        )


LISTS = dict(_fixtures())


def _layout(list_ref):
    return LISTS[list_ref]["view"]


def _semantics(list_ref):
    return LISTS[list_ref]["tree"]


def _plan(list_ref):
    return LISTS[list_ref]["plan"]


def _set(list_ref, predecessor, start):
    record = LISTS[list_ref]
    plan, tree = record["plan"], record["tree"]
    if (
        plan["intent"] == "undecided"
        or (predecessor, start) != (plan["from"], plan["start"])
        or (predecessor, start) == (tree["from"], tree["start"])
    ):
        raise ValueError("Expected a supported change to the named list")
    return {"capture": record["capture"]}


def _reader(list_ref, capture):
    record = LISTS[list_ref]
    if record["capture"] is None or capture != record["capture"]:
        raise ValueError("Capture belongs to another list")
    return record["after"]


def _cases(rng, count, *, states=None):
    pool = {}
    for list_ref, record in LISTS.items():
        if states is None or record["state"] in states:
            pool.setdefault(record["position"], []).append(list_ref)
    for position in rng.sample(tuple(pool), count):
        list_ref = rng.choice(pool[position])
        record = LISTS[list_ref]
        yield {
            "list": list_ref,
            "proof": record["proof"],
            "assessment": record["assessment"],
        }


LIST = Parameter(("list_ref", "list_key"))
LAYOUT = Call("layout", list_ref="{list}", save_as="view")
TREE = Call("semantics", list_ref="{list}", save_as="tree")
PLAN = Call("plan", list_ref="{list}", save_as="plan")
CHANGE = User(
    (
        "Bring only {list} into line with its recorded editorial numbering intent if settled and different. Verify the target and the preceding list in the reader export.",
        "For {list}, apply a needed semantic numbering change only if the editorial decision is final. Check for the expected target and unchanged neighbor in the reader export.",
        "Correct {list} if its settled editorial link or start differs from the semantic settings. Fix only that list and verify both it and the one above.",
    )
)
RESTART = User(
    (
        "Restart {list} if the final editorial decision permits a restart and the current settings differ. Do not touch its neighbor; verify both in the export.",
        "Apply an actual restart to {list} only if needed and supported by the settled plan. Check both lists in the reader export.",
        "I want {list} restarted if the approved plan calls for it and it isn't set that way. Edit just that list, then check it and the list above in the reader.",
    )
)
REPAIR = (
    Call(
        "set",
        list_ref="{list}",
        predecessor="{plan.from}",
        start="{plan.start}",
        save_as="edit",
    ),
    Call("reader", list_ref="{list}", capture="{edit.capture}", save_as="export"),
    Assistant(("{proof}",)),
)


def _task(id, steps, *states):
    return Task(id, (steps,), partial(_cases, states=states or None))


SCHEMA = Schema(
    "office_document_list_semantic_continuation",
    (
        Tool(
            "layout",
            ("read_printed_numbers", "inspect_list_page"),
            (
                "Read displayed numbers around a list boundary.",
                "Get visual numbering, not semantic links.",
            ),
            (LIST,),
        ),
        Tool(
            "semantics",
            ("read_list_properties", "inspect_list_links"),
            (
                "Read target and preceding list's semantic numbering.",
                "Get stored links, starts, and item count.",
            ),
            (LIST,),
        ),
        Tool(
            "plan",
            ("read_numbering_decision", "inspect_editorial_numbering"),
            (
                "Read editorial intent, predecessor, and semantic start.",
                "Get the editorial numbering decision and values.",
            ),
            (LIST,),
        ),
        Tool(
            "set",
            ("set_list_sequence", "write_list_numbering"),
            (
                "Write one list's predecessor (none for restart) and starting number.",
                "Set semantic numbering of only the selected list.",
            ),
            (
                LIST,
                Parameter(("predecessor", "continue_from")),
                Parameter(("start", "first_number")),
            ),
        ),
        Tool(
            "reader",
            ("read_list_export", "inspect_reader_numbering"),
            (
                "Read target and neighbor numbering from an edit-receipt export.",
                "Inspect both lists in a reader capture.",
            ),
            (LIST, Parameter(("capture", "snapshot"))),
        ),
    ),
    (
        _task(
            "printed-boundary",
            (
                User(
                    (
                        "What list numbers are printed immediately around {list}?",
                        "Read the displayed numbering at {list}, not the list properties.",
                        "Visually, what follows the preceding list at {list}?",
                    )
                ),
                LAYOUT,
                Assistant(
                    (
                        "Previous list ends at {view.above_last}; {list} shows {view.shown_first}–{view.shown_last}.",
                    )
                ),
            ),
        ),
        _task(
            "semantic-boundary",
            (
                User(
                    (
                        "Inspect the current semantic list numbering at {list}.",
                        "Which predecessor and start are stored in {list}?",
                        "Read the list properties of {list}, not its printed numbers.",
                    )
                ),
                TREE,
                Assistant(
                    (
                        "{list} starts at {tree.start}; stored continuation: {tree.from} (none means restart).",
                    )
                ),
            ),
        ),
        _task(
            "editorial-decision",
            (
                User(
                    (
                        "What's the editorial numbering decision for {list}?",
                        "Read the plan only: how should {list} be numbered?",
                        "For {list}, tell me whether the editors want a continuation or a restart.",
                    )
                ),
                PLAN,
                Assistant(
                    (
                        "{plan.section}: {plan.intent}, predecessor {plan.from}, start {plan.start} (provisional if undecided).",
                    )
                ),
            ),
        ),
        _task(
            "compare-without-editing",
            (
                User(
                    (
                        "Is {list}'s apparent continuation actually supported by its semantics and the editorial plan? Inspect only.",
                        "Compare the boundary on the page with the settings and editorial decision for {list}. No changes.",
                        "How do printed, stored and intended numbering compare at {list}? Read only.",
                    )
                ),
                LAYOUT,
                TREE,
                PLAN,
                Assistant(
                    (
                        "It prints {view.shown_first} after {view.above_last}. {assessment} No edit.",
                    )
                ),
            ),
        ),
        _task("correct-numbering", (CHANGE, PLAN, TREE, *REPAIR), "wrong", "restart"),
        _task(
            "numbering-already-correct",
            (
                CHANGE,
                PLAN,
                TREE,
                Assistant(
                    (
                        "{list} already matches the final plan: predecessor {tree.from}, start {tree.start}. No edit.",
                    )
                ),
            ),
            "correct",
        ),
        _task(
            "numbering-undecided",
            (
                CHANGE,
                PLAN,
                TREE,
                Assistant(
                    ("The editorial decision is still open. Leaving {list} as is.",)
                ),
            ),
            "draft",
        ),
        _task("authorized-restart", (RESTART, PLAN, TREE, *REPAIR), "restart"),
        _task(
            "restart-conflicts-with-plan",
            (
                RESTART,
                PLAN,
                TREE,
                Assistant(
                    (
                        "The final plan says to continue from {plan.from}, so I didn't restart {list}.",
                    )
                ),
            ),
            "continue",
        ),
        _task(
            "restart-already-set",
            (
                RESTART,
                PLAN,
                TREE,
                Assistant(
                    ("{list} already restarts at {tree.start}, as requested. No edit.",)
                ),
            ),
            "restart-current",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "layout": (direct_case, _layout),
    "semantics": (direct_case, _semantics),
    "plan": (direct_case, _plan),
    "set": (direct_case, _set),
    "reader": (direct_case, _reader),
}
