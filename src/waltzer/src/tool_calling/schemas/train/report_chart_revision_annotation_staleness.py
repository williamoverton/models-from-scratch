"""Assess annotation staleness by joining the same metric across revisions."""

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
    rng = Random("revision annotation fixtures")
    notes, revisions, reviews = {}, {}, {}
    revs = iter(rng.sample(range(10000, 90000), 440))
    for ref in rng.sample(range(1000, 9000), 220):
        before, after = f"R{next(revs)}", f"R{next(revs)}"
        mark, neighbor = rng.sample(
            ("completion", "retention", "renewal", "participation"), 2
        )
        scope, alternate = rng.sample(
            ("All sites", "Pilot sites", "Coastal sites", "Urban sites"), 2
        )
        value = rng.randint(14, 93)
        revalue, rescope = rng.choice(
            ((False, False), (True, False), (False, True), (True, True))
        )
        updated = value + rng.randint(1, 5) if revalue else value
        new_scope = alternate if rescope else scope
        old_pos = rng.randint(1, 2)
        new_pos = rng.choice((old_pos, 3 - old_pos))
        unit = rng.choice(("%", "bp"))
        revisions[before] = {
            mark: (value, "%", scope, old_pos),
            neighbor: (rng.randint(6, 13), "%", scope, 3 - old_pos),
        }
        revisions[after] = {
            mark: (updated if unit == "%" else updated * 100, unit, new_scope, new_pos),
            neighbor: (rng.randint(6, 13), "%", scope, 3 - new_pos),
        }
        note = f"A{ref}"
        notes[note] = {
            "mark": mark,
            "before": before,
            "after": after,
            "wording": f"{mark}: {value}% ({scope})",
        }
        # Some editor entries followed the old slot instead of the stable key.
        reviewed_mark = mark
        if rng.random() < 0.5:
            reviewed_mark = next(
                key for key, row in revisions[after].items() if row[3] == old_pos
            )
        reviews[note] = _status(
            revisions[before][mark], revisions[after][reviewed_mark]
        )
    return notes, revisions, reviews


def _in_bp(row):
    amount, unit, _, _ = row
    return amount * 100 if unit == "%" else amount


def _status(before, after):
    value_changed = _in_bp(before) != _in_bp(after)
    scope_changed = before[2] != after[2]
    if value_changed and scope_changed:
        return "value and scope changed"
    if scope_changed:
        return "scope changed"
    return "value changed" if value_changed else "still valid"


NOTES, REVISIONS, REVIEWS = _fixtures()


def _note(annotation):
    return NOTES[annotation]


def _describe(row):
    value, unit, scope, pos = row
    return f"{value}{unit} ({scope}; slot {pos})"


def _mark(revision, mark):
    return _describe(REVISIONS[revision][mark])


def _join(before, after, mark):
    old, new = REVISIONS[before][mark], REVISIONS[after][mark]
    return {"old": _describe(old), "new": _describe(new), "status": _status(old, new)}


def _review(annotation):
    return REVIEWS[annotation]


def _compare(calculated, recorded):
    return "agrees" if calculated == recorded else "disagrees"


def _cases(rng, count):
    ids = tuple(NOTES)
    for _ in range(count):
        annotation = rng.choice(ids)
        yield {"annotation": annotation, **NOTES[annotation]}


NOTE = Parameter(("annotation", "note_ref"))
MARK = Parameter(("mark", "stable_metric_key"))
READ_NOTE = Call("note", save_as="note", annotation="{annotation}")
JOIN = Call(
    "join",
    save_as="delta",
    before="{note.before}",
    after="{note.after}",
    mark="{note.mark}",
)
REVIEW = Call("review", save_as="entry", annotation="{annotation}")
DELTA = "{delta.old} → {delta.new}. From the same stable mark: {delta.status}."

SCHEMA = Schema(
    id="report_chart_revision_annotation_staleness",
    offer_all_tools=True,
    tools=(
        Tool(
            "note",
            ("read_chart_annotation", "inspect_annotation_anchor"),
            (
                "Read note wording, stable mark key and revision pair.",
                "Read stored note and its bound metric.",
            ),
            (NOTE,),
        ),
        Tool(
            "mark",
            ("read_revision_mark", "inspect_metric_snapshot"),
            (
                "Read a single revision's mark by stable key.",
                "Read revision value, unit, scope and slot.",
            ),
            (Parameter(("revision", "version_ref")), MARK),
        ),
        Tool(
            "join",
            ("join_revision_marks", "diff_stable_metric"),
            (
                "Join revisions by stable metric key; normalize units and compare scope.",
                "Compare value and population, never using slot identity.",
            ),
            (
                Parameter(("before", "prior_revision")),
                Parameter(("after", "current_revision")),
                MARK,
            ),
        ),
        Tool(
            "review",
            ("read_annotation_review", "lookup_editor_verdict"),
            (
                "Read the editor's recorded annotation verdict, not recalculated.",
                "Get the independently logged review classification.",
            ),
            (NOTE,),
        ),
        Tool(
            "compare",
            ("compare_staleness_verdicts", "reconcile_annotation_review"),
            (
                "Compare a revision-based status with a recorded verdict.",
                "Check agreement between join result and editor entry.",
            ),
            (
                Parameter(("calculated", "joined_status")),
                Parameter(("recorded", "editor_status")),
            ),
        ),
    ),
    tasks=(
        Task(
            "read_note",
            (
                (
                    User(
                        (
                            "Quote {annotation} and tell me its pinned metric and revisions. Don't assess it.",
                            "Read what {annotation} says and where it's anchored, without a staleness ruling.",
                            "What is the wording and stable chart reference on {annotation}?",
                        )
                    ),
                    READ_NOTE,
                    Assistant(
                        (
                            "‘{note.wording}’ is anchored to {note.mark}, from {note.before} to {note.after}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_one_revision",
            (
                (
                    User(
                        (
                            "For {after}, read mark {mark}'s value and scope only.",
                            "Tell me what {mark} displays in {after}, including its slot, without comparing revisions.",
                            "Look up {mark} by stable key in {after}. Give value, scope and slot.",
                        )
                    ),
                    Call("mark", revision="{after}", mark="{mark}"),
                    Assistant(("In {after}, {mark} is {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "diff_mark",
            (
                (
                    User(
                        (
                            "Compare {mark} from {before} to {after} by identity rather than chart position.",
                            "For stable mark {mark}, separate changes in value from changes in population between {before} and {after}.",
                            "Did {mark} really change between {before} and {after}, or is it equivalent apart from display?",
                        )
                    ),
                    Call(
                        "join",
                        save_as="delta",
                        before="{before}",
                        after="{after}",
                        mark="{mark}",
                    ),
                    Assistant((DELTA,)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_note_staleness",
            (
                (
                    User(
                        (
                            "Is {annotation} stale after the chart revision? Track the metric, not its slot.",
                            "Reassess {annotation} on its bound metric. Distinguish value changes from scope changes.",
                            "Does {annotation} still hold in the newer revision? Account for units and reordered marks.",
                        )
                    ),
                    READ_NOTE,
                    JOIN,
                    Assistant(("For {note.mark}, " + DELTA,)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_editor",
            (
                (
                    User(
                        (
                            "What staleness verdict did the editor record for {annotation}, without rechecking?",
                            "Pull up {annotation}'s existing review classification only.",
                            "Read the review log entry for {annotation}; I just need the editor's verdict.",
                        )
                    ),
                    REVIEW,
                    Assistant(
                        (
                            "The editor recorded ‘{entry}’. This is not a fresh comparison.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_review",
            (
                (
                    User(
                        (
                            "Does the editor's verdict for {annotation} agree with the stable-mark evidence?",
                            "Verify the review entry for {annotation} independently of chart order and display units.",
                            "Cross-check {annotation}'s logged ruling against both revisions; don't edit the note.",
                        )
                    ),
                    READ_NOTE,
                    JOIN,
                    REVIEW,
                    Call("compare", calculated="{delta.status}", recorded="{entry}"),
                    Assistant((DELTA + " The editor says ‘{entry}’, which {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_ambiguous_rewrite",
            (
                (
                    User(
                        (
                            "Rewrite {annotation} if it's stale, but I haven't approved replacement wording or a scope.",
                            "Can you change {annotation}? I haven't decided what the replacement should claim.",
                            "Update {annotation} somehow; the proposed wording and population are unconfirmed.",
                        )
                    ),
                    READ_NOTE,
                    JOIN,
                    Assistant(
                        (
                            DELTA
                            + " No edit. If you want a rewrite, please confirm the wording and population.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "note": (direct_case, _note),
    "mark": (direct_case, _mark),
    "join": (direct_case, _join),
    "review": (direct_case, _review),
    "compare": (direct_case, _compare),
}
