"""Carry reusable annotations forward without rebinding retired notes or replacing the source."""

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


_LESSONS = (
    "oval entry",
    "compound curve",
    "exit hairline",
    "waist join",
    "ascender loop",
    "angled downstroke",
    "bowl closure",
    "descender turn",
)
_NOTES = (
    "compare stroke to baseline",
    "show the wrist from above",
    "keep nib face visible",
    "pause before release",
    "underline the oval axis",
    "show pressure at the corner",
    "leave guide in frame",
    "mark initial pen angle",
    "close crop on exit",
    "call out the shoulder shape",
    "highlight the negative space",
    "flag where pen lifts",
)
_COHORTS = ("ready", "lineage", "classification", "retention")

_rng = Random(79403)
_refs = iter(f"{n:05x}" for n in _rng.sample(range(0x10000, 0xFFFFF), 9600))
_REVISIONS, _NOTELISTS, _DRAFTS, _COPIES, _ARCHIVE = {}, {}, {}, {}, {}
for _source, _revision, _sibling, _carry, _retire, _third, _draft, _receipt in zip(
    *([_refs] * 8), strict=True
):
    _cohort = _COHORTS[len(_REVISIONS) % len(_COHORTS)]
    _lesson = _rng.choice(_LESSONS)
    _copyable = _cohort != "retention"
    _parent = _sibling if _cohort == "lineage" else _source
    _extra = (
        _rng.choice(("reuse", "superseded"))
        if _cohort != "classification"
        else "unreviewed"
    )
    _dispositions = (("reuse", _carry), ("superseded", _retire), (_extra, _third))
    _notes = [
        (tag, ref, text)
        for (tag, ref), text in zip(_dispositions, _rng.sample(_NOTES, 3), strict=True)
    ]
    _rng.shuffle(_notes)
    _REVISIONS[_revision] = (_lesson, _parent, _cohort, _draft, _source)
    _NOTELISTS[_source, _revision] = (_lesson, _notes, _copyable)
    if _cohort == "ready":
        _reused = tuple(sorted(ref for tag, ref, _ in _notes if tag == "reuse"))
        _retired = tuple(sorted(ref for tag, ref, _ in _notes if tag == "superseded"))
        _DRAFTS[_draft] = (_receipt, _source, _revision, _reused, _retired)
        _COPIES[_receipt] = (
            _source,
            _sibling if _rng.randrange(13) == 0 else _revision,
            tuple(sorted((*_reused, _retire))) if _rng.randrange(7) == 0 else _reused,
            tuple(ref for ref in _retired if ref != _retire)
            if _rng.randrange(11) == 0
            else _retired,
        )
        _ARCHIVE[_source] = _rng.randrange(9) != 0


def _lineage(revision):
    lesson, parent, _, _, _ = _REVISIONS[revision]
    return {"finding": f"{lesson}: {revision} names {parent} as its approved source."}


def _annotations(source, revision):
    note_list = _NOTELISTS.get((source, revision))
    if note_list is None:
        return {"finding": f"No annotation review from {source} for {revision}."}
    lesson, notes, copyable = note_list
    entries = "; ".join(f"{ref} ({tag}): {text}" for tag, ref, text in notes)
    retention = (
        "source can be retained"
        if copyable
        else "no source retention available for handoff"
    )
    return {"finding": f"{lesson}: {entries}. {retention.capitalize()}."}


def _display(references):
    return ", ".join(references) or "none"


def _preview(source, revision):
    _, parent, _, draft, _ = _REVISIONS[revision]
    if parent != source:
        return {
            "finding": f"{_lineage(revision)['finding']} It does not name {source}."
        }
    _, notes, copyable = _NOTELISTS[source, revision]
    unreviewed = tuple(ref for tag, ref, _ in notes if tag == "unreviewed")
    if unreviewed:
        return {
            "finding": f"Approved source {source} can be retained, but {_display(unreviewed)} has no carryover disposition for {revision}."
        }
    if not copyable:
        return {
            "finding": f"{revision} names {source} and the notes are classified, but the source cannot be retained."
        }
    return {
        "draft": draft,
        "reusable": _display(sorted(ref for tag, ref, _ in notes if tag == "reuse")),
        "superseded": _display(
            sorted(ref for tag, ref, _ in notes if tag == "superseded")
        ),
        "finding": f"Approved link to {source}; classifications reviewed and source retention available.",
    }


def _save(draft):
    return {"receipt": _DRAFTS[draft][0]}


def _verify(receipt, source, revision, reusable, superseded):
    observed_source, observed_revision, carried, retired = _COPIES[receipt]
    retained = _ARCHIVE[observed_source]
    copied = (observed_source, observed_revision, _display(carried), _display(retired))
    if retained and copied == (source, revision, reusable, superseded):
        return {
            "finding": "Source retained, revision correct, and both annotation sets match."
        }
    state = "retained" if retained else "missing in archive"
    return {
        "finding": f"Mismatch: source {observed_source} ({state}); revision {observed_revision}; reusable {_display(carried)}; superseded {_display(retired)}."
    }


_BY_COHORT = {
    cohort: tuple(ref for ref, row in _REVISIONS.items() if row[2] == cohort)
    for cohort in _COHORTS
}


def _cases(rng, count, *, mode="all"):
    population = (
        tuple(_DRAFTS) if mode == "audit" else _BY_COHORT.get(mode, tuple(_REVISIONS))
    )
    for key in rng.sample(population, count):
        if mode == "audit":
            receipt, source, revision, reusable, superseded = _DRAFTS[key]
            yield dict(
                receipt=receipt,
                source=source,
                revision=revision,
                reusable=_display(reusable),
                superseded=_display(superseded),
            )
        else:
            yield {"source": _REVISIONS[key][4], "revision": key}


_HANDOFF = User(
    (
        "If {revision} is approved from {source}, its notes are classified, and the source can be kept, save and verify a handoff separating reusable from superseded notes.",
        "For {source} to {revision}, file and check carryover only with approved lineage, reviewed dispositions and source retention. Keep the two sets distinct.",
        "Build and verify a handoff from {source} to {revision} only if the link is approved, every note has a disposition, and the original can be preserved.",
    )
)
_PLAN = Call("preview", source="{source}", revision="{revision}", save_as="plan")
_HOLD = (_HANDOFF, _PLAN, Assistant(("{plan.finding} No handoff saved.",)))


def _tool(key, names, descriptions, *params):
    return Tool(key, names, descriptions, tuple(Parameter(p) for p in params))


_SOURCE = ("source", "original_demo")
_REVISION = ("revision", "successor_demo")
_RECEIPT = ("receipt", "handoff_record")
_REUSE = ("reusable", "expected_carryovers")
_RETIRE = ("superseded", "expected_retired_notes")
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("lineage", _lineage),
        ("annotations", _annotations),
        ("preview", _preview),
        ("save", _save),
        ("verify", _verify),
    )
}
SCHEMA = Schema(
    "calligraphy_teaching_demonstration_revision_handoff",
    (
        _tool(
            "lineage",
            ("read_demo_lineage", "get_revision_parent"),
            (
                "Read which source the revision names as approved.",
                "Retrieve approved demo lineage without moving any notes.",
            ),
            _REVISION,
        ),
        _tool(
            "annotations",
            ("list_demo_annotations", "inspect_source_notes"),
            (
                "Read source notes and review dispositions for the named revision.",
                "List original annotations and their review tags for a successor.",
            ),
            _SOURCE,
            _REVISION,
        ),
        _tool(
            "preview",
            ("preview_demo_handoff", "resolve_annotation_carryover"),
            (
                "Check lineage, note dispositions and source retention before handoff.",
                "Preview separate reusable and superseded sets for this revision.",
            ),
            _SOURCE,
            _REVISION,
        ),
        _tool(
            "save",
            ("file_demo_handoff", "save_revision_carryover"),
            (
                "Save an authorized handoff draft without editing source annotations.",
                "File both annotation sets while retaining the source.",
            ),
            ("draft", "handoff_preview"),
        ),
        _tool(
            "verify",
            ("verify_demo_handoff", "compare_revision_readback"),
            (
                "Check stored lineage, both note sets and archived source availability.",
                "Read back a handoff and compare it with the expected source and partitions.",
            ),
            _RECEIPT,
            _SOURCE,
            _REVISION,
            _REUSE,
            _RETIRE,
        ),
    ),
    (
        Task(
            "revision_lineage",
            (
                (
                    User(
                        (
                            "Which source is approved for {revision}? Read only.",
                            "Look up the parent demonstration for {revision}; don't carry anything forward.",
                            "Show the documented lineage on {revision}, not the notes.",
                        )
                    ),
                    Call("lineage", revision="{revision}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_annotations",
            (
                (
                    User(
                        (
                            "Show me the notes on {source} and their reviewed dispositions for {revision}. No edits.",
                            "List original annotations for {source} against {revision}, including anything unresolved.",
                            "Inspect the source notes on {source} and how they were reviewed for {revision}; keep them where they are.",
                        )
                    ),
                    Call("annotations", source="{source}", revision="{revision}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_partitions",
            (
                (
                    User(
                        (
                            "Preview the reusable and superseded sets for {source} to {revision}. Don't save.",
                            "How would the notes from {source} be split for {revision}? Preview only.",
                            "Work out which notes could carry from {source} to {revision} and which are retired. Do not file.",
                        )
                    ),
                    _PLAN,
                    Assistant(
                        (
                            "Reusable: {plan.reusable}. Superseded: {plan.superseded}. Nothing filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="ready"),
        ),
        Task(
            "file_handoff",
            (
                (
                    _HANDOFF,
                    _PLAN,
                    Call("save", draft="{plan.draft}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        source="{source}",
                        revision="{revision}",
                        reusable="{plan.reusable}",
                        superseded="{plan.superseded}",
                    ),
                    Assistant(("Handoff {saved.receipt}: {result.finding}",)),
                ),
            ),
            partial(_cases, mode="ready"),
        ),
        Task("withhold_wrong_parent", (_HOLD,), partial(_cases, mode="lineage")),
        Task(
            "withhold_unreviewed_note", (_HOLD,), partial(_cases, mode="classification")
        ),
        Task("withhold_source_loss", (_HOLD,), partial(_cases, mode="retention")),
        Task(
            "audit_saved_handoff",
            (
                (
                    User(
                        (
                            "Verify {receipt}: {source} to {revision}, reusable [{reusable}], superseded [{superseded}]. Check source retention.",
                            "Read back {receipt} for {source} → {revision}; expect reuse [{reusable}], retired [{superseded}], and the original retained.",
                            "Check {receipt} against source {source}, revision {revision}, carryovers [{reusable}], retired notes [{superseded}]. Don't change anything.",
                        )
                    ),
                    Call(
                        "verify",
                        receipt="{receipt}",
                        source="{source}",
                        revision="{revision}",
                        reusable="{reusable}",
                        superseded="{superseded}",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
