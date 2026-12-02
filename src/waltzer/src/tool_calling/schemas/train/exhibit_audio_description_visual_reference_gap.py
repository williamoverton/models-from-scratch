"""Flag unresolved visual references without supplying imagined descriptions."""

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


_REFERENCES = (
    "this ridge",
    "that figure",
    "these marks",
    "the one over there",
    "this edge",
    "that recess",
    "these lines",
    "that opening",
    "those shapes",
    "this curve",
    "this patch",
    "that silhouette",
    "the ones here",
    "that notch",
    "this crease",
)
_LEADS = (
    "Pause at",
    "Find",
    "Now turn toward",
    "Start by locating",
    "Move your attention to",
)
_ORIENTATIONS = (
    "the lowest rail directly below the number plate",
    "the brass handle at knee height",
    "the raised dot just left of the title",
    "the narrow slot above the label",
    "the outer rim on the right-hand panel",
    "the edge closest to the entrance",
    "the small groove below the maker's stamp",
    "the crossbar below the upper shelf",
    "the second hinge from the bottom",
    "the lip facing the exit",
    "the corner where the panel meets the wall",
    "the first rivet above the plinth",
    "the raised stripe along the bottom edge",
    "the loop on the left of the wooden post",
    "the uppermost bolt on the frame",
    "the foot nearest the guide rail",
    "the oval inset beside the large screw",
    "the cutout below the middle shelf",
    "the step just past the corner",
    "the lower seam on the rear panel",
    "the plate beneath the door handle",
    "the bend on the side facing the window",
    "the flat strip above the wall label",
    "the rim directly above the left bracket",
    "the shallow groove under the clock",
    "the rear edge next to the wall",
    "the last slot before the rail ends",
    "the ledge level with the handrail",
    "the join halfway up the post",
    "the screw beside the title card",
    "the pointed end nearest the bench",
    "the lowest mark on the left-hand column",
    "the raised band below the frame",
    "the upper edge of the inset door",
    "the rivet beside the corner brace",
    "the notch on the side nearest the desk",
)


def _registry():
    rng = Random(28423)
    segment_rows, ledger_rows, intake_rows, notes = {}, {}, {}, {}
    refs = iter(rng.sample(range(0x10000, 0x100000), 6 * 5 * 480))
    for state in ("gap", "mapped", "self_contained", "wrong_revision", "closed"):
        for i in range(480):
            segment, ledger, queue, note, revision, other_revision = (
                f"{next(refs):05x}" for _ in range(6)
            )
            phrase, other_phrase = rng.sample(_REFERENCES, 2)
            lead = rng.choice(_LEADS)
            anchor, neighboring_anchor = rng.sample(_ORIENTATIONS, 2)
            line = f"{lead} {phrase}."
            if state == "self_contained":
                line, phrase = f"{lead} {anchor}.", None
            segment_rows[segment] = {
                "line": line,
                "visual_only_phrase": phrase,
                "revision": revision,
                "index": ledger,
                "intake": queue,
            }
            ledger_rows[ledger] = {
                "revision": other_revision if state == "wrong_revision" else revision,
                "approved_anchor": anchor if state == "mapped" else None,
                "neighbor_anchor": neighboring_anchor,
            }
            intake_rows[queue] = {"status": "closed" if state == "closed" else "open"}
            if phrase is not None:
                notes[note] = {
                    "segment": segment,
                    "quoted_phrase": other_phrase if i % 2 else phrase,
                }
    return segment_rows, ledger_rows, intake_rows, notes


_SCRIPTS, _INDEXES, _QUEUES, _NOTES = _registry()


def _script(segment):
    return _SCRIPTS[segment]


def _index(index):
    return _INDEXES[index]


def _intake(queue):
    return _QUEUES[queue]


def _file(segment, phrase):
    script = _SCRIPTS[segment]
    index = _INDEXES[script["index"]]
    if (
        phrase
        and phrase == script["visual_only_phrase"]
        and index["revision"] == script["revision"]
        and index["approved_anchor"] is None
        and _QUEUES[script["intake"]]["status"] == "open"
    ):
        return {"status": "filed"}
    return {"status": "not filed"}


def _note(note):
    return _NOTES[note]


def _outcome(script):
    index = _INDEXES[script["index"]]
    if script["visual_only_phrase"] is None:
        return "self_contained"
    if index["revision"] != script["revision"]:
        return "wrong_revision"
    if index["approved_anchor"] is not None:
        return "mapped"
    return "gap" if _QUEUES[script["intake"]]["status"] == "open" else "closed"


def _cases(rng, count, *, outcome=None):
    pool = [
        segment
        for segment, script in _SCRIPTS.items()
        if outcome is None or _outcome(script) == outcome
    ]
    for segment in rng.sample(pool, count):
        script = _SCRIPTS[segment]
        yield {"segment": segment, "index": script["index"], "queue": script["intake"]}


def _note_cases(rng, count, *, agrees):
    pool = [
        note
        for note, entry in _NOTES.items()
        if (entry["quoted_phrase"] == _SCRIPTS[entry["segment"]]["visual_only_phrase"])
        == agrees
    ]
    return ({"note": note} for note in rng.sample(pool, count))


_FLAG = User(
    (
        "For segment {segment}, file a gap only for a visual-only phrase with no approved anchor in its current index, and only while intake is open. Don't write a description.",
        "Flag the visual-only wording in {segment} if its current index lacks an approved anchor and intake is open. Leave the script untouched.",
        "Check {segment}. File the exact visual reference only if it has no approved anchor in the index for this revision and the queue accepts new notes.",
    )
)
_VERIFY = User(
    (
        "Does note {note} quote the exact visual-only phrase in its linked current script? Don't edit it.",
        "Compare the phrase filed in {note} with the current wording in the linked segment.",
        "Check the original segment against note {note} and report whether the quoted visual reference is exact.",
    )
)
_SCRIPT = Call("script", segment="{segment}", save_as="script")
_INDEX = Call("index", index="{script.index}", save_as="ledger")
_INTAKE = Call("intake", queue="{script.intake}", save_as="gate")


def _flag_task(outcome, tail, reply):
    return Task(
        outcome,
        ((_FLAG, _SCRIPT, *tail, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _verify_task(agrees, reply):
    return Task(
        "verify_exact" if agrees else "verify_changed",
        (
            (
                _VERIFY,
                Call("note", note="{note}", save_as="filed"),
                Call("script", segment="{filed.segment}"),
                Assistant((reply,)),
            ),
        ),
        partial(_note_cases, agrees=agrees),
    )


_SEGMENT = Parameter(("segment", "script_segment"))
_INDEX_ID = Parameter(("index", "anchor_ledger"))
_QUEUE = Parameter(("queue", "review_inbox"))
SCHEMA = Schema(
    id="exhibit_audio_description_visual_reference_gap",
    offer_all_tools=True,
    tools=(
        Tool(
            "script",
            ("read_narration_line", "get_audio_script_segment"),
            (
                "Read a script line, revision, visual-only phrase and review links.",
                "Fetch the current narration wording and its index and intake references.",
            ),
            (_SEGMENT,),
        ),
        Tool(
            "index",
            ("read_visual_anchor_index", "lookup_approved_referent"),
            (
                "Read the segment's anchor, index revision and separately labeled neighbor anchor.",
                "Find approved orientation in the linked index, distinguishing this segment from its neighbor.",
            ),
            (_INDEX_ID,),
        ),
        Tool(
            "intake",
            ("read_gap_intake_status", "inspect_gap_queue"),
            (
                "Check whether the gap queue is accepting notes.",
                "Read open or closed intake without filing.",
            ),
            (_QUEUE,),
        ),
        Tool(
            "file",
            ("file_visual_reference_gap", "record_unanchored_phrase"),
            (
                "File the exact unresolved visual phrase for a segment; do not revise narration.",
                "Log a segment's unanchored wording without writing a replacement.",
            ),
            (_SEGMENT, Parameter(("phrase", "exact_quote"))),
        ),
        Tool(
            "note",
            ("read_filed_gap_note", "get_recorded_visual_phrase"),
            (
                "Read a filed quote and its segment reference.",
                "Fetch the recorded wording, not the live script.",
            ),
            (Parameter(("note", "gap_note")),),
        ),
    ),
    tasks=(
        Task(
            "copy_script",
            (
                (
                    User(
                        (
                            "Read back the current line in {segment}; don't flag anything.",
                            "What exactly does the narrator say in segment {segment}?",
                            "Give me the wording of {segment}, without creating a note.",
                        )
                    ),
                    _SCRIPT,
                    Assistant(("{script.line}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_index",
            (
                (
                    User(
                        (
                            "Show the approved segment anchor and the separate neighbor entry from index {index}.",
                            "What does index {index} record for this segment versus its neighbor?",
                            "Read anchor index {index}; keep the neighboring anchor separate.",
                        )
                    ),
                    Call("index", index="{index}"),
                    Assistant(
                        (
                            "Index revision {result.revision}: segment anchor {result.approved_anchor}; neighbor anchor {result.neighbor_anchor}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "intake_only",
            (
                (
                    User(
                        (
                            "Is gap intake {queue} accepting notes? Don't submit one.",
                            "Read the current intake status of {queue} only.",
                            "Tell me whether queue {queue} is open for gap reports.",
                        )
                    ),
                    Call("intake", queue="{queue}"),
                    Assistant(("Intake is {result.status}.",)),
                ),
            ),
            _cases,
        ),
        _flag_task(
            "gap",
            (
                _INDEX,
                _INTAKE,
                Call("file", segment="{segment}", phrase="{script.visual_only_phrase}"),
            ),
            "I filed '{script.visual_only_phrase}' as an unresolved reference. The neighbor's anchor is not evidence for it.",
        ),
        _flag_task(
            "self_contained",
            (),
            "The current line has no visual-only phrase. I did not file a gap.",
        ),
        _flag_task(
            "mapped",
            (_INDEX,),
            "The current index already anchors '{script.visual_only_phrase}' to {ledger.approved_anchor}. I did not file a gap.",
        ),
        _flag_task(
            "wrong_revision",
            (_INDEX,),
            "The index is for {ledger.revision}, not current revision {script.revision}. It can't establish a gap here. Nothing was filed.",
        ),
        _flag_task(
            "closed",
            (_INDEX, _INTAKE),
            "'{script.visual_only_phrase}' is unanchored in the current index, but intake is closed. Nothing was filed.",
        ),
        _verify_task(
            True,
            "The filed quote matches the current phrase exactly: '{result.visual_only_phrase}'.",
        ),
        _verify_task(
            False,
            "The note quotes '{filed.quoted_phrase}', but the current script says '{result.visual_only_phrase}'.",
        ),
    ),
)
SIMULATIONS = {
    "script": (direct_case, _script),
    "index": (direct_case, _index),
    "intake": (direct_case, _intake),
    "file": (direct_case, _file),
    "note": (direct_case, _note),
}
