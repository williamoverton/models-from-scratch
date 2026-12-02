"""Keep physical audio segments separate from their placements in a stop sequence."""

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


def _fixtures():
    rng = Random(27041)
    records = {}
    for case_id in rng.sample(range(10000, 99999), 800):
        edition, other = rng.sample(("spring", "autumn", "winter", "summer"), 2)
        cue = rng.choice(("Welcome", "Threshold", "Look around", "Start here"))
        a, b, d = [f"S{n}" for n in rng.sample(range(100, 999), 3)]
        x, y = rng.sample(range(11, 50), 2)
        start = rng.randint(0, 60)
        # The production placement map and the deployed index are separate sources.
        placements = (f"{x}.1", f"{x}.3", f"{y}.1")
        planned = (a, a, rng.choice((a, b)))
        manifest = dict(zip(placements, planned))
        slots = dict(zip(placements, planned))
        if rng.choice((False, True)):
            slot = rng.choice(placements)
            slots[slot] = b if slots[slot] == a else a
        records[f"AU{case_id}"] = {
            "cue": cue,
            "edition": edition,
            "other": other,
            "segments": (a, b, d),
            "slots": slots,
            "manifest": manifest,
            "wrong": {f"{x}.1": d},
            "other_manifest": {f"{x}.1": d} if rng.choice((False, True)) else {},
            "manifest_ids": dict(
                zip((edition, other), (f"P{n}" for n in rng.sample(range(100, 999), 2)))
            ),
            "timing": {
                a: (start, start + 7),
                b: (start + 12, start + 18),
                d: (start + 25, start + 31),
            },
            "notes": dict(
                zip(
                    slots,
                    rng.sample(
                        ("before object", "after chime", "on landing", "at doorway"), 3
                    ),
                )
            ),
        }
    return records


RECORDS = _fixtures()


def _pairs(placements):
    return ", ".join(f"{slot}={segment}" for slot, segment in placements.items())


def _segments(ref, cue):
    row = RECORDS[ref]
    if cue != row["cue"]:
        return {"hits": "none"}
    a, b, d = row["segments"]
    return {"hits": f"{row['edition']}: {a}, {b}; {row['other']}: {d}"}


def _placements(row, edition):
    if edition == row["edition"]:
        return row["slots"]
    return row["wrong"] if edition == row["other"] else {}


def _occurrences(ref, edition, cue):
    row = RECORDS[ref]
    placements = _placements(row, edition) if cue == row["cue"] else {}
    return {
        "sequence": _pairs(placements) or "none",
        "manifest_id": row["manifest_ids"].get(edition, "unrecorded"),
    }


def _manifest(ref, manifest_id, cue):
    row = RECORDS[ref]
    placements = {}
    if manifest_id == row["manifest_ids"][row["edition"]]:
        placements = row["manifest"]
    elif manifest_id == row["manifest_ids"][row["other"]]:
        placements = row["other_manifest"]
    return {
        "expected": _pairs(placements) if cue == row["cue"] and placements else "none"
    }


def _timing(ref, segment):
    bounds = RECORDS[ref]["timing"].get(segment)
    return {"window": f"{bounds[0]}–{bounds[1]} s" if bounds else "not measured"}


def _note(ref, edition, slot):
    row = RECORDS[ref]
    return {
        "note": row["notes"].get(slot, "no note")
        if edition == row["edition"]
        else "no note"
    }


def _cases(rng, count, *, disagree=None):
    pool = [
        ref
        for ref, row in RECORDS.items()
        if disagree is None or (row["slots"] != row["manifest"]) == disagree
    ]
    for ref in rng.sample(pool, count):
        row = RECORDS[ref]
        slots = row["slots"]
        yield {
            "ref": ref,
            "cue": row["cue"],
            "edition": row["edition"],
            "manifest_id": row["manifest_ids"][row["edition"]],
            "segment": rng.choice(row["segments"]),
            "slot": rng.choice(tuple(slots)),
            "used": ", ".join(dict.fromkeys(slots.values())),
            "difference": ", ".join(
                f"{slot}: {segment} vs {row['manifest'][slot]}"
                for slot, segment in slots.items()
                if segment != row["manifest"][slot]
            ),
        }


AUDIT = User(
    (
        "For {ref}, list the physical segments actually used for '{cue}' in {edition} and each stop.slot placement. Check the signed manifest and flag any mismatch; don't edit.",
        "Audit the {edition} '{cue}' index in {ref}. Separate used clips from stop.slot uses; cross-check the manifest and leave the index alone.",
        "In {ref}, reconcile the {edition} placements of '{cue}' with the manifest. Keep repeated uses separate from distinct used segments, and report discrepancies only, no edits.",
    )
)


def _audit(task_id, disagree, answer):
    return Task(
        task_id,
        (
            (
                AUDIT,
                Call("segments", ref="{ref}", cue="{cue}", save_as="hits"),
                Call(
                    "occurrences",
                    ref="{ref}",
                    edition="{edition}",
                    cue="{cue}",
                    save_as="observed",
                ),
                Call(
                    "manifest",
                    ref="{ref}",
                    manifest_id="{observed.manifest_id}",
                    cue="{cue}",
                    save_as="signed",
                ),
                Assistant(
                    (
                        f"Used segments: {{used}}. Stop.slot uses: {{observed.sequence}}. {answer}",
                    )
                ),
            ),
        ),
        partial(_cases, disagree=disagree),
    )


def _read(task_id, call, variants, answer):
    return Task(task_id, ((User(variants), call, Assistant((answer,))),), _cases)


REF = Parameter(("ref", "project"))
CUE = Parameter(("cue", "label"))
EDITION = Parameter(("edition", "tour_edition"))
SEGMENT = Parameter(("segment", "clip_id"))
SLOT = Parameter(("slot", "stop_slot"))
MANIFEST = Parameter(("manifest_id", "signed_map_id"))

SCHEMA = Schema(
    "museum_audio_index_shared_intro_occurrences",
    (
        Tool(
            "segments",
            ("scan_cue_clips", "find_labelled_audio"),
            (
                "Find physical segments by cue across editions.",
                "List labelled audio assets and their edition.",
            ),
            (REF, CUE),
        ),
        Tool(
            "occurrences",
            ("read_cue_uses", "show_stop_slots"),
            (
                "Read stop.slot uses and the linked manifest ID for an edition and cue.",
                "Get indexed placements and their signed-map ID.",
            ),
            (REF, EDITION, CUE),
        ),
        Tool(
            "manifest",
            ("read_signed_placements", "open_cue_manifest"),
            (
                "Read expected cue placements from a separately signed manifest ID.",
                "Look up the production cue map by signed manifest ID.",
            ),
            (REF, MANIFEST, CUE),
        ),
        Tool(
            "timing",
            ("measure_segment_window", "read_clip_bounds"),
            (
                "Read the physical segment's measured time bounds.",
                "Get the source audio window for one segment ID.",
            ),
            (REF, SEGMENT),
        ),
        Tool(
            "note",
            ("read_placement_note", "get_slot_annotation"),
            (
                "Read the annotation for a specific stop.slot within an edition.",
                "Look up the curator's cueing note for an edition and slot.",
            ),
            (REF, EDITION, SLOT),
        ),
    ),
    (
        _audit("confirmed", False, "The signed manifest agrees."),
        _audit("mismatch", True, "Index vs. manifest: {difference}. No edit made."),
        _read(
            "inventory",
            Call("segments", ref="{ref}", cue="{cue}"),
            (
                "Which physical clips in {ref} carry '{cue}', across editions?",
                "Find all assets tagged '{cue}' in {ref}; include other editions.",
                "Show me the edition and clip IDs for every '{cue}' source in {ref}.",
            ),
            "Physical hits: {result.hits}.",
        ),
        _read(
            "indexed_uses",
            Call("occurrences", ref="{ref}", edition="{edition}", cue="{cue}"),
            (
                "What stop.slot entries currently use '{cue}' in {ref}'s {edition} index?",
                "List actual {edition} placements of '{cue}' in {ref}, including repeat uses.",
                "Read the cue index for {ref}, {edition}, '{cue}'; I want the uses, not the asset list.",
            ),
            "Indexed stop.slot uses: {result.sequence}.",
        ),
        _read(
            "expected_uses",
            Call("manifest", ref="{ref}", manifest_id="{manifest_id}", cue="{cue}"),
            (
                "Read just the signed '{cue}' placement map {manifest_id} in {ref}.",
                "What stop.slot assignments does manifest {manifest_id} expect for '{cue}' in {ref}?",
                "Use production manifest {manifest_id}, not the index: where should '{cue}' be placed in {ref}?",
            ),
            "The manifest says {result.expected}.",
        ),
        _read(
            "clip_window",
            Call("timing", ref="{ref}", segment="{segment}"),
            (
                "How is clip {segment} bounded in the source audio for {ref}?",
                "Read {segment}'s measured in/out points in {ref}.",
                "Give me the physical timestamp window for {ref} segment {segment}.",
            ),
            "Source window: {result.window}.",
        ),
        _read(
            "underqualified_edit",
            Call("note", ref="{ref}", edition="{edition}", slot="{slot}"),
            (
                "Pull the cueing note for {ref} {edition} stop.slot {slot}. Maybe move the cue, but I haven't picked a destination.",
                "I might move {ref}'s {edition} cue at {slot}. Show me its note first; no new slot is confirmed.",
                "Read the annotation at {slot} in {ref} {edition}. Don't move anything until I give you the new position.",
            ),
            "Note: {result.note}. I have not moved the cue.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("segments", _segments),
        ("occurrences", _occurrences),
        ("manifest", _manifest),
        ("timing", _timing),
        ("note", _note),
    )
}
