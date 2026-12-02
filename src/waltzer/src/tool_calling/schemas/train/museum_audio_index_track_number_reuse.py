"""Resolve a reused track number only within the documented release scope."""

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


def _fixtures():
    rng = Random(49261)
    records = {}
    for number in rng.sample(range(10000, 99999), 1024):
        revisions = rng.sample(("amber", "slate", "jade", "ochre"), 2)
        languages = rng.sample(("en", "es", "ar", "fr", "cy"), 2)
        ids = rng.sample(range(100, 999), 4)
        assets = rng.sample(range(1000, 9999), 5)
        qualifiers = tuple(product(revisions, languages))
        selected = rng.choice(qualifiers)
        revision, language = selected
        visibility = rng.choice(("both", "both", "revision", "language"))
        badge = (
            None if visibility == "language" else revision,
            None if visibility == "revision" else language,
        )
        # Delivery records mastered files; the published index may still point at an old file.
        receipts = {f"T{i}": f"M{asset}" for i, asset in zip(ids, assets)}
        stale = rng.choice((True, False))
        entries = {
            key: (f"T{i}", f"M{assets[-1] if stale and key == selected else asset}")
            for key, i, asset in zip(qualifiers, ids, assets)
        }
        records[f"GL{number}"] = {
            "number": str(rng.randint(3, 40)),
            "entries": entries,
            "badge": badge,
            "receipts": receipts,
            "revision": revision,
            "notes": dict(
                zip(
                    revisions,
                    rng.sample(
                        (
                            "new doorway",
                            "labels moved",
                            "cases reordered",
                            "loop shortened",
                        ),
                        2,
                    ),
                )
            ),
        }
    return records


RECORDS = _fixtures()


def _qualified(entries):
    return (
        ", ".join(f"{rev}/{lang} {key}" for (rev, lang), (key, _) in entries.items())
        or "none"
    )


def _candidates(ref, track):
    row = RECORDS[ref]
    return {
        "candidates": _qualified(row["entries"]) if track == row["number"] else "none"
    }


def _badge(ref):
    rev, lang = RECORDS[ref]["badge"]
    return {"revision": rev or "unrecorded", "language": lang or "unrecorded"}


def _entry(ref, track, revision, language):
    row = RECORDS[ref]
    found = row["entries"].get((revision, language)) if track == row["number"] else None
    return (
        {"candidate": found[0], "asset": found[1]}
        if found
        else {"candidate": "none", "asset": "none"}
    )


def _delivery(ref, candidate):
    return {"asset": RECORDS[ref]["receipts"].get(candidate, "unrecorded")}


def _revision_note(ref, revision):
    return {"change": RECORDS[ref]["notes"].get(revision, "unrecorded")}


def _branch(row):
    rev, lang = row["badge"]
    if rev is None or lang is None:
        return "ambiguous"
    key, asset = row["entries"][rev, lang]
    return "verified" if row["receipts"][key] == asset else "drift"


def _cases(rng, count, *, state=None):
    pool = [
        ref for ref, row in RECORDS.items() if state is None or _branch(row) == state
    ]
    for ref in rng.sample(pool, count):
        row = RECORDS[ref]
        rev, lang = row["badge"]
        candidates = {
            key: value
            for key, value in row["entries"].items()
            if (rev is None or key[0] == rev) and (lang is None or key[1] == lang)
        }
        yield {
            "ref": ref,
            "track": row["number"],
            "revision": row["revision"],
            "candidate": rng.choice(tuple(row["entries"].values()))[0],
            "remaining": _qualified(candidates),
        }


RESOLVE = User(
    (
        "For {ref}, identify track {track} from the guide badge and check any exact match against the delivery receipt. Keep qualified candidates if the badge is incomplete; don't update the index.",
        "Which file does {ref}'s guide mean by track {track}? Use its recorded revision and language; confirm a unique match against delivery, or report the remaining candidates.",
        "Resolve reused track {track} in {ref} based on the badge, verifying a unique match in the delivery ledger. Don't assume missing scope or change anything.",
    )
)


def _resolve_task(state, answer):
    trace = (RESOLVE, Call("badge", ref="{ref}", save_as="scope"))
    if state == "ambiguous":
        trace += (Call("candidates", ref="{ref}", track="{track}"),)
    else:
        trace += (
            Call(
                "entry",
                ref="{ref}",
                track="{track}",
                revision="{scope.revision}",
                language="{scope.language}",
                save_as="entry",
            ),
            Call(
                "delivery",
                ref="{ref}",
                candidate="{entry.candidate}",
                save_as="receipt",
            ),
        )
    return Task(state, (trace + (Assistant((answer,)),),), partial(_cases, state=state))


def _read(task_id, call, variants, answer):
    return Task(task_id, ((User(variants), call, Assistant((answer,))),), _cases)


REF = Parameter(("ref", "gallery_file"))
TRACK = Parameter(("track", "track_number"))
REV = Parameter(("revision", "gallery_revision"))
LANG = Parameter(("language", "locale"))
CANDIDATE = Parameter(("candidate", "entry_id"))

SCHEMA = Schema(
    "museum_audio_index_track_number_reuse",
    (
        Tool(
            "badge",
            ("read_guide_badge", "get_badge_scope"),
            (
                "Read the guide badge's recorded gallery revision and language.",
                "Look up documented guide scope; either field can be missing.",
            ),
            (REF,),
        ),
        Tool(
            "candidates",
            ("find_numbered_tracks", "list_track_candidates"),
            (
                "Find all candidates for the reused number with revision and language.",
                "List numbered tracks across every gallery revision and language.",
            ),
            (REF, TRACK),
        ),
        Tool(
            "entry",
            ("read_qualified_track", "lookup_revision_track"),
            (
                "Read the index entry for a fully qualified track number.",
                "Look up the track ID and indexed asset for the exact revision and language.",
            ),
            (REF, TRACK, REV, LANG),
        ),
        Tool(
            "delivery",
            ("read_track_receipt", "get_delivered_asset"),
            (
                "Read the independent delivery receipt by candidate ID.",
                "Get the mastered asset logged at delivery for an index entry.",
            ),
            (REF, CANDIDATE),
        ),
        Tool(
            "revision_note",
            ("read_revision_notes", "get_gallery_change"),
            (
                "Read what changed in one gallery revision.",
                "Look up the gallery change note for a named revision.",
            ),
            (REF, REV),
        ),
    ),
    (
        _resolve_task(
            "verified",
            "{scope.revision}/{scope.language} {entry.candidate} uses {entry.asset}; delivery confirms it.",
        ),
        _resolve_task(
            "drift",
            "{scope.revision}/{scope.language} identifies {entry.candidate}, but the index says {entry.asset} and delivery says {receipt.asset}. I can't confirm the file.",
        ),
        _resolve_task(
            "ambiguous",
            "Badge: revision {scope.revision}, language {scope.language}. Keep separate candidates: {remaining}. No single file is confirmed.",
        ),
        _read(
            "number_inventory",
            Call("candidates", ref="{ref}", track="{track}"),
            (
                "List every revision/language candidate for track {track} in {ref}, regardless of the badge.",
                "Where has {ref} reused track {track}? Give qualified IDs, not one pick.",
                "Show all entries for number {track} in {ref}; keep revisions and languages attached.",
            ),
            "Candidates: {result.candidates}.",
        ),
        _read(
            "receipt_only",
            Call("delivery", ref="{ref}", candidate="{candidate}"),
            (
                "Which asset was actually delivered for candidate {candidate} in {ref}?",
                "Read {ref}'s delivery receipt for {candidate}; ignore the index value.",
                "Show the mastered file on record for {ref} entry {candidate}.",
            ),
            "Delivery receipt asset: {result.asset}.",
        ),
        _read(
            "underqualified_relabel",
            Call("revision_note", ref="{ref}", revision="{revision}"),
            (
                "Read the {revision} change note in {ref}. I may relabel track {track}, but haven't confirmed the language or replacement.",
                "Before I decide whether to renumber {track}, show the {revision} gallery note in {ref}. Don't act yet.",
                "What changed in {ref} revision {revision}? A relabel of track {track} is on hold pending the exact entry and new label.",
            ),
            "Revision note: {result.change}. No relabel made.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("badge", _badge),
        ("candidates", _candidates),
        ("entry", _entry),
        ("delivery", _delivery),
        ("revision_note", _revision_note),
    )
}
