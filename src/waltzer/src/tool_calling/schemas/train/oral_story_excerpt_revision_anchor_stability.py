"""Carry archival consent using exact span and identity metadata only."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Transfer:
    old_anchor: str
    revision: str
    new_anchor: str
    approved_lines: str
    mapped_old: str
    mapped_new: str
    actual_new: str
    approved_voice: str
    actual_voice: str
    approved_wording: str
    actual_wording: str
    outlet: str


def _records():
    rng = Random(90461)
    keys = iter(rng.sample(range(0x1000, 0x10000), 18000))
    for i in range(3000):
        grant, old, revision, new, wording, different_wording = (
            f"{next(keys):04X}" for _ in range(6)
        )
        start, width = rng.randrange(10, 81), rng.randrange(2, 7)
        new_start = start + rng.randrange(-5, 9)
        old_lines, new_lines = (
            f"{start}–{start + width}",
            f"{new_start}–{new_start + width}",
        )
        voice, different_voice = rng.sample(
            ("Alba", "Bryn", "Daro", "Jun", "Miri", "Tam"), 2
        )
        mapped_old, mapped_new, actual_new = old_lines, new_lines, new_lines
        actual_voice, actual_wording = voice, wording
        branch = i % 6
        if branch == 1:
            new = ""
        elif branch == 2:
            mapped_old = f"{start}–{start + width - 1}"
        elif branch == 3:
            actual_new = f"{new_start}–{new_start + width + 1}"
        elif branch == 4:
            actual_wording = different_wording
        elif branch == 5:
            actual_voice = different_voice
        yield (
            grant,
            _Transfer(
                old,
                revision,
                new,
                old_lines,
                mapped_old,
                mapped_new,
                actual_new,
                voice,
                actual_voice,
                wording,
                actual_wording,
                rng.choice(("gallery", "web", "bulletin")),
            ),
        )


_GRANTS = dict(_records())
_OLD = {record.old_anchor: record for record in _GRANTS.values()}
_NEW = {record.new_anchor: record for record in _GRANTS.values() if record.new_anchor}


def _grant(grant):
    record = _GRANTS[grant]
    return {
        "anchor": record.old_anchor,
        "lines": record.approved_lines,
        "speaker": record.approved_voice,
        "wording_key": record.approved_wording,
        "outlet": record.outlet,
    }


def _alignment(old_anchor, revision):
    record = _OLD[old_anchor]
    if record.revision != revision or not record.new_anchor:
        return {"status": "no mapped anchor"}
    return {
        "old_lines": record.mapped_old,
        "new_lines": record.mapped_new,
        "anchor": record.new_anchor,
    }


def _metadata(anchor):
    record = _NEW[anchor]
    return {
        "lines": record.actual_new,
        "speaker": record.actual_voice,
        "wording_key": record.actual_wording,
    }


def _issue(record):
    if not record.new_anchor:
        return "unmapped"
    if record.approved_lines != record.mapped_old:
        return "partial_source"
    if record.mapped_new != record.actual_new:
        return "target_bounds"
    if record.approved_wording != record.actual_wording:
        return "reworded"
    if record.approved_voice != record.actual_voice:
        return "reattributed"
    return "preserved"


def _carry(grant, anchor):
    record = _GRANTS[grant]
    if anchor != record.new_anchor or _issue(record) != "preserved":
        return {"status": "not carried"}
    return {"status": "consent carried", "outlet": record.outlet}


def _cases(rng, count, *, branch=None, linked=False):
    eligible = tuple(
        grant
        for grant, record in _GRANTS.items()
        if (not linked or record.new_anchor)
        and (branch is None or _issue(record) == branch)
    )
    for grant in rng.sample(eligible, count):
        record = _GRANTS[grant]
        yield {
            "grant": grant,
            "revision": record.revision,
            "old": record.old_anchor,
            "anchor": record.new_anchor,
        }


GRANT = Parameter(("grant", "consent_ref"))
OLD = Parameter(("old_anchor", "original_anchor"))
REVISION = Parameter(("revision", "new_edition"))
ANCHOR = Parameter(("anchor", "revised_anchor"))
GRANT_READ = Call("grant", grant="{grant}", save_as="signed")
ALIGN = Call(
    "alignment", old_anchor="{signed.anchor}", revision="{revision}", save_as="map"
)
METADATA = Call("metadata", anchor="{map.anchor}", save_as="current")
REQUEST = User(
    (
        "Carry consent {grant} to revision {revision} only if the full span aligns exactly and wording and speaker are unchanged. No transcript text.",
        "For revision {revision}, reuse {grant} only when both mapped ranges match the records and the same speaker said exactly the same words. Metadata only.",
        "Check {grant} against {revision}. Carry the existing scope only if exact alignment, wording and attribution are verified. Don't quote the passage.",
    )
)
_REPLIES = {
    "target_bounds": "Nothing carried: the crosswalk maps to lines {map.new_lines}, but revision metadata has {current.lines}.",
    "reworded": "Nothing carried: the spans align, but exact-wording keys differ ({signed.wording_key} vs. {current.wording_key}).",
    "reattributed": "Nothing carried: bounds and wording match, but attribution changed from {signed.speaker} to {current.speaker}.",
}


def _trace(branch):
    steps = (REQUEST, GRANT_READ, ALIGN)
    if branch == "unmapped":
        return (
            *steps,
            Assistant(
                (
                    "Nothing carried: {signed.anchor} has no mapped anchor in {revision}.",
                )
            ),
        )
    if branch == "partial_source":
        return (
            *steps,
            Assistant(
                (
                    "Nothing carried: the grant covers lines {signed.lines}, but the crosswalk maps only {map.old_lines} from the original.",
                )
            ),
        )
    steps += (METADATA,)
    if branch in _REPLIES:
        return (*steps, Assistant((_REPLIES[branch],)))
    return (
        *steps,
        Call("carry", grant="{grant}", anchor="{map.anchor}"),
        Assistant(
            (
                "{result.status} to {map.anchor} for {result.outlet} only. Full spans, exact wording and speaker match.",
            )
        ),
    )


SIMULATIONS = {
    "grant": (direct_case, _grant),
    "alignment": (direct_case, _alignment),
    "metadata": (direct_case, _metadata),
    "carry": (direct_case, _carry),
}

SCHEMA = Schema(
    id="oral_story_excerpt_revision_anchor_stability",
    offer_all_tools=True,
    tools=(
        Tool(
            "grant",
            ("read_original_consent", "read_signed_anchor"),
            (
                "Read signed span, speaker, exact-wording key and outlet.",
                "Look up the original consent snapshot, not the transcript.",
            ),
            (GRANT,),
        ),
        Tool(
            "alignment",
            ("read_revision_crosswalk", "find_mapped_anchor"),
            (
                "Find the mapped anchor and both ranges in a revision.",
                "Look up old and new line bounds in a revision crosswalk.",
            ),
            (OLD, REVISION),
        ),
        Tool(
            "metadata",
            ("read_revised_anchor", "inspect_anchor_identity"),
            (
                "Read actual revision bounds, speaker and exact-wording key.",
                "Get revised span identity metadata without opening text.",
            ),
            (ANCHOR,),
        ),
        Tool(
            "carry",
            ("carry_excerpt_consent", "copy_unchanged_consent"),
            (
                "Carry verified consent without broadening the original scope.",
                "Copy the existing grant to a verified unchanged anchor.",
            ),
            (GRANT, ANCHOR),
        ),
        Tool(
            "new_review",
            ("open_fresh_consent_review", "request_new_anchor_signoff"),
            (
                "Open a fresh consent review, without carrying a prior grant.",
                "Request new approval for a particular revised anchor.",
            ),
            (ANCHOR,),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_trace(branch),), partial(_cases, branch=branch))
            for branch in (
                "unmapped",
                "partial_source",
                "target_bounds",
                "reworded",
                "reattributed",
                "preserved",
            )
        ),
        Task(
            "revision_missing",
            (
                (
                    User(
                        (
                            "I'm considering moving consent {grant}, but don't have the new revision yet. Read the original scope only.",
                            "What did {grant} originally cover? The replacement revision isn't selected; no changes.",
                            "Before I pick a revision, look up the approved anchor, lines, speaker and outlet for {grant}.",
                        )
                    ),
                    GRANT_READ,
                    Assistant(
                        (
                            "{signed.anchor}, lines {signed.lines}, {signed.speaker}, for {signed.outlet} only. Nothing changed; I'd need the destination revision.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "crosswalk_only",
            (
                (
                    User(
                        (
                            "Read the crosswalk for original anchor {old} into {revision}. I need both mapped ranges, not consent.",
                            "Where does {old} map in revision {revision}? Show the crosswalk bounds only.",
                            "For {old} and edition {revision}, pull the anchor mapping as recorded. Leave the consent record alone.",
                        )
                    ),
                    Call(
                        "alignment",
                        old_anchor="{old}",
                        revision="{revision}",
                        save_as="map",
                    ),
                    Assistant(
                        (
                            "Lines {map.old_lines} → {map.anchor}, lines {map.new_lines}, per the crosswalk.",
                        )
                    ),
                ),
            ),
            partial(_cases, linked=True),
        ),
        Task(
            "metadata_only",
            (
                (
                    User(
                        (
                            "What lines, speaker and exact-wording key are on revised anchor {anchor}? No transcript text.",
                            "Read the revision metadata for {anchor}, not the old grant or the crosswalk.",
                            "Show {anchor}'s actual range, attribution and wording key without quoting or making changes.",
                        )
                    ),
                    Call("metadata", anchor="{anchor}", save_as="current"),
                    Assistant(
                        (
                            "{anchor}: lines {current.lines}, {current.speaker}, wording key {current.wording_key}.",
                        )
                    ),
                ),
            ),
            partial(_cases, linked=True),
        ),
    ),
)
