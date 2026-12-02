"""Invalidate only linked formats and require evidence before clearing audio."""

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


SECTIONS = ("editorial", "listings", "volunteer column", "masthead", "closing note")
FORMATS = ("audio", "large print", "braille")


def _revision(issue):
    return Random(f"accessible/text/{issue}").randrange(10, 70)


def _dependencies(issue, section):
    rng = Random(f"accessible/map/{issue}/{section}")
    formats = ",".join(kind for kind in FORMATS if rng.randrange(2)) or "none"
    return {"formats": formats, "revision": f"r{_revision(issue)}"}


def _flag(issue, section, formats, revision):
    if formats == "none" or _dependencies(issue, section) != {
        "formats": formats,
        "revision": revision,
    }:
        return {"status": "not flagged; dependency set or revision did not match"}
    return {"status": "stale", "formats": formats}


def _audio_evidence(issue):
    rng = Random(f"accessible/audio-proof/{issue}")
    revision = _revision(issue)
    source = revision - rng.choice((0, 0, 0, 1, 2))
    return {
        "needed": f"r{revision}",
        "source": f"r{source}",
        "qa": rng.choice(("passed", "passed", "pending", "failed")),
        "artifact": f"{rng.getrandbits(24):06x}",
    }


def _ready(proof):
    return proof["source"] == proof["needed"] and proof["qa"] == "passed"


def _mark_current(issue, artifact, revision):
    proof = _audio_evidence(issue)
    if (
        not _ready(proof)
        or artifact != proof["artifact"]
        or revision != proof["needed"]
    ):
        return {"status": "not cleared; matching audio and passing QA are required"}
    return {"status": "current", "revision": revision}


def _reader_audio(issue, expected):
    rng = Random(f"accessible/player/{issue}")
    revision = _revision(issue)
    visible = rng.choice(
        (f"r{revision}", f"r{revision - 1}", f"r{revision - 2}", "unavailable")
    )
    return {
        "player_source": visible,
        "check": "matches" if visible == expected else "differs",
    }


def _cases(rng, count, *, linked=None, ready=None):
    while count:
        issue = f"{rng.getrandbits(36):09x}"
        section = rng.choice(SECTIONS)
        if (
            linked is not None
            and (_dependencies(issue, section)["formats"] != "none") != linked
        ):
            continue
        if ready is not None and _ready(_audio_evidence(issue)) != ready:
            continue
        yield {
            "issue": issue,
            "section": section,
            "expected": f"r{_revision(issue) - rng.choice((0, 0, 1))}",
        }
        count -= 1


ISSUE = Parameter(("issue", "issue_id"))
SECTION = Parameter(("section", "changed_section"))
REVISION = Parameter(("revision", "text_revision"))

INVALIDATE = User(
    (
        "Text in {issue}'s {section} changed. Flag only the accessible formats that use that section as stale.",
        "The {section} of issue {issue} has been updated. Mark affected formats stale, but leave unrelated formats alone.",
        "For {issue}, we edited the {section}. Apply stale flags only where the dependency map says the text is reused.",
    )
)
DEPENDENCIES = User(
    (
        "We might revise the {section} in {issue}. What accessible formats would that affect? Don't flag anything yet.",
        "Check what depends on {issue}'s {section} before we approve the edit. Read only.",
        "For issue {issue}, list accessible formats tied to the {section}. Don't change their status.",
    )
)
PROMOTE = User(
    (
        "For {issue}, mark audio current only if the export uses the current text and passed QA.",
        "Clear the audio stale flag for {issue} if there's a passing proof for the current text revision. Otherwise leave it alone.",
        "Check the audio proof for issue {issue}. Go ahead and mark it current once the source revision matches and QA is passed.",
    )
)
VERIFY = User(
    (
        "The desk expects the player for {issue} to use text revision {expected}. Compare that against the reader's actual audio.",
        "Does the reader-facing audio for {issue} actually come from {expected}? Check the player, not the proof log.",
        "For {issue}, {expected} is the source revision we expect in the player. Does the public audio match?",
    )
)

SCHEMA = Schema(
    id="community_issue_accessible_format_dependency",
    tools=(
        Tool(
            "dependencies",
            ("read_format_dependencies", "get_section_format_links"),
            (
                "Read formats reusing a section and its current text revision.",
                "Get the exact stale-flag targets for a section change.",
            ),
            (ISSUE, SECTION),
        ),
        Tool(
            "flag",
            ("flag_dependent_formats", "mark_linked_media_stale"),
            (
                "Mark only the exact linked formats stale at the given revision.",
                "Flag a section's dependent media if the map and revision still match.",
            ),
            (ISSUE, SECTION, Parameter(("formats", "linked_formats")), REVISION),
        ),
        Tool(
            "proof",
            ("read_audio_proof", "get_audio_export_evidence"),
            (
                "Read the export, its text revision, current revision and QA.",
                "Get evidence needed to clear stale audio.",
            ),
            (ISSUE,),
        ),
        Tool(
            "promote",
            ("mark_audio_current", "clear_audio_stale_flag"),
            (
                "Mark a QA-passed audio export current for matching text.",
                "Clear the audio flag using the reviewed artifact and its source revision.",
            ),
            (ISSUE, Parameter(("artifact", "reviewed_export")), REVISION),
        ),
        Tool(
            "verify",
            ("compare_player_audio", "verify_public_audio_source"),
            (
                "Compare the reader player's actual source to an expected revision.",
                "Check which source version the public audio is really serving.",
            ),
            (ISSUE, Parameter(("expected", "expected_source"))),
        ),
    ),
    tasks=(
        Task(
            "invalidate_linked_formats",
            (
                (
                    INVALIDATE,
                    Call(
                        "dependencies",
                        save_as="links",
                        issue="{issue}",
                        section="{section}",
                    ),
                    Call(
                        "flag",
                        issue="{issue}",
                        section="{section}",
                        formats="{links.formats}",
                        revision="{links.revision}",
                    ),
                    Assistant(
                        (
                            "Marked {result.formats} stale. Unlinked formats were left alone.",
                        )
                    ),
                ),
            ),
            partial(_cases, linked=True),
        ),
        Task(
            "leave_unlinked_formats_alone",
            (
                (
                    INVALIDATE,
                    Call("dependencies", issue="{issue}", section="{section}"),
                    Assistant(
                        (
                            "No accessible format uses that section, so I didn't flag anything.",
                        )
                    ),
                ),
            ),
            partial(_cases, linked=False),
        ),
        Task(
            "preview_dependencies",
            (
                (
                    DEPENDENCIES,
                    Call("dependencies", issue="{issue}", section="{section}"),
                    Assistant(
                        (
                            "Formats tied to the {section}: {result.formats}. I haven't changed their status.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "clear_with_passing_proof",
            (
                (
                    PROMOTE,
                    Call("proof", save_as="proof", issue="{issue}"),
                    Call(
                        "promote",
                        issue="{issue}",
                        artifact="{proof.artifact}",
                        revision="{proof.source}",
                    ),
                    Assistant(
                        (
                            "Audio is marked {result.status} for {result.revision}; the matching export passed QA.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=True),
        ),
        Task(
            "withhold_without_passing_proof",
            (
                (
                    PROMOTE,
                    Call("proof", issue="{issue}"),
                    Assistant(
                        (
                            "I didn't mark audio current: the export uses {result.source}, current text is {result.needed}, and QA is {result.qa}.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=False),
        ),
        Task(
            "compare_reader_audio",
            (
                (
                    VERIFY,
                    Call("verify", issue="{issue}", expected="{expected}"),
                    Assistant(
                        (
                            "Player source: {result.player_source}. It {result.check} against the expected revision.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "dependencies": (direct_case, _dependencies),
    "flag": (direct_case, _flag),
    "proof": (direct_case, _audio_evidence),
    "promote": (direct_case, _mark_current),
    "verify": (direct_case, _reader_audio),
}
