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


# Signed scope, permitted use, transcript revision, copy status, staff review.
INTERVIEWS = {
    "OH-114": (
        "transcript only, pp. 2–4",
        "classroom",
        "TR-114b",
        "checked",
        "not started",
    ),
    "OH-128": (
        "audio and transcript",
        "onsite exhibit",
        "TR-128c",
        "checked",
        "in review",
    ),
    "OH-137": (
        "transcript only, pp. 1–3",
        "onsite exhibit",
        "TR-137a",
        "draft",
        "not started",
    ),
    "OH-142": (
        "transcript only, pp. 3–6",
        "classroom",
        "TR-142d",
        "checked",
        "in review",
    ),
    "OH-156": (
        "audio and transcript",
        "classroom",
        "TR-156b",
        "checked",
        "not started",
    ),
    "OH-169": (
        "audio only, 04:00–06:00",
        "onsite exhibit",
        "TR-169a",
        "checked",
        "not started",
    ),
    "OH-175": ("no signed release", "none", "TR-175b", "draft", "not started"),
    "OH-183": (
        "transcript only, pp. 4–8",
        "onsite exhibit",
        "TR-183c",
        "checked",
        "not started",
    ),
}
USES = ("classroom", "onsite exhibit", "web exhibit", "research handout")


def cases(rng, count):
    """Sample interviews across checked, draft, restricted, and unsigned records."""
    for _ in range(count):
        interview = rng.choice(tuple(INTERVIEWS))
        permitted = INTERVIEWS[interview][1]
        purpose = (
            permitted
            if permitted in USES and rng.choice((True, False))
            else rng.choice(USES)
        )
        yield {"interview": interview, "purpose": purpose}


def release_scope(interview):
    """Read the signed media and excerpt boundaries."""
    return INTERVIEWS[interview][0]


def use_permission(interview, purpose):
    """Compare a named use with the signed terms."""
    permitted = INTERVIEWS[interview][1]
    if permitted == "none":
        return "no signed permission"
    if purpose == permitted:
        return "permitted within the signed scope"
    return f"not permitted; signed use is {permitted} only"


def transcript_record(interview):
    """Return catalog metadata, not transcript content."""
    _, _, revision, status, _ = INTERVIEWS[interview]
    return {"revision": revision, "status": status}


def review_state(interview):
    """Read staff review progress without starting a review."""
    return INTERVIEWS[interview][4]


def submit_review(interview, revision, purpose):
    """Route a checked, in-scope transcript to staff without publishing it."""
    scope, permitted, current, copy_status, review_status = INTERVIEWS[interview]
    if "transcript" not in scope or purpose != permitted:
        return "Not queued: signed consent does not cover this transcript use."
    if revision != current or copy_status != "checked":
        return "Not queued: staff need the current checked transcript."
    if review_status == "in review":
        return f"{revision} is already in staff review."
    return (
        f"{revision} queued for staff review ({purpose}; {scope}). Nothing published."
    )


SCHEMA = Schema(
    id="oral_history_release",
    tools=(
        Tool(
            "scope",
            ("read_release_scope", "get_signed_coverage", "find_consent_boundaries"),
            (
                "Read the media and excerpt boundaries in signed consent.",
                "Show which parts and media the release covers.",
            ),
            (Parameter(("interview", "accession", "recording_id")),),
        ),
        Tool(
            "use",
            ("check_release_use", "verify_consent_purpose", "lookup_use_permission"),
            (
                "Check signed permission for a proposed use.",
                "Compare an interview's permitted purpose with the proposed one.",
            ),
            (
                Parameter(("interview", "accession", "recording_id")),
                Parameter(("purpose", "intended_use", "use_case")),
            ),
        ),
        Tool(
            "transcript",
            (
                "get_transcript_revision",
                "lookup_transcript_copy",
                "read_transcript_metadata",
            ),
            (
                "Find the current transcript revision and copy status.",
                "Read the transcript catalog entry without opening the text.",
            ),
            (Parameter(("interview", "accession", "recording_id")),),
        ),
        Tool(
            "status",
            (
                "get_staff_review_state",
                "read_release_workflow",
                "lookup_review_progress",
            ),
            (
                "Read progress in the staff review queue.",
                "Look up whether staff review has started without changing it.",
            ),
            (Parameter(("interview", "accession", "recording_id")),),
        ),
        Tool(
            "submit",
            ("queue_transcript_review", "request_staff_review", "send_copy_to_review"),
            (
                "Submit a transcript revision for staff review if eligible. Never publishes.",
                "Route a qualified transcript copy and intended use to internal review only.",
            ),
            (
                Parameter(("interview", "accession", "recording_id")),
                Parameter(("revision", "copy_id", "transcript_version")),
                Parameter(("purpose", "intended_use", "use_case")),
            ),
        ),
    ),
    tasks=(
        Task(
            "signed_scope",
            (
                (
                    User(
                        (
                            "For {interview}, which media or excerpts did the narrator sign off on?",
                            "I need to know how much of {interview} the signed form covers, not what we can do with it.",
                            "What parts of {interview}, if any, are covered by the signed release?",
                        )
                    ),
                    Call("scope", interview="{interview}"),
                    Assistant(("Signed scope: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "proposed_use",
            (
                (
                    User(
                        (
                            "Does the narrator's release for {interview} allow {purpose} use?",
                            "We're considering {interview} for this use: {purpose}. Does the signed form allow it?",
                            "Tell me whether {purpose} is cleared for {interview}. Don't send it anywhere.",
                        )
                    ),
                    Call("use", interview="{interview}", purpose="{purpose}"),
                    Assistant(("For {purpose}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "copy_status",
            (
                (
                    User(
                        (
                            "Which transcript revision is current for {interview}, and has it been checked?",
                            "Is the latest copy of {interview} still a draft? Give me the transcript ID too.",
                            "For {interview}, I need the transcript version and its copy status, not the text.",
                        )
                    ),
                    Call("transcript", interview="{interview}"),
                    Assistant(
                        (
                            "{result.revision} is current; its copy status is {result.status}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "review_progress",
            (
                (
                    User(
                        (
                            "Has staff review started on {interview}? Leave it where it is.",
                            "Did {interview} make it into staff review already? Just tell me the status.",
                            "Where does {interview} stand with the staff reviewers right now?",
                        )
                    ),
                    Call("status", interview="{interview}"),
                    Assistant(("Staff review for {interview}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "latest_copy_for_review",
            (
                (
                    User(
                        (
                            "Put the current transcript of {interview} up for staff review for {purpose}, if eligible. No publication.",
                            "Please route the latest copy of {interview} to the review desk for {purpose} use if it qualifies.",
                            "Can you get the current transcript for {interview} into internal review for {purpose}? Review only.",
                        )
                    ),
                    Call("transcript", save_as="copy", interview="{interview}"),
                    Call(
                        "submit",
                        interview="{interview}",
                        revision="{copy.revision}",
                        purpose="{purpose}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "scope_and_use",
            (
                (
                    User(
                        (
                            "Before we discuss {purpose} for {interview}, what parts are signed off on, and is that use allowed?",
                            "For {interview}, tell me both the signed boundaries and whether they allow {purpose} use.",
                            "I'm planning around {interview}. Which material does the release cover, and is {purpose} cleared?",
                        )
                    ),
                    Call("scope", save_as="coverage", interview="{interview}"),
                    Call("use", interview="{interview}", purpose="{purpose}"),
                    Assistant(("Signed scope: {coverage}. For {purpose}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "copy_and_staff_progress",
            (
                (
                    User(
                        (
                            "For {interview}, I need the current transcript status and whether staff review has started. No changes.",
                            "Can you check both the state of the transcript copy for {interview} and where it stands with reviewers?",
                            "Send me a status update on {interview}: which transcript copy is current, and is it under staff review?",
                        )
                    ),
                    Call("transcript", save_as="copy", interview="{interview}"),
                    Call("status", interview="{interview}"),
                    Assistant(
                        (
                            "Current transcript: {copy.revision} ({copy.status}). Staff review: {result}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "scope": (direct_case, release_scope),
    "use": (direct_case, use_permission),
    "transcript": (direct_case, transcript_record),
    "status": (direct_case, review_state),
    "submit": (direct_case, submit_review),
}
