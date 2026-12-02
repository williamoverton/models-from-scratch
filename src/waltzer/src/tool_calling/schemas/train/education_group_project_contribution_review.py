from hashlib import blake2s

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


STUDENTS = ("Ada", "Bela", "Chen", "Davi", "Eli", "Farah", "Gia", "Hugo")
WORK = (
    "results figure",
    "methods notes",
    "interview summary",
    "cost table",
    "demo script",
)


def _number(work):
    return int(work[2:])


def _people(work):
    author_seed, editor_seed = blake2s(
        work.encode(), person=b"students", digest_size=2
    ).digest()
    author = author_seed % len(STUDENTS)
    editor = (author + 1 + editor_seed % (len(STUDENTS) - 1)) % len(STUDENTS)
    return STUDENTS[author], STUDENTS[editor]


def _artifact(work):
    original, editor = _people(work)
    component_seed, history_seed = blake2s(
        work.encode(), person=b"history", digest_size=2
    ).digest()
    component = WORK[component_seed % len(WORK)]
    if history_seed % 4 == 0:
        return {
            "component": component,
            "history": f"Uploaded by {editor} as a flattened export; original author not recorded.",
        }
    return {
        "component": component,
        "author": original,
        "history": f"{original} created the substantive draft; {editor} made formatting edits.",
    }


def _claims(work):
    original, editor = _people(work)
    claim_kind = blake2s(work.encode(), person=b"claims", digest_size=1).digest()[0] % 4
    if claim_kind == 1:
        return {
            "reported_owner": editor,
            "summary": f"{editor} claims primary authorship; {original} reports reviewing only.",
        }
    if claim_kind == 2:
        return {
            "competing_claims": True,
            "summary": f"Both {original} and {editor} claim primary authorship.",
        }
    return {
        "reported_owner": original,
        "summary": f"Peer notes credit {original} for the draft and {editor} for presentation.",
    }


def _weighting(work):
    component = _artifact(work)["component"]
    return f"For the {component}, weigh substantive revision history over formatting or upload metadata; corroborate with peer accounts. Unresolved claims go to the instructor."


def _assess(work):
    artifact = _artifact(work)
    claims = _claims(work)
    if "author" not in artifact:
        finding = "The export has no original revision history; peer notes alone do not establish authorship."
    elif claims.get("competing_claims"):
        finding = f"History favors {artifact['author']}, but both students claim primary authorship."
    elif artifact["author"] != claims["reported_owner"]:
        finding = f"History favors {artifact['author']}, but the peer account names {claims['reported_owner']}."
    else:
        return {
            "finding": f"Substantive revisions and the peer account both support {artifact['author']} as primary author; formatting is separate."
        }
    return {"finding": finding, "packet": f"RV-{_number(work) * 9 + 17}"}


def _queue(packet):
    work = f"W-{(int(packet[3:]) - 17) // 9}"
    if _assess(work).get("packet") != packet:
        return "No unresolved evidence packet was found."
    return f"Sent evidence packet {packet} for {work} to the instructor. No grade or attribution was changed."


def _sample(rng, count, unresolved=None):
    for _ in range(count):
        while True:
            work = f"W-{rng.randrange(1000, 10000)}"
            if unresolved is None or ("packet" in _assess(work)) == unresolved:
                yield {"work": work}
                break


def _cases(rng, count):
    return _sample(rng, count)


def _review_cases(rng, count):
    return _sample(rng, count, unresolved=True)


def _supported_cases(rng, count):
    return _sample(rng, count, unresolved=False)


WORK_REF = Parameter(("work", "component_ref"))
ASSESS = Call("assess", save_as="assessment", work="{work}")
REVIEW_IF_UNRESOLVED = User(
    (
        "Check the claims on {work} against the revision record. Send it to the instructor only if ownership is unresolved.",
        "For {work}, weigh substantive edits against peer reports. Refer it for human review if the evidence conflicts or is too thin.",
        "Review authorship of {work}. If the history and peer accounts can't support one primary author, queue the evidence for the instructor.",
    )
)

SCHEMA = Schema(
    id="education_group_project_contribution_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "artifact",
            ("read_component_history", "trace_revision_authors"),
            (
                "Show substantive revisions and formatting edits for a component.",
                "Read version history; an upload alone is not proof of authorship.",
            ),
            (WORK_REF,),
        ),
        Tool(
            "claims",
            ("read_peer_accounts", "lookup_ownership_claims"),
            (
                "Read students' own contribution and ownership accounts.",
                "Show what peers reported without evaluating their claims.",
            ),
            (WORK_REF,),
        ),
        Tool(
            "weighting",
            ("read_attribution_rubric", "lookup_review_criteria"),
            (
                "Read how the rubric weighs attribution evidence for a component.",
                "Show evidence weighting rules without judging any student.",
            ),
            (WORK_REF,),
        ),
        Tool(
            "assess",
            ("weigh_contribution_evidence", "compare_authorship_sources"),
            (
                "Compare revisions and peer accounts; produce a packet if unresolved.",
                "Assess primary ownership from independent records without grading.",
            ),
            (WORK_REF,),
        ),
        Tool(
            "queue",
            ("refer_evidence_to_instructor", "queue_human_attribution_review"),
            (
                "Send an unresolved evidence packet to the instructor.",
                "Refer an evidence packet for human review; do not change grades.",
            ),
            (Parameter(("packet", "evidence_ref")),),
        ),
    ),
    tasks=(
        Task(
            "edit_history",
            (
                (
                    User(
                        (
                            "What does the version history for {work} say about who made the substantive edits?",
                            "Read the revision log for {work}, not the students' self-reports.",
                            "Trace draft and formatting edits in {work} without drawing an ownership conclusion.",
                        )
                    ),
                    Call("artifact", work="{work}"),
                    Assistant(("{result.component}: {result.history}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "peer_claims",
            (
                (
                    User(
                        (
                            "What did the group members claim about {work}? Don't decide who gets credit.",
                            "Pull just the student contribution accounts for {work}.",
                            "Who is claiming primary ownership of {work} in the peer notes?",
                        )
                    ),
                    Call("claims", work="{work}"),
                    Assistant(("{result.summary}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rubric",
            (
                (
                    User(
                        (
                            "What's the evidence policy for attributing {work}? I don't need an assessment yet.",
                            "How does the rubric tell us to weigh uploads and actual edits for {work}?",
                            "Give me the ownership review criteria for {work}, not an ownership decision.",
                        )
                    ),
                    Call("weighting", work="{work}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "assessment_only",
            (
                (
                    User(
                        (
                            "Weigh the peer claims against the revision history for {work}, but don't refer it.",
                            "Does the actual work in {work} support the claimed owner? Keep this read-only.",
                            "Assess authorship for {work} across both records; I just want a finding.",
                        )
                    ),
                    ASSESS,
                    Assistant(("{assessment.finding} Nothing was referred.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "resolve_a",
            (
                (
                    REVIEW_IF_UNRESOLVED,
                    ASSESS,
                    Call("queue", packet="{assessment.packet}"),
                    Assistant(("{assessment.finding} {result}",)),
                ),
            ),
            _review_cases,
        ),
        Task(
            "resolve_b",
            (
                (
                    REVIEW_IF_UNRESOLVED,
                    ASSESS,
                    Assistant(("{assessment.finding} I did not refer it.",)),
                ),
            ),
            _supported_cases,
        ),
        Task(
            "clarify_request",
            (
                (
                    User(
                        (
                            "I'm concerned about group credit on {work}. Start with what the students said; I haven't decided what to do.",
                            "Something may be off with {work}. Can we start with the peer reports? I haven't decided whether to involve the instructor.",
                            "Can you look at the ownership claims for {work}? I'm not sure I want to escalate it.",
                        )
                    ),
                    Call("claims", work="{work}"),
                    Assistant(
                        (
                            "{result.summary} These are claims, not verified attribution. Nothing was referred. Would you like me to compare them with the revision history?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "artifact": (direct_case, _artifact),
    "claims": (direct_case, _claims),
    "weighting": (direct_case, _weighting),
    "assess": (direct_case, _assess),
    "queue": (direct_case, _queue),
}
