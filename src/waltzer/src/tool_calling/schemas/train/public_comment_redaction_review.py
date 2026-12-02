from functools import partial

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


RULES = {
    "RC-4": "Keep position verbatim; omit contact; keep speaker label only with recorded consent.",
    "RC-7": "Keep position verbatim; omit contact and speaker label regardless of consent.",
}


def _policy(rule):
    return {"instructions": RULES[rule]}


def _inventory(source):
    position, speaker, contact = source.split(" | ")
    return {
        "position": position,
        "speaker": "present" if speaker != "-" else "absent",
        "contact": "present" if contact != "-" else "absent",
    }


def _public_text(source, rule, consent):
    position, speaker, _ = source.split(" | ")
    return (
        f"{position} | {speaker}"
        if rule == "RC-4" and consent == "yes" and speaker != "-"
        else position
    )


def _stage(comment, source, rule, consent):
    return {
        "copy": f"{comment}-review",
        "text": _public_text(source, rule, consent),
        "published": False,
    }


def _audit(source, candidate, rule, consent):
    position, speaker, contact = source.split(" | ")
    parts = candidate.split(" | ")
    expected_parts = [position]
    if rule == "RC-4" and consent == "yes" and speaker != "-":
        expected_parts.append(speaker)
    findings = []
    if parts[0] != position:
        findings.append("position changed")
    if contact != "-" and contact in candidate:
        findings.append("contact token retained")
    if len(expected_parts) == 1 and speaker != "-" and speaker in candidate:
        findings.append("speaker label not permitted")
    if len(expected_parts) == 2 and speaker not in parts[1:]:
        findings.append("consented speaker label missing")
    if parts != expected_parts and not findings:
        findings.append("unexpected field or field order")
    return {"finding": "; ".join(findings) or "conforms to the disclosure rule"}


def _compare(source, candidate):
    before = source.split(" | ", 1)[0]
    after = candidate.split(" | ", 1)[0]
    return {
        "position": "unchanged" if before == after else "changed",
        "original": before,
        "candidate": after,
    }


def _cases(rng, count, mode):
    for _ in range(count):
        position = rng.choice(
            (
                "Keep the evening bus",
                "Add a quiet hour at the pool",
                "Extend the tool library loan",
                "Move the seed swap indoors",
                "Keep the south gate open",
            )
        )
        speaker = f"DEMO-SPEAKER-{rng.randrange(10, 99)}"
        contact = f"DEMO-CONTACT-{rng.randrange(100, 999)}"
        if mode == "inventory":
            speaker = rng.choice((speaker, "-"))
            contact = rng.choice((contact, "-"))
        source = f"{position} | {speaker} | {contact}"
        rule = rng.choice(tuple(RULES))
        consent = rng.choice(("yes", "no"))
        candidate = _public_text(source, rule, consent)
        if rng.random() < 0.55:
            candidate = rng.choice(
                (
                    f"{candidate} | {contact}",
                    candidate.replace(position, "No position stated"),
                    position if candidate != position else f"{position} | {speaker}",
                )
            )
        context = "No copy attached."
        if mode == "audit":
            context = f'Review copy: "{candidate}".'
        rule_text = RULES[rule] if mode != "policy" else "Text missing."
        if mode == "policy":
            consent = "not recorded"
        yield {
            "comment": f"PC-{rng.randrange(10000, 99999)}",
            "source": source,
            "candidate": candidate,
            "consent": consent,
            "rule": rule,
            "rule_text": rule_text,
            "context": context,
        }


REVIEW = User(
    (
        'Synthetic comment {comment} (position | speaker | contact): "{source}". {rule}: {rule_text} Consent: {consent}. {context} Audit an attached copy. If absent, stage and audit only with rule text and recorded consent; otherwise look up the rule and say what is missing. Do not publish.',
        'Review {comment}, a synthetic record: "{source}" (position | speaker | contact). {context} {rule}: {rule_text} Consent: {consent}. Verify any copy; otherwise draft and verify if rule text and consent are recorded. If not, retrieve the rule and flag the gap. No publication.',
        'Fictional {comment}: "{source}" (position | speaker | contact). {rule}: {rule_text} Consent: {consent}. {context} Check the attached copy, or stage and check an unpublished one with rule text and recorded consent. Without both, look up the rule and report what is missing.',
    )
)
SOURCE = Parameter(("source", "original_fields"))
CANDIDATE = Parameter(("candidate", "proposed_copy"))
RULE = Parameter(("rule", "disclosure_code"))
CONSENT = Parameter(("consent", "speaker_permission"))

SCHEMA = Schema(
    id="public_comment_redaction_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_disclosure_rule", "lookup_copy_policy"),
            (
                "Read disclosure instructions by rule code.",
                "Look up a rule without changing any copy.",
            ),
            (RULE,),
        ),
        Tool(
            "inventory",
            ("inventory_comment_fields", "scan_source_fields"),
            (
                "List which source fields are present; a dash means absent.",
                "Check speaker and contact presence without applying policy.",
            ),
            (SOURCE,),
        ),
        Tool(
            "stage",
            ("stage_public_comment_copy", "make_redaction_draft"),
            (
                "Stage an unpublished copy using the source, rule and recorded consent.",
                "Draft a review copy under the given rule and consent; never publish.",
            ),
            (Parameter(("comment", "submission_ref")), SOURCE, RULE, CONSENT),
        ),
        Tool(
            "audit",
            ("verify_disclosure_copy", "audit_comment_redaction"),
            (
                "Check a copy against the source, rule and consent.",
                "Verify exact position and permitted fields in a draft. Read-only.",
            ),
            (SOURCE, CANDIDATE, RULE, CONSENT),
        ),
        Tool(
            "compare",
            ("compare_comment_position", "check_position_fidelity"),
            (
                "Compare only the first (position) field; ignore disclosure.",
                "Check exact position wording without certifying redaction.",
            ),
            (SOURCE, CANDIDATE),
        ),
    ),
    tasks=(
        Task(
            "review_a",
            (
                (
                    REVIEW,
                    Call(
                        "audit",
                        source="{source}",
                        candidate="{candidate}",
                        rule="{rule}",
                        consent="{consent}",
                    ),
                    Assistant(("{result.finding}. Copy unchanged and unpublished.",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
        Task(
            "review_b",
            (
                (
                    REVIEW,
                    Call(
                        "stage",
                        save_as="draft",
                        comment="{comment}",
                        source="{source}",
                        rule="{rule}",
                        consent="{consent}",
                    ),
                    Call(
                        "audit",
                        source="{source}",
                        candidate="{draft.text}",
                        rule="{rule}",
                        consent="{consent}",
                    ),
                    Assistant(
                        (
                            "Staged {draft.copy}. Audit: {result.finding}. Not published.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="stage"),
        ),
        Task(
            "review_c",
            (
                (
                    REVIEW,
                    Call("policy", rule="{rule}"),
                    Assistant(
                        (
                            "{rule}: {result.instructions} Consent record missing; no copy staged or published.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="policy"),
        ),
        Task(
            "check_intake",
            (
                (
                    User(
                        (
                            'Inventory the synthetic source fields for {comment}: "{source}" (position | speaker | contact, dash means absent). No derivative yet.',
                            'Does source "{source}" contain speaker and contact entries? They are in the last two slots, and - means absent. No redaction requested.',
                            'For {comment}, report which disclosure fields are populated before review. Source in position | speaker | contact order: "{source}". A dash is empty.',
                        )
                    ),
                    Call("inventory", source="{source}"),
                    Assistant(
                        (
                            "Speaker label: {result.speaker}. Contact field: {result.contact}. No draft created.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="inventory"),
        ),
        Task(
            "position_only",
            (
                (
                    User(
                        (
                            'Did the substantive position change? Original (position | speaker | contact): "{source}". Draft: "{candidate}". Do not certify disclosure.',
                            'Just compare the first field of the original "{source}" and the derivative "{candidate}"; no privacy audit needed.',
                            'For {comment}, check if the wording before the first separator was preserved. Source: "{source}". Candidate: "{candidate}". Review position only.',
                        )
                    ),
                    Call("compare", source="{source}", candidate="{candidate}"),
                    Assistant(
                        (
                            "Position {result.position}: original '{result.original}'; candidate '{result.candidate}'. This does not verify disclosure.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="compare"),
        ),
    ),
)

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "inventory": (direct_case, _inventory),
    "stage": (direct_case, _stage),
    "audit": (direct_case, _audit),
    "compare": (direct_case, _compare),
}
