"""Preview span-level coding without treating negations or reports as evidence."""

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


CUES = {
    "LABEL": ("label glare", "tiny labels"),
    "LIGHT": ("label glare", "dim room"),
    "ROUTE": ("lost my way", "unclear arrows"),
}
RULE = {
    "use": "Whole clauses separated by '; '. Code only direct positive 'I' clauses; skip every 'never' clause and third-party report.",
    **{
        code: f"mentions '{first}' or '{second}'"
        for code, (first, second) in CUES.items()
    },
}
POSITIVE = (
    "I saw label glare",
    "I struggled with tiny labels",
    "I noticed a dim room",
    "I lost my way",
    "I followed unclear arrows",
)
NEGATED = (
    "I never saw label glare",
    "I never lost my way",
    "I never noticed a dim room",
)
HEARSAY = (
    "My friend saw label glare",
    "A visitor mentioned tiny labels",
    "My sister mentioned unclear arrows",
)
NEUTRAL = ("I bought a postcard", "I liked the courtyard", "I stayed for lunch")


def _format(items):
    return " | ".join(f"{code}={span}" for code, span in items)


def _eligible(clause):
    return clause.startswith("I ") and " never " not in clause


def _matching_codes(clause):
    return (code for code, cues in CUES.items() if any(cue in clause for cue in cues))


def _records():
    rng = Random(784321)
    records = {}
    for token in rng.sample(range(10000, 100000), 1800):
        clauses = rng.sample(POSITIVE, rng.choice((0, 1, 2, 2)))
        exclusions = [
            (rng.choice(NEGATED), "negation"),
            (rng.choice(HEARSAY), "reported by someone else"),
        ]
        clauses.extend(span for span, _ in exclusions)
        if rng.randrange(2) == 0:
            clauses.append(rng.choice(NEUTRAL))
        rng.shuffle(clauses)
        evidence = [
            (code, clause)
            for clause in clauses
            if _eligible(clause)
            for code in _matching_codes(clause)
        ]
        # The prior reviewer records its own selections from the source text,
        # sometimes overlooking a cue or accepting a negative or reported one.
        saved = [
            (code, clause)
            for clause in clauses
            if _eligible(clause) or rng.randrange(7) == 0
            for code in _matching_codes(clause)
            if rng.randrange(7) != 0
        ]
        note, reason = rng.choice(exclusions)
        records[f"F{token}"] = (
            "; ".join(clauses),
            _format(evidence),
            _format(saved),
            note,
            reason,
        )
    return records


RECORDS = _records()
IDS = tuple(RECORDS)


def _read(comment):
    return {"text": RECORDS[comment][0]}


def _rules(policy):
    return RULE if policy == "visitor-3" else {"status": "Unknown policy"}


def _preview(comment, evidence):
    expected = RECORDS[comment][1]
    return (
        "Evidence staged in preview only."
        if evidence and evidence == expected
        else "No preview: evidence does not match policy."
    )


def _saved(comment):
    return {"evidence": RECORDS[comment][2] or "none"}


def _notes(comment):
    *_, span, reason = RECORDS[comment]
    return {"span": span, "reason": reason}


def _cases(rng, count, *, coded=None):
    pool = (
        IDS
        if coded is None
        else tuple(key for key in IDS if bool(RECORDS[key][1]) == coded)
    )
    for comment in rng.sample(pool, count):
        _, evidence, saved, _, _ = RECORDS[comment]
        yield {
            "comment": comment,
            "evidence": evidence,
            "expected": evidence or "none",
            "audit": "Matches" if saved == evidence else "Differs",
        }


CLASSIFY = User(
    (
        "Read {comment} and apply visitor-3. Stage only eligible exact CODE=clause pairs in a local preview, in comment order then code order; leave it unclassified if none.",
        "Use visitor-3 on {comment}. Preview exact spans as CODE=clause, ordered by clause then alphabetically by code. Don't stage anything if nothing qualifies.",
        "Which exact clauses in {comment} qualify under visitor-3? If eligible, stage CODE=clause pairs in the preview, clause order then code order. Keep the source unchanged.",
    )
)
READ = Call("read", comment="{comment}", save_as="source")
POLICY = Call("policy", policy="visitor-3", save_as="manual")
COMMENT = Parameter(("comment", "feedback_id"))

SCHEMA = Schema(
    "museum_feedback_multi_code_evidence_spans",
    (
        Tool(
            "read",
            ("read_visitor_comment", "fetch_feedback_verbatim"),
            ("Open the original comment verbatim.", "Read the exact feedback text."),
            (COMMENT,),
        ),
        Tool(
            "policy",
            ("read_span_policy", "lookup_coding_manual"),
            (
                "Read eligible cues and exclusions by policy.",
                "Get span coding and attribution rules for a policy.",
            ),
            (Parameter(("policy", "manual_id")),),
        ),
        Tool(
            "preview",
            ("stage_span_preview", "preview_evidence_codes"),
            (
                "Preview CODE=clause pairs joined by ' | '; no source edits.",
                "Stage exact CODE=clause pairs separated by ' | ' locally.",
            ),
            (COMMENT, Parameter(("evidence", "code_clauses"))),
        ),
        Tool(
            "saved",
            ("read_saved_span_review", "fetch_reviewer_evidence"),
            (
                "Read a prior reviewer's recorded evidence as CODE=clause pairs.",
                "Retrieve saved span decisions for an independent comparison.",
            ),
            (COMMENT,),
        ),
        Tool(
            "notes",
            ("read_span_exclusion_note", "fetch_moderator_flag"),
            (
                "Read the moderator's noted exclusion, not a complete coding.",
                "Find the recorded explanation for one flagged clause.",
            ),
            (COMMENT,),
        ),
    ),
    (
        Task(
            "stage",
            (
                (
                    CLASSIFY,
                    READ,
                    POLICY,
                    Call("preview", comment="{comment}", evidence="{evidence}"),
                    Assistant(("{evidence}. {result}",)),
                ),
            ),
            partial(_cases, coded=True),
        ),
        Task(
            "unclassified",
            (
                (
                    CLASSIFY,
                    READ,
                    POLICY,
                    Assistant(
                        (
                            "Unclassified: the only matching cues are negated or reported by others. Nothing staged.",
                        )
                    ),
                ),
            ),
            partial(_cases, coded=False),
        ),
        Task(
            "source",
            (
                (
                    User(
                        (
                            "Show the verbatim comment {comment}.",
                            "Fetch the original wording of {comment}, without coding it.",
                            "What did the visitor actually write in {comment}?",
                        )
                    ),
                    READ,
                    Assistant(("{source.text}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy",
            (
                (
                    User(
                        (
                            "What are the coding and exclusion rules in visitor-3?",
                            "Open visitor-3; show cue meanings and eligible spans.",
                            "Explain the visitor-3 criteria without reading a particular comment.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "{manual.use} LABEL {manual.LABEL}; LIGHT {manual.LIGHT}; ROUTE {manual.ROUTE}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Open the prior review for {comment}, then check its exact pairs against the original under visitor-3. Don't stage edits.",
                            "Start with saved spans for {comment}. Do they match visitor-3 applied to the actual wording?",
                            "Read the stored coding for {comment} first, then compare with fresh visitor-3 evidence; report only.",
                        )
                    ),
                    Call("saved", comment="{comment}", save_as="saved_review"),
                    READ,
                    POLICY,
                    Assistant(
                        (
                            "{audit}: saved {saved_review.evidence}; visitor-3 evidence {expected}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "exclusion",
            (
                (
                    User(
                        (
                            "What clause did a moderator flag in {comment}, and why?",
                            "Read the saved exclusion note for {comment}, not a fresh coding.",
                            "Which single exclusion was recorded for {comment}?",
                        )
                    ),
                    Call("notes", comment="{comment}"),
                    Assistant(('"{result.span}" — {result.reason}.',)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read": (direct_case, _read),
    "policy": (direct_case, _rules),
    "preview": (direct_case, _preview),
    "saved": (direct_case, _saved),
    "notes": (direct_case, _notes),
}
