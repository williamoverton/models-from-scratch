"""Reclassify an archived response against dated codebooks without editing it."""

from datetime import date, timedelta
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


START = date(2024, 1, 1)
VERSIONS = ("ochre", "indigo", "umber", "sepia")
# These are coding-period boundaries, not submission-date boundaries.
BOUNDARIES = (0, 120, 245, 440)
EXCERPTS = (
    "I could not read the label.",
    "I waited to enter.",
    "I could not reach the case.",
)
CODES = {
    "ochre": ("ACCESS", "WAIT", "ACCESS"),
    "indigo": ("LABEL", "FLOW", "ACCESS"),
    "umber": ("LABEL", "WAIT", "REACH"),
    "sepia": ("TEXT", "FLOW", "REACH"),
}


def _version(day):
    offset = (date.fromisoformat(day) - START).days
    return VERSIONS[sum(offset >= boundary for boundary in BOUNDARIES[1:])]


def _records():
    rng = Random(680712)
    records = {}
    for token in rng.sample(range(10000, 100000), 2400):
        coding_offset = rng.randrange(110, 540)
        coded = (START + timedelta(days=coding_offset)).isoformat()
        submitted = (
            START + timedelta(days=coding_offset - rng.randrange(1, 110))
        ).isoformat()
        expected = _version(coded)
        other_editions = tuple(version for version in VERSIONS if version != expected)
        archived = rng.choice(
            (
                expected,
                expected,
                expected,
                expected,
                rng.choice(other_editions),
                "missing",
            )
        )
        # The signed receipt is a separate record, not a copy of the archive field.
        receipt = rng.choice(
            (expected, expected, rng.choice(other_editions), "missing")
        )
        topic = rng.randrange(len(EXCERPTS))
        records[f"R{token}"] = (submitted, coded, archived, receipt, topic)
    return records


RECORDS = _records()
IDS = tuple(RECORDS)


def _response(response):
    submitted, coded, archived, _, topic = RECORDS[response]
    return {
        "submitted": submitted,
        "coding_day": coded,
        "archive_version": archived,
        "code": CODES[archived][topic] if archived != "missing" else "unverified",
        "excerpt": EXCERPTS[topic],
    }


def _period(coding_day, as_of):
    return {"source": _version(coding_day), "target": _version(as_of)}


def _rule(version):
    label, waiting, reach = CODES[version]
    return {
        "unreadable label": label,
        "wait to enter": waiting,
        "unreachable case": reach,
    }


def _receipt(response):
    return {"signed_version": RECORDS[response][3]}


def _proposal(response, target, new_code):
    _, coded, archived, receipt, topic = RECORDS[response]
    if (
        archived != _version(coded)
        or archived != receipt
        or new_code != CODES[target][topic]
        or new_code == CODES[archived][topic]
    ):
        return "No proposal: provenance or code change not supported."
    return "Draft only; archive unchanged."


def _cases(rng, count, *, branch=None):
    emitted = 0
    while emitted < count:
        response = rng.choice(IDS)
        _, coded, archived, receipt, topic = RECORDS[response]
        as_of = (START + timedelta(days=rng.randrange(550))).isoformat()
        source, target = _version(coded), _version(as_of)
        new_code = CODES[target][topic]
        outcome = (
            "hold"
            if archived != source or receipt != source
            else "same"
            if CODES[source][topic] == new_code
            else "draft"
        )
        if branch is not None and branch != outcome:
            continue
        audit = (
            "Cannot verify"
            if "missing" in (archived, receipt)
            else "Match"
            if archived == receipt
            else "Mismatch"
        )
        yield {
            "response": response,
            "coding_day": coded,
            "as_of": as_of,
            "version": target,
            "new_code": new_code,
            "audit": audit,
        }
        emitted += 1


RECLASSIFY = User(
    (
        "Review {response} against the codebook active {as_of}. Draft a changed code only if the archive and signed receipt match the coding period.",
        "For {response}, use {as_of} as the target date. Leave the archive alone; propose a change only if both assignment records confirm the source edition.",
        "Does {response} need a new code under the rules active {as_of}? Check its coding period, archive and receipt before drafting; hold if any are unclear.",
    )
)
READ = Call("response", response="{response}", save_as="record")
DATES = Call(
    "period", coding_day="{record.coding_day}", as_of="{as_of}", save_as="periods"
)
RECEIPT = Call("receipt", response="{response}", save_as="receipt")
RULE = Call("rule", version="{periods.target}", save_as="target_rules")


def _review(branch, *steps):
    return Task(
        branch,
        ((RECLASSIFY, READ, DATES, RECEIPT, *steps),),
        partial(_cases, branch=branch),
    )


RESPONSE = Parameter(("response", "response_id"))
VERSION = Parameter(("version", "edition"))
SCHEMA = Schema(
    "museum_feedback_codebook_revision_reclassification",
    (
        Tool(
            "response",
            ("read_feedback_response", "fetch_coded_response"),
            (
                "Read a coded response and its archived metadata.",
                "Fetch the quote, dates and archive assignment.",
            ),
            (RESPONSE,),
        ),
        Tool(
            "period",
            ("resolve_codebook_periods", "lookup_dated_editions"),
            (
                "Find editions for the coding day and target date.",
                "Look up source and target edition by date.",
            ),
            (
                Parameter(("coding_day", "source_day")),
                Parameter(("as_of", "target_day")),
            ),
        ),
        Tool(
            "rule",
            ("read_codebook_rules", "list_edition_codes"),
            (
                "Read classification rules for one edition.",
                "Show which code each issue receives in an edition.",
            ),
            (VERSION,),
        ),
        Tool(
            "receipt",
            ("read_coding_receipt", "fetch_signed_assignment"),
            (
                "Find the signed coding receipt independently of the archive.",
                "Read the original sign-off edition for a response.",
            ),
            (RESPONSE,),
        ),
        Tool(
            "proposal",
            ("draft_reclassification", "preview_code_change"),
            (
                "Draft a replacement code; never edit the archive.",
                "Preview one revised code without applying it.",
            ),
            (
                RESPONSE,
                Parameter(("target", "target_edition")),
                Parameter(("new_code", "replacement")),
            ),
        ),
    ),
    (
        _review(
            "draft",
            RULE,
            Call(
                "proposal",
                response="{response}",
                target="{periods.target}",
                new_code="{new_code}",
            ),
            Assistant(
                (
                    "Proposed {new_code} in {periods.target} instead of {record.code}. {result}",
                )
            ),
        ),
        _review(
            "same",
            RULE,
            Assistant(
                ("{periods.target} still assigns {record.code}; no change drafted.",)
            ),
        ),
        _review(
            "hold",
            Assistant(
                (
                    "Held: archive {record.archive_version}, receipt {receipt.signed_version}; coding day requires {periods.source}. No draft.",
                )
            ),
        ),
        Task(
            "dates",
            (
                (
                    User(
                        (
                            "Which codebooks cover coding on {coding_day} and review as of {as_of}?",
                            "Resolve the source edition for {coding_day} and target for {as_of}; dates only.",
                            "Compare the editions in force on {coding_day} (coding) and {as_of} (target).",
                        )
                    ),
                    Call("period", coding_day="{coding_day}", as_of="{as_of}"),
                    Assistant(("Coding: {result.source}; target: {result.target}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rules",
            (
                (
                    User(
                        (
                            "Show the issue-to-code rules for {version}.",
                            "Which codes does the {version} edition assign?",
                            "Open the {version} codebook's classification table.",
                        )
                    ),
                    Call("rule", version="{version}"),
                    Assistant(
                        (
                            "Unreadable label: {result.unreadable label}; entrance wait: {result.wait to enter}; unreachable case: {result.unreachable case}.",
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
                            "Check the signed receipt first, then compare it to the archive edition for {response}.",
                            "For {response}, start with the sign-off and verify its version against the archived assignment.",
                            "Find the signed version for {response}, then see whether the archive agrees. Don't revise it.",
                        )
                    ),
                    RECEIPT,
                    READ,
                    Assistant(
                        (
                            "{audit}: signed receipt {receipt.signed_version}; archive {record.archive_version}.",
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
    "response": (direct_case, _response),
    "period": (direct_case, _period),
    "rule": (direct_case, _rule),
    "receipt": (direct_case, _receipt),
    "proposal": (direct_case, _proposal),
}
