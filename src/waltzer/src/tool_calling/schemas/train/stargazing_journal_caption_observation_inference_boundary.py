"""Keep image facts separate from provisional labels and unsupported claims."""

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


_rng = Random(236791)
_KEYS = iter(_rng.sample(range(0x10000, 0xFFFFF), 2160))
_ROWS = {}
_DRAFTS = {}
_WRITES = {}
_ARCHIVE = {}
for _i in range(720):
    _entry, _draft, _receipt = (f"{next(_KEYS):x}" for _ in range(3))
    _count = _rng.randrange(2, 9)
    _location = _rng.choice(
        (
            "upper left",
            "lower right",
            "near the center",
            "along the top edge",
            "in the lower half",
        )
    )
    _shape = _rng.choice(
        ("a shallow arc", "a loose cluster", "a short line", "a tilted chain")
    )
    _fact = f"{_count} bright marks form {_shape} {_location}."
    _label = _rng.choice(
        (
            "the Pleiades",
            "the Beehive cluster",
            "Orion's Belt",
            "the Hyades",
            "the Little Dipper",
        )
    )
    _hint = f"The marks may be part of {_label}."
    _claim = _rng.choice(
        (
            "The marks will be in the same place tomorrow.",
            "There were no other bright marks outside the frame.",
            "The marks all lie at the same distance from Earth.",
            "The marks first became visible that night.",
            "The marks appeared equally bright the following night.",
        )
    )
    _kind = ("observed", "tentative", "unsupported")[_i % 3]
    _proposal = {"observed": _fact, "tentative": _hint, "unsupported": _claim}[_kind]
    _ROWS[_entry] = (_fact, _hint, _proposal)
    if _kind == "observed":
        _DRAFTS[_entry] = _draft
        _WRITES[_draft] = _receipt
        # The separate archive reader can see a stale transcription.
        _ARCHIVE[_receipt] = (
            f"{_count + 1} bright marks form {_shape} {_location}."
            if _rng.randrange(4) == 0
            else _fact
        )


def _source(entry):
    fact, hint, _ = _ROWS[entry]
    return {
        "image_log": fact,
        "reviewer_guess": hint,
        "coverage": "Single image; nothing beyond the frame or date verified.",
    }


def _assess(entry):
    fact, hint, proposal = _ROWS[entry]
    if proposal == fact:
        return "direct observation", f"Image log: {fact}"
    if proposal == hint:
        return (
            "tentative identification",
            "The reviewer marked this label as a guess, not an image fact.",
        )
    return (
        "unsupported extrapolation",
        "Neither the image log nor the tentative label supports the extra assertion.",
    )


def _classify(entry):
    category, evidence = _assess(entry)
    return {"proposal": _ROWS[entry][2], "category": category, "evidence": evidence}


def _preview(entry):
    result = _classify(entry)
    if result["category"] == "direct observation":
        return {
            "draft": _DRAFTS[entry],
            "caption": result["proposal"],
            "basis": result["evidence"],
        }
    return {
        "basis": f"{result['proposal']} {result['category'].capitalize()}: {result['evidence']}"
    }


def _file(draft):
    return {"receipt": _WRITES[draft]}


def _verify(receipt, expected):
    observed = _ARCHIVE[receipt]
    if expected == observed:
        return {"finding": "Stored caption matches exactly."}
    return {"finding": f"Stored caption differs: {observed}"}


def _cases(rng, count, *, mode="any"):
    pool = tuple(
        entry
        for entry in _ROWS
        if mode == "any" or (entry in _DRAFTS) == (mode == "eligible")
    )
    for entry in rng.sample(pool, count):
        yield {"entry": entry}


def _receipt_cases(rng, count):
    for entry in rng.sample(tuple(_DRAFTS), count):
        yield {"receipt": _WRITES[_DRAFTS[entry]], "caption": _ROWS[entry][0]}


_PREVIEW = User(
    (
        "Preview the proposed line in {entry} as a direct-observation caption, if supported. Don't file it.",
        "Show whether {entry}'s proposed sentence can be captioned as an image fact; preview only.",
        "For {entry}, prepare an unsaved direct-only caption from the proposed sentence if it qualifies.",
    )
)
_FILE = User(
    (
        "File the proposed sentence in {entry} as a separate direct-observation caption only if the image log supports it. Verify the text.",
        "If {entry}'s proposed line is directly documented, archive it unchanged as a caption and read it back.",
        "Save and verify the proposed line for {entry} only if it is an image fact, not a guess or extrapolation.",
    )
)
_ENTRY = Parameter(("entry", "caption_candidate"))
_PREVIEW_CALL = Call("preview", entry="{entry}")
SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("source", _source),
        ("classify", _classify),
        ("preview", _preview),
        ("file", _file),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "stargazing_journal_caption_observation_inference_boundary",
    (
        Tool(
            "source",
            ("read_image_ledger", "get_caption_sources"),
            (
                "Show the image log, guess, and coverage limits.",
                "Read the original notes without reviewing the proposed caption.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "classify",
            ("classify_caption_claim", "assess_observation_boundary"),
            (
                "Classify the proposed sentence and cite its support.",
                "Separate a documented fact, tentative label, or unsupported assertion.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "preview",
            ("preview_direct_caption", "draft_image_fact"),
            (
                "Draft the proposed line only when it records a direct observation.",
                "Preview a direct-only caption, or give the reason to hold it.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "file",
            ("file_direct_caption", "archive_image_fact"),
            (
                "Store an eligible caption separately and return a receipt.",
                "Archive an approved direct-observation draft.",
            ),
            (Parameter(("draft", "caption_draft")),),
        ),
        Tool(
            "verify",
            ("verify_caption_text", "check_caption_receipt"),
            (
                "Check archived wording against an exact expected caption.",
                "Read the stored line and report whether it matches.",
            ),
            (
                Parameter(("receipt", "archived_caption")),
                Parameter(("expected", "expected_text")),
            ),
        ),
    ),
    (
        Task(
            "source_notes",
            (
                (
                    User(
                        (
                            "Show the raw image and reviewer notes for {entry}, including what wasn't covered.",
                            "What did the image log and tentative reviewer note actually say for {entry}?",
                            "Read both source notes for {entry}; don't evaluate or file a caption.",
                        )
                    ),
                    Call("source", entry="{entry}"),
                    Assistant(
                        (
                            "Image: {result.image_log} Tentative: {result.reviewer_guess} {result.coverage}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "classify_proposal",
            (
                (
                    User(
                        (
                            "Classify the proposed sentence in {entry} as direct, tentative, or unsupported and explain why.",
                            "Can I call the proposed wording for {entry} an observation, or only a guess or extrapolation?",
                            "Review {entry}'s proposal against the notes; say what level of claim it makes. No changes.",
                        )
                    ),
                    Call("classify", entry="{entry}"),
                    Assistant(
                        (
                            "Proposed: {result.proposal} Verdict: {result.category}. {result.evidence}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_eligible_caption",
            (
                (
                    _PREVIEW,
                    _PREVIEW_CALL,
                    Assistant(("Unsaved caption: {result.caption} {result.basis}",)),
                ),
            ),
            partial(_cases, mode="eligible"),
        ),
        Task(
            "preview_held_caption",
            (
                (
                    _PREVIEW,
                    _PREVIEW_CALL,
                    Assistant(
                        ("{result.basis} No direct caption was drafted or filed.",)
                    ),
                ),
            ),
            partial(_cases, mode="ineligible"),
        ),
        Task(
            "file_direct_caption",
            (
                (
                    _FILE,
                    Call("preview", entry="{entry}", save_as="preview"),
                    Call("file", draft="{preview.draft}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        expected="{preview.caption}",
                    ),
                    Assistant(("Receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="eligible"),
        ),
        Task(
            "hold_unproven_caption",
            (
                (
                    _FILE,
                    _PREVIEW_CALL,
                    Assistant(("{result.basis} Nothing was filed.",)),
                ),
            ),
            partial(_cases, mode="ineligible"),
        ),
        Task(
            "caption_readback",
            (
                (
                    User(
                        (
                            "Check that {receipt} stores this exact sentence: {caption}",
                            "Read caption receipt {receipt} against the expected line '{caption}' without changing it.",
                            "Does receipt {receipt} match '{caption}' word for word?",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{caption}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _receipt_cases,
        ),
    ),
    offer_all_tools=True,
)
