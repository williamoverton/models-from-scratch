"""Trace sentence-level review decisions through fictional podcast draft revisions."""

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


def _review(chapter):
    return {"review": _CHAPTERS[chapter][0]}


def _draft(chapter):
    return {"draft": _CHAPTERS[chapter][1]}


def _handoff(chapter):
    review, draft, _ = _CHAPTERS[chapter]
    return {"review": review, "draft": draft}


def _compare(review, draft):
    later = (
        dict(row.split("|", 1) for row in draft.split("; ")) if draft != "empty" else {}
    )
    expected, report = {}, []
    for row in review.split("; "):
        sentence, prior, text = row.split("|", 2)
        if sentence not in later:
            expected[sentence], detail = "absent", f"absent (was {prior})"
        elif prior == "pending":
            expected[sentence] = "pending"
            detail = (
                "still pending"
                if later[sentence] == text
                else "revised and still pending"
            )
        elif later[sentence] == text:
            expected[sentence], detail = "accepted", "unchanged and accepted"
        else:
            expected[sentence], detail = (
                "re-review",
                "revised; only the old wording was accepted",
            )
        report.append(f"{sentence}: {detail}")
    return {"expected": _ledger(expected.items()), "report": "; ".join(report)}


def _ledger(rows):
    return " ".join(f"{sentence}={status}" for sentence, status in rows)


def _verify(chapter, expected):
    readback = _CHAPTERS[chapter][2]
    observed = dict(pair.split("=", 1) for pair in readback.split())
    discrepancies = [
        f"{sentence}: desk {actual}, expected {status}"
        for sentence, status in (pair.split("=", 1) for pair in expected.split())
        if (actual := observed.get(sentence, "unrecorded")) != status
    ]
    return {
        "finding": "; ".join(discrepancies)
        if discrepancies
        else "Desk statuses agree for both reviewed sentences."
    }


_WORDING = (
    ("The paper bell opens the scene.", "The paper bell closes the scene."),
    ("The workshop has three tables.", "The workshop has two tables."),
    ("The model uses green glass.", "The model uses blue glass."),
    ("The ribbon goes on the left.", "The ribbon goes on the right."),
    ("The parade starts at dawn.", "The parade starts at noon."),
    ("The stage box is made of cork.", "The stage box is made of pine."),
    ("The first backdrop shows a hill.", "The first backdrop shows a field."),
)
_rng = Random(47195)
_CHAPTERS = {}
for _ref in _rng.sample(range(0x1000, 0x10000), 1000):
    _ids = _rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 3)
    _pairs = _rng.sample(_WORDING, 3)
    _prior = _rng.sample(("accepted", "pending"), 2)
    _review_rows, _draft_rows, _desk_rows = [], [], []
    for _sentence, (_old, _new), _status in zip(_ids, _pairs, _prior):
        _change = _rng.choice(("same", "same", "revise", "remove"))
        _review_rows.append(f"{_sentence}|{_status}|{_old}")
        if _change != "remove":
            _draft_rows.append(f"{_sentence}|{_old if _change == 'same' else _new}")
        # Independently recorded desk snapshots may be current, stale or missing.
        _capture = _rng.choice(("current", "current", "current", "prior", "missing"))
        if _capture != "missing":
            if _capture == "prior" or _change == "same":
                _logged = _status
            elif _change == "remove":
                _logged = "absent"
            else:
                _logged = "re-review" if _status == "accepted" else "pending"
            _desk_rows.append((_sentence, _logged))
    if _rng.choice((True, False)):
        _draft_rows.append(f"{_ids[2]}|{_pairs[2][0]}")
    _rng.shuffle(_draft_rows)
    _rng.shuffle(_desk_rows)
    _CHAPTERS[f"c{_ref:x}"] = (
        "; ".join(_review_rows),
        "; ".join(_draft_rows) or "empty",
        _ledger(_desk_rows),
    )


def _cases(rng, count):
    for chapter in rng.sample(tuple(_CHAPTERS), count):
        yield {"chapter": chapter}


_CHAPTER = Parameter(("chapter", "chapter_ref"))
_HANDOFF = Call("handoff", save_as="handoff", chapter="{chapter}")
_COMPARE = Call(
    "compare", save_as="chain", review="{handoff.review}", draft="{handoff.draft}"
)
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("review", _review),
        ("draft", _draft),
        ("handoff", _handoff),
        ("compare", _compare),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "podcast_chapter_note_revision_acceptance_chain",
    (
        Tool(
            "review",
            ("read_sentence_review", "get_review_log"),
            (
                "Read earlier decisions with sentence keys and wording.",
                "Get the accepted and pending notes from the prior review.",
            ),
            (_CHAPTER,),
        ),
        Tool(
            "draft",
            ("read_later_notes", "get_draft_sentences"),
            (
                "Read later notes in their draft order.",
                "Get sentence keys and current wording from the later draft.",
            ),
            (_CHAPTER,),
        ),
        Tool(
            "handoff",
            ("read_review_handoff", "get_revision_inputs"),
            (
                "Get prior decisions and later sentences together.",
                "Read the review and the later draft side by side.",
            ),
            (_CHAPTER,),
        ),
        Tool(
            "compare",
            ("compare_acceptance", "trace_note_review"),
            (
                "Compare exact review and draft rows by sentence key.",
                "Trace which reviewed sentences keep their status in a later draft.",
            ),
            (Parameter(("review", "prior_rows")), Parameter(("draft", "later_rows"))),
        ),
        Tool(
            "verify",
            ("verify_desk_status", "audit_recorded_decisions"),
            (
                "Check desk readback against expected statuses by key.",
                "Compare the separate desk ledger with expected review carryover.",
            ),
            (_CHAPTER, Parameter(("expected", "expected_statuses"))),
        ),
    ),
    (
        Task(
            "earlier_decisions",
            (
                (
                    User(
                        (
                            "Show the decisions from the earlier sentence review of {chapter}.",
                            "Which wordings had been accepted or were still pending for {chapter}? Use the prior review only.",
                            "Pull the keyed review entries for {chapter}, not the later draft.",
                        )
                    ),
                    Call("review", chapter="{chapter}"),
                    Assistant(
                        ("Prior review (key | status | wording): {result.review}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "later_draft",
            (
                (
                    User(
                        (
                            "Show the later chapter notes for {chapter} in draft order.",
                            "Pull current sentences and their keys for {chapter}, without status labels.",
                            "Read back the exact later-draft wording for {chapter} only.",
                        )
                    ),
                    Call("draft", chapter="{chapter}"),
                    Assistant(("Later draft (key | wording): {result.draft}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "handoff_sources",
            (
                (
                    User(
                        (
                            "For {chapter}, give me the prior review and later draft side by side, without evaluating them.",
                            "Show both passes for {chapter}, quoting the records as they are.",
                            "Fetch the two source records for {chapter}; I'll compare decisions myself.",
                        )
                    ),
                    _HANDOFF,
                    Assistant(("Review: {handoff.review}. Draft: {handoff.draft}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "trace_acceptance",
            (
                (
                    User(
                        (
                            "Which old sentence decisions still apply to the later draft of {chapter}? Match by key and don't change any status.",
                            "Trace acceptance in {chapter} across the revision. Keep pending text pending and don't treat position as identity.",
                            "For {chapter}, distinguish retained, revised, and removed reviewed sentences. Don't approve new wording.",
                        )
                    ),
                    _HANDOFF,
                    _COMPARE,
                    Assistant(("{chain.report}. No decisions changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_carryover",
            (
                (
                    User(
                        (
                            "Audit the desk's recorded carryover for {chapter} against the old review and the later draft. Report any mismatch, no edit.",
                            "Check whether the desk ledger for {chapter} agrees with the review chain by sentence key, even if text moved.",
                            "Calculate which statuses the revision of {chapter} warrants, then compare them to what the desk actually recorded.",
                        )
                    ),
                    _HANDOFF,
                    _COMPARE,
                    Call("verify", chapter="{chapter}", expected="{chain.expected}"),
                    Assistant(("{chain.report}. Desk check: {result.finding}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
