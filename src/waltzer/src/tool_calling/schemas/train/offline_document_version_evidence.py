"""Compare local copies without declaring uncorroborated lineage or editing files."""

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


def _pairs():
    rng = Random(6619)
    files = rng.sample(range(1000, 10000), 40)
    histories = iter(rng.sample(range(1000, 10000), len(files)))
    pairs = {}
    for i, file in enumerate(files):
        kind = i % 4
        newer, older = rng.sample(("A", "B"), 2)
        editor, other = rng.sample(("Nora", "Inez", "Celia", "Theo", "Leon"), 2)
        feature = rng.choice(
            ("cost table", "opening paragraph", "meeting decision", "delivery date")
        )
        day = rng.randint(8, 24)
        pairs[f"DV{file}"] = (
            newer,
            feature,
            editor,
            older if kind == 2 else newer,
            editor if kind != 2 else other,
            f"H{next(histories)}",
            older if kind == 1 else newer,
            day,
            "file mtime" if kind == 3 else "edit journal",
            rng.choice(("no signoff", "A signed off", "B signed off")),
        )
    return pairs


PAIRS = _pairs()
HISTORIES = {row[5]: row[6:9] for row in PAIRS.values()}


def _content(pair):
    copy, section, *_ = PAIRS[pair]
    return {"copy": copy, "section": section}


def _authors(pair):
    _, _, _, copy, editor, history, *_ = PAIRS[pair]
    return {"copy": copy, "editor": editor, "history": history}


def _timeline(history):
    copy, day, source = HISTORIES[history]
    return {"later": copy, "date": f"2026-10-{day:02d}", "source": source}


def _signoff(pair):
    return {"approval": PAIRS[pair][-1]}


def _assess(expected_editor, revision_copy, attribution, later):
    if attribution != f"{revision_copy}:{expected_editor}":
        return {"finding": "the named editor is not credited on the revised copy"}
    if not later.startswith("edit journal:"):
        return {"finding": "filesystem mtime cannot establish when the text was edited"}
    if later != f"edit journal:{revision_copy}":
        return {"finding": "the edit journal puts the other copy later"}
    return {"finding": f"copy {revision_copy} is the better-supported working version"}


def _cases(rng, count, corroborated=None):
    pool = tuple(
        pair
        for pair, row in PAIRS.items()
        if corroborated is None
        or (row[0] == row[3] == row[6] and row[8] == "edit journal") == corroborated
    )
    for _ in range(count):
        pair = rng.choice(pool)
        _, section, editor, _, _, history, *_ = PAIRS[pair]
        yield {
            "pair": pair,
            "editor": editor,
            "history_ref": history,
            "section": section,
        }


PAIR = Parameter(("pair", "copy_pair"))
HISTORY = Parameter(("history", "ledger_key"))
CONTENT = Call("content", pair="{pair}", save_as="diff")
AUTHORS = Call("authors", pair="{pair}", save_as="credit")
RECOMMEND = User(
    (
        "For {pair}, prefer the working copy only if it revises the {section}, credits {editor}, and has the later logged edit. Otherwise flag uncertainty. Don't move or replace files.",
        "Which copy in {pair} should I work from? Look for the changed {section}, {editor}'s credit and a later recorded edit on the same copy. If the evidence is weak, say so. Read only.",
        "Review both copies in {pair}. A recommendation needs a revised {section}, attribution to {editor}, and the later edit in the journal. Keep both copies untouched.",
    )
)
EVIDENCE = (
    RECOMMEND,
    CONTENT,
    AUTHORS,
    Call("timeline", history="{credit.history}", save_as="times"),
    Call(
        "assess",
        expected_editor="{editor}",
        revision_copy="{diff.copy}",
        attribution="{credit.copy}:{credit.editor}",
        later="{times.source}:{times.later}",
    ),
)

SCHEMA = Schema(
    id="offline_document_version_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "content",
            ("compare_copy_text", "read_revision_diff"),
            (
                "Locate the revised section and the copy containing it.",
                "Compare A and B for material text changes.",
            ),
            (PAIR,),
        ),
        Tool(
            "authors",
            ("read_editor_credit", "find_attribution"),
            (
                "Read saved editor attribution and its history reference.",
                "Look up copy credit and the linked edit ledger.",
            ),
            (PAIR,),
        ),
        Tool(
            "timeline",
            ("read_edit_times", "lookup_copy_history"),
            (
                "Read copy order, date and timestamp source by history key.",
                "Read the later timestamp and whether it is from an edit journal.",
            ),
            (HISTORY,),
        ),
        Tool(
            "signoff",
            ("read_approval", "check_release_signoff"),
            (
                "Read the separate approval register for the two copies.",
                "Look up which of the copies has formal signoff.",
            ),
            (PAIR,),
        ),
        Tool(
            "assess",
            ("weigh_copy_evidence", "check_version_support"),
            (
                "Cross-check expected editor, revised copy, copy:editor and source:later-copy.",
                "Reconcile target editor and revised copy with copy:editor and source:later-copy evidence.",
            ),
            (
                Parameter(("expected_editor", "target_editor")),
                Parameter(("revision_copy", "changed_copy")),
                Parameter(("attribution", "credited_copy_and_editor")),
                Parameter(("later", "time_source_and_copy")),
            ),
        ),
    ),
    tasks=(
        Task(
            "supported",
            (
                EVIDENCE
                + (
                    Assistant(
                        (
                            "All three checks agree: {result.finding}. Both files are untouched.",
                        )
                    ),
                ),
            ),
            partial(_cases, corroborated=True),
        ),
        Task(
            "uncertain",
            (
                EVIDENCE
                + (
                    Assistant(
                        (
                            "I can't recommend one copy: {result.finding}. Both files are untouched.",
                        )
                    ),
                ),
            ),
            partial(_cases, corroborated=False),
        ),
        Task(
            "content_only",
            (
                (
                    User(
                        (
                            "Which copy in {pair} has the changed text, and where?",
                            "Show the material difference between the copies in {pair}; don't rank them.",
                            "Compare the text in {pair} without using metadata. What part changed?",
                        )
                    ),
                    CONTENT,
                    Assistant(
                        ("Copy {diff.copy} contains the revised {diff.section}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "credit_only",
            (
                (
                    User(
                        (
                            "Whose editor credit is recorded in {pair}, and for which copy?",
                            "Check {pair} for the credited editor. Don't infer who wrote the text.",
                            "Read the saved attribution in {pair}; no version recommendation.",
                        )
                    ),
                    AUTHORS,
                    Assistant(
                        (
                            "Copy {credit.copy} credits {credit.editor}. That's saved metadata, not proof of authorship.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "history_only",
            (
                (
                    User(
                        (
                            "Which copy has the later timestamp in {history_ref}, and what recorded it?",
                            "Check the times in history {history_ref}. Is the later stamp a logged edit or file metadata?",
                            "Read {history_ref} for the later copy's date and source. No need to pick a version.",
                        )
                    ),
                    Call("timeline", history="{history_ref}"),
                    Assistant(
                        ("Copy {result.later}: {result.date} ({result.source}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "approval_only",
            (
                (
                    User(
                        (
                            "Which copy, if any, has formal signoff in {pair}?",
                            "Read the approval register for {pair}; don't use modification dates.",
                            "Check {pair} for approval rather than recommending the latest edit.",
                        )
                    ),
                    Call("signoff", pair="{pair}"),
                    Assistant(("Approval register: {result.approval}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "content": (direct_case, _content),
    "authors": (direct_case, _authors),
    "timeline": (direct_case, _timeline),
    "signoff": (direct_case, _signoff),
    "assess": (direct_case, _assess),
}
