"""Keep a shared wrapper design separate from score edition and copy attachment."""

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


def _archive():
    rng = Random(43071)
    ids = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0x100000), 6000))
    wrappers, scores, sewing, notes, pairs = {}, {}, {}, {}, []
    for _ in range(1200):
        wrapper, left, right, ticket, note_id = (next(ids) for _ in range(5))
        design = rng.choice(
            ("reed border", "star rosette", "braided frame", "sprig panel")
        )
        badge = rng.choice(("Mallow Press", "Heron & Co.", "Wren Rooms", "Tern House"))
        year = rng.randrange(1842, 1898)
        edition = rng.choice(("first issue", "second impression", "revised setting"))
        first = f"{badge}, {year}, {edition}"
        second = (
            first
            if rng.random() < 0.42
            else f"{badge}, {year + rng.randrange(1, 6)}, {edition}"
        )
        scores[left], scores[right] = first, second
        wrappers[wrapper] = {"face": f"{design}; {badge} stock cover", "ticket": ticket}
        cover_holes = rng.randrange(3, 8)
        score_holes = rng.choice((cover_holes, cover_holes, cover_holes + 1, None))
        thread = rng.choice(
            ("original thread continuous", "later guard", "sewing witness missing")
        )
        sewing[ticket] = {
            "copy": left,
            "attachment": f"{thread}; cover/score holes {cover_holes}/{score_holes or 'unread'}",
        }
        if thread == "original thread continuous" and cover_holes == score_holes:
            sewing[ticket]["note_id"] = note_id
            notes[note_id] = (wrapper, left)
        pairs.append(
            {"wrapper": wrapper, "left": left, "right": right, "ticket": ticket}
        )
    return wrappers, scores, sewing, notes, tuple(pairs)


_WRAPPERS, _SCORES, _SEWING, _NOTES, _PAIRS = _archive()


def _wrapper(wrapper):
    return _WRAPPERS[wrapper]


def _score(copy):
    return {"imprint": _SCORES[copy]}


def _sewing(ticket):
    return _SEWING[ticket]


def _compare(left, right):
    a, b = _SCORES[left], _SCORES[right]
    finding = (
        "Statements match; edition identity unproved"
        if a == b
        else "Statements differ; keep edition records separate"
    )
    return {"left_mark": a, "right_mark": b, "finding": finding}


def _file(note_id):
    wrapper, copy = _NOTES[note_id]
    return {
        "filed": f"Wrapper {wrapper} originally sewn to copy {copy}; copy record only."
    }


def _cases(rng, count, *, eligible=None):
    pool = (
        _PAIRS
        if eligible is None
        else tuple(
            row for row in _PAIRS if ("note_id" in _SEWING[row["ticket"]]) == eligible
        )
    )
    for _ in range(count):
        row = rng.choice(pool)
        yield {**row, "copy": rng.choice((row["left"], row["right"]))}


def _confirmed(rng, count):
    return _cases(rng, count, eligible=True)


def _unconfirmed(rng, count):
    return _cases(rng, count, eligible=False)


_FILE_REQUEST = User(
    (
        "For wrapper {wrapper}, file a copy note only if its original attachment is documented. Leave editions alone.",
        "Check the bindery ticket behind {wrapper}. Record the wrapper on the copy only with proof of original sewing; no edition edits.",
        "Please note {wrapper} on its copy if the records confirm it was sewn there originally. Don't merge or change editions.",
    )
)
_READ_CHAIN = (
    Call("wrapper", save_as="cover", wrapper="{wrapper}"),
    Call("sewing", ticket="{cover.ticket}"),
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("wrapper", _wrapper),
        ("score", _score),
        ("sewing", _sewing),
        ("compare", _compare),
        ("file", _file),
    )
}

SCHEMA = Schema(
    id="sheet_cover_bindery_wrapper_reuse_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "wrapper",
            ("read_wrapper_face", "stock_cover_entry"),
            (
                "Read wrapper design and sewing ticket.",
                "Look up stock cover and bindery reference.",
            ),
            (Parameter(("wrapper", "cover_ref")),),
        ),
        Tool(
            "score",
            ("read_score_imprint", "score_title_leaf"),
            (
                "Read one score copy's title-page imprint.",
                "Look up the score block's printed edition statement.",
            ),
            (Parameter(("copy", "score_ref")),),
        ),
        Tool(
            "sewing",
            ("read_sewing_ticket", "attachment_evidence"),
            (
                "Read a ticket's copy attachment evidence.",
                "Look up sewing or later mounting by ticket.",
            ),
            (Parameter(("ticket", "bindery_ref")),),
        ),
        Tool(
            "compare",
            ("compare_score_imprints", "check_edition_statements"),
            (
                "Compare two independent score imprints, not wrappers.",
                "Check whether two title-page statements match.",
            ),
            (Parameter(("left", "first_copy")), Parameter(("right", "second_copy"))),
        ),
        Tool(
            "file",
            ("file_wrapper_note", "record_cover_attachment"),
            (
                "File a copy-only note using a verified note ID.",
                "Record proven original attachment on the copy.",
            ),
            (Parameter(("note_id", "note_token")),),
        ),
    ),
    tasks=(
        Task(
            "wrapper_design",
            (
                (
                    User(
                        (
                            "What stock cover design is shown on {wrapper}?",
                            "Identify the design and stock mark on wrapper {wrapper}.",
                            "Look at the wrapper face of {wrapper}, not the music pages. What is printed there?",
                        )
                    ),
                    Call("wrapper", wrapper="{wrapper}"),
                    Assistant(("{result.face}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "score_statement",
            (
                (
                    User(
                        (
                            "Read the title-page imprint for score copy {copy}, not the cover.",
                            "What edition statement is printed inside {copy}?",
                            "Give me the score block's own imprint on {copy}.",
                        )
                    ),
                    Call("score", copy="{copy}"),
                    Assistant(("The score reads: {result.imprint}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "attachment_ticket",
            (
                (
                    User(
                        (
                            "What does sewing ticket {ticket} say about attachment?",
                            "Read the bindery evidence on {ticket}; don't file a note.",
                            "Which copy and attachment does ticket {ticket} describe?",
                        )
                    ),
                    Call("sewing", ticket="{ticket}"),
                    Assistant(("Copy {result.copy}: {result.attachment}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_editions",
            (
                (
                    User(
                        (
                            "Ignore the shared stock wrapper. Compare the title-page statements of {left} and {right}.",
                            "Do {left} and {right} have the same score imprint, apart from their shared cover design?",
                            "Check the actual edition statements for {left} versus {right}; don't infer edition identity from the wrapper.",
                        )
                    ),
                    Call("compare", left="{left}", right="{right}"),
                    Assistant(
                        (
                            "{result.left_mark} vs. {result.right_mark}. {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_confirmed",
            (
                (
                    _FILE_REQUEST,
                    *_READ_CHAIN,
                    Call("file", save_as="receipt", note_id="{result.note_id}"),
                    Assistant(("Filed: {receipt.filed}",)),
                ),
            ),
            _confirmed,
        ),
        Task(
            "hold_unconfirmed",
            (
                (
                    _FILE_REQUEST,
                    *_READ_CHAIN,
                    Assistant(
                        (
                            "No note filed. Copy {result.copy}: {result.attachment}. That doesn't establish original attachment.",
                        )
                    ),
                ),
            ),
            _unconfirmed,
        ),
    ),
)
