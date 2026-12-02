"""Reconstruct one exercise's documented attempt order, without grading it."""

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


_EXERCISES = (
    "oval entry",
    "underturn",
    "compound curve",
    "ascender loop",
    "exit flick",
    "descender return",
    "thin upstroke",
    "bowl closure",
)
_MEDIA = (
    "lined pad",
    "tracing strip",
    "grid card",
    "newsprint",
    "smooth vellum",
    "guide sheet",
)

_rng = Random(84386)
_refs = iter(f"{n:05x}" for n in _rng.sample(range(0x10000, 0xFFFFF), 6300))
_LOGS, _DRAFTS, _COPIES = {}, {}, {}
for _book, _start, _middle, _end, _unrelated, _draft, _receipt in zip(
    *([_refs] * 7), strict=True
):
    _exercise, _other = _rng.sample(_EXERCISES, 2)
    _media = _rng.choice(_MEDIA)
    _cohort = ("clear", "unassigned", "gap")[len(_LOGS) % 3]
    _previous = _rng.choice(("unrecorded", _start)) if _cohort == "gap" else _middle
    _links = [(_start, "start"), (_middle, _start), (_end, _previous)]
    _rng.shuffle(_links)
    _labels = (_exercise, _other)
    if _rng.choice((True, False)):
        _labels = _labels[::-1]
    _LOGS[_book] = (
        _exercise,
        _other,
        _media,
        _labels,
        _links,
        _unrelated,
        _cohort,
        _draft,
    )
    if _cohort == "clear":
        _order = (_start, _middle, _end)
        _DRAFTS[_draft] = (_receipt, _exercise, _order)
        _stored_exercise = _other if _rng.randrange(9) == 0 else _exercise
        _stored_order = (_start, _end, _middle) if _rng.randrange(7) == 0 else _order
        _COPIES[_receipt] = (_stored_exercise, _stored_order)


def _index(book):
    _, _, media, labels, _, _, _, _ = _LOGS[book]
    return {"entries": f"{media}: {'; '.join(labels)}"}


def _link_text(links):
    return "; ".join(
        f"{attempt} after {previous}"
        if previous != "start"
        else f"{attempt} marked start"
        for attempt, previous in links
    )


def _log(book, exercise):
    target, other, _, _, links, unrelated, cohort, _ = _LOGS[book]
    if exercise == other:
        return {"evidence": f"{unrelated} marked start for {other}."}
    if exercise != target or cohort == "unassigned":
        return {
            "evidence": f"Loose strip: {_link_text(links)}. No signed link to {exercise}; the separate {other} entry is {unrelated}."
        }
    return {
        "evidence": f"{exercise}: {_link_text(links)}. Other exercise: {unrelated} ({other})."
    }


def _order(links):
    chain = []
    previous = "start"
    while len(chain) < len(links):
        candidates = [
            attempt
            for attempt, source in links
            if source == previous and attempt not in chain
        ]
        if len(candidates) != 1:
            return None
        previous = candidates[0]
        chain.append(previous)
    return tuple(chain)


def _preview(book, exercise):
    target, _, _, _, links, _, cohort, draft = _LOGS[book]
    evidence = _log(book, exercise)["evidence"]
    if exercise != target or cohort == "unassigned":
        return {
            "finding": f"{evidence} No order attributable to the requested exercise.",
            "order": "not established",
        }
    order = _order(links)
    if order is None:
        return {
            "finding": f"{evidence} The links do not establish one complete chain.",
            "order": "not established",
        }
    return {"draft": draft, "order": " > ".join(order), "finding": evidence}


def _save(draft):
    return {"receipt": _DRAFTS[draft][0]}


def _verify(receipt, exercise, order):
    actual_exercise, actual_order = _COPIES[receipt]
    text = " > ".join(actual_order)
    if (actual_exercise, text) == (exercise, order):
        return {"finding": f"Verified {exercise}: {order}."}
    return {"finding": f"Mismatch: the stored card says {actual_exercise}: {text}."}


_BOOKS = tuple(_LOGS)
_BY_COHORT = {
    cohort: tuple(book for book, row in _LOGS.items() if row[6] == cohort)
    for cohort in ("clear", "unassigned", "gap")
}


def _cases(rng, count, *, mode="all"):
    population = tuple(_DRAFTS) if mode == "audit" else _BY_COHORT.get(mode, _BOOKS)
    for key in rng.sample(population, count):
        if mode == "audit":
            receipt, exercise, order = _DRAFTS[key]
            yield {"receipt": receipt, "exercise": exercise, "order": " > ".join(order)}
        else:
            yield {"book": key, "exercise": _LOGS[key][0]}


_FILE = User(
    (
        "For {exercise} in {book}, file and verify a sequence card only if the strip belongs to that exercise and every predecessor link is established. No grading.",
        "Save and check the attempt order for {exercise} in {book} if both the exercise link and the full chain are documented. Don't infer improvement.",
        "If {book} establishes a complete order specifically for {exercise}, record and verify the order, not progress. Otherwise leave it unfiled.",
    )
)
_PREVIEW = Call("preview", book="{book}", exercise="{exercise}", save_as="plan")
_HOLD = (_FILE, _PREVIEW, Assistant(("{plan.finding} No sequence card saved.",)))


def _tool(key, names, descriptions, *params):
    return Tool(key, names, descriptions, tuple(Parameter(p) for p in params))


_BOOK = ("book", "practice_log")
_EXERCISE = ("exercise", "drill_label")
_RECEIPT = ("receipt", "sequence_card")
_ORDER = ("order", "expected_chain")
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("index", _index),
        ("log", _log),
        ("preview", _preview),
        ("save", _save),
        ("verify", _verify),
    )
}
SCHEMA = Schema(
    "calligraphy_teaching_practice_attempt_sequence",
    (
        _tool(
            "index",
            ("list_notebook_drills", "read_practice_index"),
            (
                "List exercise labels and practice medium.",
                "Read the notebook inventory without chronology.",
            ),
            _BOOK,
        ),
        _tool(
            "log",
            ("read_attempt_links", "list_predecessor_entries"),
            (
                "Read raw predecessor entries for an exercise.",
                "Retrieve the attempt evidence without reconstructing order.",
            ),
            _BOOK,
            _EXERCISE,
        ),
        _tool(
            "preview",
            ("preview_attempt_sequence", "reconstruct_exercise_chain"),
            (
                "Recover order from exercise linkage and predecessor records.",
                "Preview an exercise-specific sequence without grading or saving.",
            ),
            _BOOK,
            _EXERCISE,
        ),
        _tool(
            "save",
            ("file_attempt_chain", "save_sequence_card"),
            (
                "File an eligible order-only draft.",
                "Save an authorized exercise sequence without changing its source.",
            ),
            ("draft", "chain_preview"),
        ),
        _tool(
            "verify",
            ("verify_sequence_card", "compare_filed_attempts"),
            (
                "Compare the stored exercise and exact attempt order.",
                "Read back the chronology card against expectations.",
            ),
            _RECEIPT,
            _EXERCISE,
            _ORDER,
        ),
    ),
    (
        Task(
            "exercise_index",
            (
                (
                    User(
                        (
                            "Which drills are listed in {book}?",
                            "Show the exercise labels and medium on {book}.",
                            "What's in the inventory of {book}? Don't order the attempts.",
                        )
                    ),
                    Call("index", book="{book}"),
                    Assistant(("{result.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_links",
            (
                (
                    User(
                        (
                            "Show just the predecessor entries for {exercise} in {book}.",
                            "Read the source links on {book} for {exercise}, without assembling a timeline.",
                            "What was actually logged for {exercise} in {book}? I need the raw links, no estimate.",
                        )
                    ),
                    Call("log", book="{book}", exercise="{exercise}"),
                    Assistant(("{result.evidence}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "order_only",
            (
                (
                    User(
                        (
                            "Work out the order for {exercise} in {book} if justified; don't file it.",
                            "Can you reconstruct the attempt sequence for {exercise} from {book}? No grading or saving.",
                            "Preview chronology, not improvement, for {exercise} in {book}.",
                        )
                    ),
                    _PREVIEW,
                    Assistant(
                        (
                            "Documented order: {plan.order}. This isn't an assessment of improvement. Nothing filed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_order",
            (
                (
                    _FILE,
                    _PREVIEW,
                    Call("save", draft="{plan.draft}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        exercise="{exercise}",
                        order="{plan.order}",
                    ),
                    Assistant(
                        (
                            "Card {saved.receipt}: {result.finding} No improvement assessment recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="clear"),
        ),
        Task("withhold_wrong_scope", (_HOLD,), partial(_cases, mode="unassigned")),
        Task("withhold_chain_gap", (_HOLD,), partial(_cases, mode="gap")),
        Task(
            "read_stored_order",
            (
                (
                    User(
                        (
                            "Check {receipt} for {exercise}, with exact order {order}. No changes.",
                            "Does card {receipt} store {exercise}: {order}?",
                            "Compare the filed card {receipt} against {exercise} in order {order}.",
                        )
                    ),
                    Call(
                        "verify",
                        receipt="{receipt}",
                        exercise="{exercise}",
                        order="{order}",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
