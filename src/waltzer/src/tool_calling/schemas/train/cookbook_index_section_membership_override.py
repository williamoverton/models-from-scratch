"""Apply explicit cookbook index memberships before inherited page bands."""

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


_BRANCHES = ("override", "inherited", "uncovered", "band_conflict", "override_conflict")


def _fixtures():
    rng = Random(43628)
    states = list(_BRANCHES) * 220
    rng.shuffle(states)
    books = rng.sample(range(1000, 9999), len(states))
    entries = rng.sample(range(1000, 9999), len(states))
    for book, entry, state in zip(books, entries, states):
        page = rng.randint(25, 180)
        first, second, third = rng.sample(
            ("Sides", "Pantry", "Desserts", "Breads", "Soups", "Drinks"), 3
        )
        explicit = (
            (third,)
            if state == "override"
            else (third, second)
            if state == "override_conflict"
            else ()
        )
        left_stop = page - 1 if state == "uncovered" else page + rng.randint(1, 5)
        right_start = page - 1 if state in ("override", "band_conflict") else page + 1
        bands = (
            (page - rng.randint(4, 10), left_stop, first),
            (right_start, page + rng.randint(7, 12), second),
        )
        draft = rng.choice((first, second, third, "unfiled"))
        galley = (
            draft
            if rng.getrandbits(1)
            else rng.choice(
                [tag for tag in (first, second, third, "unfiled") if tag != draft]
            )
        )
        yield f"B{book}", (f"E{entry}", page, explicit, bands, draft, galley)


_BOOKS = dict(_fixtures())


def _entry(book, entry):
    exact, page, explicit, _, _, _ = _BOOKS[book]
    if exact != entry:
        return {"status": "entry not in volume"}
    return {"page": page, "overrides": ", ".join(explicit) or "none"}


def _memberships(bands, page):
    return tuple(
        dict.fromkeys(tag for start, stop, tag in bands if start <= page <= stop)
    )


def _bounds(book, page):
    bands = _BOOKS[book][3]
    hits = _memberships(bands, int(page))
    return {
        "memberships": ", ".join(hits) or "none",
        "bands": "; ".join(f"{start}–{stop} {tag}" for start, stop, tag in bands),
    }


def _draft(book, entry):
    exact, _, _, _, draft, _ = _BOOKS[book]
    return {"category": draft} if entry == exact else {"status": "entry not in volume"}


def _galley(book, entry):
    exact, _, _, _, _, galley = _BOOKS[book]
    return {"category": galley} if entry == exact else {"status": "entry not in volume"}


def _stage(book, entry, category):
    exact, page, explicit, bands, _, _ = _BOOKS[book]
    supported = explicit or _memberships(bands, page)
    if entry != exact or supported != (category,):
        return {"status": "not saved"}
    return {"category": category}


def _cases(rng, count, *, branch=None):
    pool = []
    for book, (entry, page, explicit, bands, draft, galley) in _BOOKS.items():
        hits = _memberships(bands, page)
        if explicit:
            state = "override" if len(explicit) == 1 else "override_conflict"
        else:
            state = {0: "uncovered", 1: "inherited", 2: "band_conflict"}[len(hits)]
        comparison = "match" if draft == galley else "mismatch"
        if branch is None or branch in (state, comparison):
            pool.append(dict(book=book, entry=entry, page=str(page)))
    return rng.sample(pool, count)


BOOK = Parameter(("book", "volume"))
ENTRY = Parameter(("entry", "index_id"))
PAGE = Parameter(("page", "folio"))
CATEGORY = Parameter(("category", "section"))
SCOPE = dict(book="{book}", entry="{entry}")
CARD = Call("entry", save_as="card", **SCOPE)
BOUNDS = Call("bounds", book="{book}", page="{card.page}", save_as="bounds")
GALLEY = Call("galley", save_as="proof", **SCOPE)
DRAFT = Call("draft", save_as="draft", **SCOPE)
APPLY = User(
    (
        "File {entry} in the {book} draft under its explicit override, or its page band if no override exists. Leave it unchanged if none or conflicting.",
        "Update the category of {book}/{entry} only if supported: entry override wins, otherwise use page boundaries. Skip gaps and conflicts.",
        "For {entry} in {book}, save the unique override if present, else the unique inherited category. If unresolved, don't edit.",
    )
)
VERIFY = User(
    (
        "Does the saved draft category for {entry} in {book} match what the galley prints? Don't change either.",
        "Compare the existing draft and typeset memberships of {book}/{entry}; no corrections.",
        "Audit {entry} in {book}: check the draft category against the galley as printed.",
    )
)


def _application(branch):
    steps = (APPLY, CARD)
    if branch == "override":
        return (
            *steps,
            Call("stage", category="{card.overrides}", **SCOPE),
            Assistant(("Saved {result.category} from the explicit override.",)),
        )
    if branch == "override_conflict":
        return (
            *steps,
            Assistant(
                (
                    "Conflicting overrides: {card.overrides}. I left the draft unchanged.",
                )
            ),
        )
    steps += (BOUNDS,)
    if branch == "inherited":
        return (
            *steps,
            Call("stage", category="{bounds.memberships}", **SCOPE),
            Assistant(
                ("Saved {result.category} from the page band for page {card.page}.",)
            ),
        )
    if branch == "uncovered":
        return (
            *steps,
            Assistant(
                ("Page {card.page} falls in no band. I left the entry unchanged.",)
            ),
        )
    return (
        *steps,
        Assistant(
            (
                "Page {card.page} belongs to conflicting bands: {bounds.memberships}. No draft change.",
            )
        ),
    )


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("entry", _entry),
        ("bounds", _bounds),
        ("draft", _draft),
        ("galley", _galley),
        ("stage", _stage),
    )
}
SCHEMA = Schema(
    id="cookbook_index_section_membership_override",
    tools=(
        Tool(
            "entry",
            ("read_index_card", "entry_overrides"),
            (
                "Read an entry's page and explicit category overrides.",
                "Inspect the entry record, not its inherited bands.",
            ),
            (BOOK, ENTRY),
        ),
        Tool(
            "bounds",
            ("check_page_bands", "inherited_sections"),
            (
                "Return inherited categories covering a page.",
                "Read page boundaries, ignoring individual entry overrides.",
            ),
            (BOOK, PAGE),
        ),
        Tool(
            "draft",
            ("read_draft_category", "draft_membership"),
            (
                "Read the saved draft category for an entry.",
                "Inspect the draft's current filing, without recalculating it.",
            ),
            (BOOK, ENTRY),
        ),
        Tool(
            "galley",
            ("read_printed_category", "galley_membership"),
            (
                "Read the category recorded in the typeset galley.",
                "Inspect the printed entry's filing, not the draft.",
            ),
            (BOOK, ENTRY),
        ),
        Tool(
            "stage",
            ("save_draft_category", "file_index_entry"),
            (
                "Save a supported category for an entry.",
                "Stage a category backed by the override or page band.",
            ),
            (BOOK, ENTRY, CATEGORY),
        ),
    ),
    tasks=(
        Task(
            "explicit_only",
            (
                (
                    User(
                        (
                            "What explicit category override is recorded for {entry} in {book}? Don't infer from page bands.",
                            "Read the entry card for {book}/{entry}: page and override labels only.",
                            "Tell me the raw override metadata and page for {entry} in {book}, not its effective category.",
                        )
                    ),
                    CARD,
                    Assistant(
                        ("Page {card.page}; explicit overrides: {card.overrides}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bands_only",
            (
                (
                    User(
                        (
                            "Which inherited categories cover page {page} of {book}? Ignore per-entry rules.",
                            "Read the page bands around {book} page {page} and tell me which apply.",
                            "For {book} at page {page}, show the boundaries and any inherited memberships, without an override lookup.",
                        )
                    ),
                    Call("bounds", book="{book}", page="{page}"),
                    Assistant(
                        ("Memberships: {result.memberships}. Bands: {result.bands}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "galley_only",
            (
                (
                    User(
                        (
                            "Where does the galley actually file {entry} from {book}?",
                            "Read the printed section for {book}/{entry}; don't work out where it should go.",
                            "I only need the typeset category for {entry} in {book}.",
                        )
                    ),
                    GALLEY,
                    Assistant(("The galley records {proof.category}.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"apply_{branch}",
                (_application(branch),),
                partial(_cases, branch=branch),
            )
            for branch in _BRANCHES
        ),
        *(
            Task(
                f"verify_{branch}",
                (
                    (
                        VERIFY,
                        DRAFT,
                        GALLEY,
                        Assistant(
                            (
                                f"Draft: {{draft.category}}. Galley: {{proof.category}}. They {verdict}.",
                            )
                        ),
                    ),
                ),
                partial(_cases, branch=branch),
            )
            for branch, verdict in (("match", "match"), ("mismatch", "differ"))
        ),
    ),
    offer_all_tools=True,
)
