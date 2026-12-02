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


# Each edition index maps chapter ends to neutral story checkpoints, not plot events.
EDITIONS = {
    "The Salt Atlas": {
        "Hardback": (1, 2, 4, 5),
        "Pocket": (2, 3, 4, 5),
        "Large Print": (1, 3, 5),
    },
    "An Acre of Night": {
        "Hardback": (2, 4, 5, 6),
        "Pocket": (1, 2, 3, 4, 6),
        "Large Print": (2, 3, 5, 6),
    },
    "River of Kites": {
        "Hardback": (1, 3, 4, 6),
        "Pocket": (2, 3, 5, 6),
        "Large Print": (1, 2, 4, 5, 6),
    },
    "The Tin Orchard": {
        "Hardback": (2, 3, 5, 6),
        "Pocket": (1, 3, 4, 5, 6),
        "Large Print": (2, 4, 6),
    },
}
PINS = {
    "Lantern Circle": ("The Salt Atlas", 2),
    "Harbor Readers": ("The Salt Atlas", 4),
    "Birch Circle": ("An Acre of Night", 3),
    "Midweek Readers": ("An Acre of Night", 4),
    "Mill Club": ("River of Kites", 3),
    "Sunday Readers": ("River of Kites", 5),
    "Sparrow Circle": ("The Tin Orchard", 2),
    "Map Room Readers": ("The Tin Orchard", 5),
}


def editions(book):
    return ", ".join(EDITIONS[book])


def chapter_scope(book, edition, chapter):
    return {"through": str(EDITIONS[book][edition][int(chapter) - 1])}


def guide(book, through):
    # Questions refer to structure only. Never return future headings or passages.
    emphasis = {
        "The Salt Atlas": "place the narrator describes",
        "An Acre of Night": "image that establishes the mood",
        "River of Kites": "detail that shapes the pace",
        "The Tin Orchard": "word choice that establishes the voice",
    }[book]
    if int(through) == 1:
        return f"In the opening checkpoint, which {emphasis} stood out?"
    return f"Through checkpoint {through}, which {emphasis} stood out? Compare two examples within that range."


def pin(group, book, through):
    if book != PINS[group][0] or not 1 <= int(through) <= max(
        ends[-1] for ends in EDITIONS[book].values()
    ):
        return "Pin not changed."
    return {"saved_through": through}


def read_pin(group):
    book, through = PINS[group]
    return {"book": book, "through": str(through)}


def cases(rng, count, unknown_edition=False):
    for _ in range(count):
        group = rng.choice(tuple(PINS))
        book, posted = PINS[group]
        edition, other = rng.sample(tuple(EDITIONS[book]), 2)
        first, second = EDITIONS[book][edition], EDITIONS[book][other]
        if unknown_edition:
            chapter = rng.choice(
                [
                    index + 1
                    for index, markers in enumerate(zip(*EDITIONS[book].values()))
                    if len(set(markers)) > 1
                ]
            )
        else:
            chapter = rng.randint(1, len(first))
        other_chapter = rng.randint(1, len(second))
        point, other_point = first[chapter - 1], second[other_chapter - 1]
        yield {
            "book": book,
            "group": group,
            "edition": edition,
            "other": other,
            "chapter": str(chapter),
            "other_chapter": str(other_chapter),
            "edition_note": "Edition unknown."
            if unknown_edition
            else f"Edition: {edition}.",
            "shared": str(min(point, other_point)),
            "pin_status": "matches" if posted == point else "does not match",
        }


def unknown_edition_cases(rng, count):
    return cases(rng, count, unknown_edition=True)


SCOPE = Call(
    "scope", save_as="scope", book="{book}", edition="{edition}", chapter="{chapter}"
)
PIN_REQUEST = User(
    (
        "Set {group}'s spoiler limit for {book} to the end of chapter {chapter}. {edition_note}",
        "Please pin the cutoff for {group}: {book}, through chapter {chapter} inclusive. {edition_note}",
        "{group} needs a spoiler boundary for {book} at chapter {chapter}'s end. {edition_note} No plot details.",
    )
)

SCHEMA = Schema(
    id="book_club_spoiler_boundary",
    tools=(
        Tool(
            "editions",
            ("list_book_editions", "edition_index"),
            (
                "List indexed editions of a book.",
                "Get edition labels without chapter content.",
            ),
            (Parameter(("book", "title")),),
        ),
        Tool(
            "scope",
            ("chapter_boundary", "map_chapter_end"),
            (
                "Map an edition's chapter end to a plot-free checkpoint.",
                "Resolve a chapter cutoff in one edition.",
            ),
            (
                Parameter(("book", "title")),
                Parameter(("edition", "printing")),
                Parameter(("chapter", "last_chapter")),
            ),
        ),
        Tool(
            "guide",
            ("bounded_discussion", "spoiler_safe_prompt"),
            (
                "Write a discussion prompt through a checkpoint.",
                "Get a question confined to a story cutoff.",
            ),
            (Parameter(("book", "title")), Parameter(("through", "max_checkpoint"))),
        ),
        Tool(
            "pin",
            ("save_club_cutoff", "pin_spoiler_boundary"),
            (
                "Save a club's inclusive spoiler limit for its current book.",
                "Pin a checkpoint only for the group's named book.",
            ),
            (
                Parameter(("group", "club")),
                Parameter(("book", "title")),
                Parameter(("through", "max_checkpoint")),
            ),
        ),
        Tool(
            "read_pin",
            ("read_club_cutoff", "current_spoiler_pin"),
            (
                "Read the group's current book and pinned limit.",
                "Get the posted checkpoint, without changing it.",
            ),
            (Parameter(("group", "club")),),
        ),
    ),
    tasks=(
        Task(
            "compare_editions",
            (
                (
                    User(
                        (
                            "For {book}, compare {edition} ch. {chapter} and {other} ch. {other_chapter}. Give only checkpoint numbers and the safe shared boundary.",
                            "Readers of {book} finished chapter {chapter} in {edition} and chapter {other_chapter} in {other}. Where can both stop for a spoiler-free discussion? No plot details.",
                            "Compare our inclusive limits for {book}: {edition} chapter {chapter} versus {other} chapter {other_chapter}. What's safe for both? No chapter titles or plot.",
                        )
                    ),
                    SCOPE,
                    Call(
                        "scope",
                        save_as="second",
                        book="{book}",
                        edition="{other}",
                        chapter="{other_chapter}",
                    ),
                    Assistant(
                        (
                            "{edition}: checkpoint {scope.through}; {other}: checkpoint {second.through}. Discuss only through {shared}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "bounded_question",
            (
                (
                    User(
                        (
                            "Give me one book club question for {book}, {edition}, through chapter {chapter} inclusive. No spoilers past that.",
                            "We've finished chapter {chapter} of {book} in {edition}. Find a discussion question tied only to what we've read.",
                            "For {book} ({edition}), suggest one discussion question capped at the end of chapter {chapter}.",
                        )
                    ),
                    SCOPE,
                    Call("guide", book="{book}", through="{scope.through}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "save_known_edition",
            (
                (
                    PIN_REQUEST,
                    SCOPE,
                    Call(
                        "pin", group="{group}", book="{book}", through="{scope.through}"
                    ),
                    Assistant(
                        ("{group}'s cutoff is now checkpoint {result.saved_through}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "edition_unspecified",
            (
                (
                    PIN_REQUEST,
                    Call("editions", book="{book}"),
                    Assistant(
                        (
                            "Which edition did you finish chapter {chapter} in: {result}? I haven't changed the pin.",
                        )
                    ),
                ),
            ),
            unknown_edition_cases,
        ),
        Task(
            "verify_posted_boundary",
            (
                (
                    User(
                        (
                            "Does {group}'s current pin match the end of chapter {chapter} in {edition} for its current book? Don't edit it.",
                            "Check {group}'s posted cutoff against its book's {edition} chapter {chapter} endpoint. Numbers only, no plot.",
                            "Reconcile {group}'s saved spoiler limit with {edition} chapter {chapter} of the book on the pin. Leave it as is.",
                        )
                    ),
                    Call("read_pin", save_as="posted", group="{group}"),
                    Call(
                        "scope",
                        book="{posted.book}",
                        edition="{edition}",
                        chapter="{chapter}",
                    ),
                    Assistant(
                        (
                            "Pinned: {posted.through}. Chapter end: {result.through}. The pin {pin_status}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "editions": (direct_case, editions),
    "scope": (direct_case, chapter_scope),
    "guide": (direct_case, guide),
    "pin": (direct_case, pin),
    "read_pin": (direct_case, read_pin),
}
