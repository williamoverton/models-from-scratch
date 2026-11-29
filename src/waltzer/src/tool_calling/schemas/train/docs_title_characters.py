import re
import unicodedata

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


TITLES = (
    "Project Atlas",
    "Annual Review",
    "Roadmap 2026",
    "Q&A Guide",
    "Design Notes",
    "Plan B",
    "North-West",
    "Meeting: Phase 2",
)


def cases(rng, count):
    for _ in range(count):
        yield {"title": rng.choice(TITLES)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"title": case["title"]})


def resolve(title):
    return f"{len(title)} characters"


CAPITALIZATION_TITLES = TITLES + (
    "project Atlas",
    "Report on Rivers",
    "Report On Rivers",
    "an Early Start",
    "A Guide to Maps",
)
MINOR_WORDS = {"a", "an", "the", "and", "but", "or", "for", "of", "in", "on", "to"}


def capitalization_cases(rng, count):
    for _ in range(count):
        yield {"title": rng.choice(CAPITALIZATION_TITLES)}


def resolve_make_title_slug(title):
    cleaned = re.sub(r"[^a-z0-9\s-]", "", title.lower())
    return re.sub(r"[-\s]+", "-", cleaned).strip("-")


def resolve_count_title_words(title):
    return str(len(title.split()))


def resolve_count_title_punctuation(title):
    return str(sum(unicodedata.category(char).startswith("P") for char in title))


def resolve_check_title_capitalization(title):
    words = re.findall(r"[A-Za-z]+", title)
    for index, word in enumerate(words):
        if 0 < index < len(words) - 1 and word.lower() in MINOR_WORDS:
            if not word.islower():
                return "not in headline case"
        elif not word[0].isupper():
            return "not in headline case"
    return "in headline case"


SCHEMA = Schema(
    id="docs_title_character_count",
    tools=(
        Tool(
            id="docs_title_character_count",
            names=(
                "count_title_characters",
                "measure_document_title",
                "count_document_title_characters",
                "title_character_count",
                "get_title_length",
                "measure_title_length",
                "count_title_chars",
                "calculate_title_length",
                "character_count_for_title",
                "compute_title_characters",
            ),
            descriptions=(
                "Count characters in the supplied title, including spaces and punctuation.",
                "Return the number of characters in a document title, including spaces and punctuation.",
                "Count characters in a title including spaces and punctuation.",
                "Return the title character count including spaces and punctuation.",
                "Get the number of title characters, including spaces and punctuation.",
                "Measure title length counting spaces and punctuation.",
                "Count all characters in the provided title, including punctuation and spaces.",
                "Calculate title length with spaces and punctuation included.",
                "Return the count of characters in the title including spaces and punctuation.",
                "Compute the supplied title’s character count including spaces and punctuation.",
            ),
            parameters=(Parameter(names=("title", "document_title")),),
        ),
        Tool(
            id="count_title_words",
            names=("count_title_words",),
            descriptions=("Count whitespace-delimited words in a title.",),
            parameters=(Parameter(("title",)),),
        ),
        Tool(
            id="count_title_punctuation",
            names=("count_title_punctuation",),
            descriptions=("Count only punctuation marks in a title.",),
            parameters=(Parameter(("title",)),),
        ),
        Tool(
            id="make_title_slug",
            names=("make_title_slug",),
            descriptions=("Convert the title into a URL slug.",),
            parameters=(Parameter(("title",)),),
        ),
        Tool(
            id="check_title_capitalization",
            names=("check_title_capitalization",),
            descriptions=("Check whether a title follows headline case.",),
            parameters=(Parameter(("title",)),),
        ),
    ),
    tasks=(
        Task(
            id="count",
            traces=(
                (
                    User(
                        (
                            'Count the characters in the title "{title}", including spaces and punctuation.',
                            'How many characters are in "{title}"? Count spaces and punctuation too.',
                            'Measure the character length of "{title}", counting spaces and punctuation.',
                            'How long is the title "{title}" in characters, including punctuation and spaces?',
                            'Give the character count for "{title}"; include spaces and punctuation.',
                            'Count every character in the title "{title}", including its spaces and punctuation.',
                            'What is the length of "{title}" when spaces and punctuation are counted?',
                            'For the title "{title}", calculate the number of characters including punctuation and spaces.',
                            'Please count the characters of "{title}" without excluding spaces or punctuation.',
                            'Find the total character count of the title "{title}", spaces and punctuation included.',
                            'Determine how many characters the title "{title}" contains, counting punctuation and spaces.',
                            'Count all characters, including spaces and punctuation, in this title: "{title}".',
                        )
                    ),
                    Call("docs_title_character_count"),
                    Assistant(("The title has {result}.", "Count: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="slug",
            traces=(
                (
                    User(
                        (
                            'Turn "{title}" into a lowercase URL slug. Drop punctuation other than hyphens, and join words with hyphens.',
                            'I need a URL path segment for "{title}": lowercase it, remove punctuation except hyphens, and use hyphens for spaces.',
                        )
                    ),
                    Call("make_title_slug"),
                    Assistant(("The URL slug is {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="words",
            traces=(
                (
                    User(
                        (
                            'How many whitespace-separated words are in "{title}"?',
                            'Count tokens in "{title}" using only spaces as separators.',
                        )
                    ),
                    Call("count_title_words"),
                    Assistant(("The title has {result} words.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="punctuation",
            traces=(
                (
                    User(
                        (
                            'Count the punctuation marks in "{title}" without counting letters, digits, or spaces.',
                            'How many punctuation marks are there in the title "{title}"?',
                        )
                    ),
                    Call("count_title_punctuation"),
                    Assistant(("Punctuation marks: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="capitalization",
            traces=(
                (
                    User(
                        (
                            'Does "{title}" use headline case? Capitalize the first and last words and lowercase internal articles, conjunctions and short prepositions.',
                            'Check "{title}" against headline capitalization: first and last words start uppercase; minor internal words such as a, on, and to stay lowercase.',
                        )
                    ),
                    Call("check_title_capitalization"),
                    Assistant(("That title is {result}.",)),
                ),
            ),
            cases=capitalization_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_title_character_count": (prepare, resolve),
    "make_title_slug": (prepare, resolve_make_title_slug),
    "count_title_words": (prepare, resolve_count_title_words),
    "count_title_punctuation": (prepare, resolve_count_title_punctuation),
    "check_title_capitalization": (direct_case, resolve_check_title_capitalization),
}
