from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


WORDS = (
    "clear",
    "draft",
    "review",
    "team",
    "publish",
    "notes",
    "project",
    "update",
    "policy",
    "today",
    "quickly",
    "accurate",
)


def cases(rng, count):
    for _ in range(count):
        words = [rng.choice(WORDS) for _ in range(rng.randrange(2, 13))]
        separators = [rng.choice((" ", "  ", "\n")) for _ in range(len(words) - 1)]
        text = words[0] + "".join(
            separator + word for separator, word in zip(separators, words[1:])
        )
        yield {"text": text}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(text):
    return str(len(text.split()))


def typography_cases(rng, count):
    vocabulary = (
        "galley",
        "caption",
        "serif",
        "heading",
        "column",
        "folio",
        "proof",
        "margin",
    )
    for i in range(count):
        words = rng.choices(vocabulary, k=rng.randint(3, 9))
        separators = [rng.choice((" ", "  ", "\n", "\t")) for _ in words[1:]]
        separators[i % len(separators)] = ("  ", "\n", "\t")[i % 3]
        leading = rng.choice(("", " ", "\t"))
        trailing = rng.choice(("", " ", "  "))
        yield {
            "text": leading
            + words[0]
            + "".join(sep + word for sep, word in zip(separators, words[1:]))
            + trailing
        }


def count_space_characters(text):
    return str(sum(char.isspace() for char in text))


def distinct_words(text):
    return ", ".join(sorted(set(text.split())))


def line_character_lengths(text):
    return ", ".join(str(len(line)) for line in text.split("\n"))


def collapse_spacing(text):
    words = " ".join(text.split())
    if not words:
        return " " if text else ""
    return (
        (" " if text[0].isspace() else "") + words + (" " if text[-1].isspace() else "")
    )


SCHEMA = Schema(
    id="docs_count_words",
    tools=(
        Tool(
            id="docs_count_words",
            names=(
                "count_words",
                "document_word_count",
                "count_text_words",
                "count_whitespace_tokens",
                "calculate_word_count",
                "get_text_word_count",
                "tally_text_words",
                "count_document_tokens",
                "measure_text_word_count",
                "compute_word_total",
            ),
            descriptions=(
                "Count whitespace-separated words in the supplied text.",
                "Return the number of nonempty whitespace-delimited tokens in the input text.",
                "Calculate the word count by splitting text on whitespace.",
                "Count nonempty tokens separated by whitespace in text.",
                "Tally words in the given text using whitespace as the separator.",
                "Compute how many whitespace-delimited words the text contains.",
                "Return a count of the text’s nonempty whitespace-separated tokens.",
                "Measure the number of words in text, treating whitespace as the delimiter.",
                "Find the number of tokens obtained by splitting text on whitespace.",
                "Get the whitespace-based word count for the supplied text.",
            ),
            parameters=(Parameter(names=("text", "content", "document_text")),),
        ),
        Tool(
            id="tally_text_whitespace",
            names=("tally_text_whitespace",),
            descriptions=(
                "Count whitespace characters, including repeated spaces and line breaks.",
            ),
            parameters=(Parameter(("text",)),),
        ),
        Tool(
            id="extract_document_vocabulary",
            names=("extract_document_vocabulary",),
            descriptions=(
                "Return the sorted list of distinct words with repeats omitted.",
            ),
            parameters=(Parameter(("text",)),),
        ),
        Tool(
            id="measure_line_widths",
            names=("measure_line_widths",),
            descriptions=(
                "Return the character length of each line, excluding the line endings.",
            ),
            parameters=(Parameter(("text",)),),
        ),
        Tool(
            id="collapse_repeated_spacing",
            names=("collapse_repeated_spacing",),
            descriptions=(
                "Replace each run of whitespace with one space and return the rewritten text.",
            ),
            parameters=(Parameter(("text",)),),
        ),
    ),
    tasks=(
        Task(
            id="count",
            traces=(
                (
                    User(
                        (
                            "Count the whitespace-separated words in this text, exactly as shown between the markers:\n<text>{text}</text>",
                            "How many words are in the following text? A word is a nonempty whitespace-separated token.\n<text>{text}</text>",
                            "Count nonempty whitespace-separated tokens in the exact text between markers:\n<text>{text}</text>",
                            "How many whitespace-delimited words are in this exact marked text?\n<text>{text}</text>",
                            "Treat each nonempty whitespace-separated token as a word; count the marked text exactly:\n<text>{text}</text>",
                            "Find the word count of the text between these markers, splitting on whitespace:\n<text>{text}</text>",
                            "In the exact text below, count words as nonempty whitespace-separated tokens:\n<text>{text}</text>",
                            "Tally the whitespace-separated words in this marked text without changing it:\n<text>{text}</text>",
                            "How many nonempty tokens result from splitting this exact marked text on whitespace?\n<text>{text}</text>",
                            "Determine the number of words in the marked text, where words are whitespace-separated:\n<text>{text}</text>",
                            "Using whitespace as the word delimiter, count the exact text inside these markers:\n<text>{text}</text>",
                            "Count the nonempty words separated by whitespace in the following exact text:\n<text>{text}</text>",
                        )
                    ),
                    Call("docs_count_words"),
                    Assistant(
                        ("The text contains {result} words.", "Word count: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="whitespace_total",
            traces=(
                (
                    User(
                        (
                            "How many whitespace characters are between these markers? Count spaces, tabs, and line breaks individually, even at the edges.\n<text>{text}</text>",
                            "Count every space, tab and newline inside this marked text; do not collapse adjacent characters.\n<text>{text}</text>",
                        )
                    ),
                    Call("tally_text_whitespace"),
                    Assistant(
                        (
                            "Whitespace characters: {result}.",
                            "There are {result} whitespace characters.",
                        )
                    ),
                ),
            ),
            cases=typography_cases,
        ),
        Task(
            id="vocabulary",
            traces=(
                (
                    User(
                        (
                            "From the marked text, list the different words alphabetically. Treat whitespace as the separator and list each word once.\n<text>{text}</text>",
                            "Build a sorted vocabulary from these whitespace-separated words, omitting any duplicates.\n<text>{text}</text>",
                        )
                    ),
                    Call("extract_document_vocabulary"),
                    Assistant(
                        (
                            "Distinct words: {result}.",
                            "In alphabetical order: {result}.",
                        )
                    ),
                ),
            ),
            cases=typography_cases,
        ),
        Task(
            id="line_widths",
            traces=(
                (
                    User(
                        (
                            "Give the character count for each marked line in order, excluding the line break. Count tabs and spaces as one character each.\n<text>{text}</text>",
                            "For every line inside the markers, report its length in characters, counting whitespace except the newline itself. Return widths in the original order.\n<text>{text}</text>",
                        )
                    ),
                    Call("measure_line_widths"),
                    Assistant(
                        (
                            "Line widths in characters: {result}.",
                            "The lines contain {result} characters, respectively.",
                        )
                    ),
                ),
            ),
            cases=typography_cases,
        ),
        Task(
            id="normalize_spacing",
            traces=(
                (
                    User(
                        (
                            "Replace each run of whitespace in the marked text with one space, even at the edges. Keep all words in order.\n<text>{text}</text>",
                            "Reformat the text between the markers onto one line: change every uninterrupted run of spaces, tabs, or newlines to one ordinary space. Do not trim those spaces.\n<text>{text}</text>",
                        )
                    ),
                    Call("collapse_repeated_spacing"),
                    Assistant(
                        (
                            "Reformatted text: <text>{result}</text>",
                            "With whitespace runs collapsed: <text>{result}</text>",
                        )
                    ),
                ),
            ),
            cases=typography_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_count_words": (prepare, resolve),
    "tally_text_whitespace": (prepare, count_space_characters),
    "extract_document_vocabulary": (prepare, distinct_words),
    "measure_line_widths": (prepare, line_character_lengths),
    "collapse_repeated_spacing": (prepare, collapse_spacing),
}
