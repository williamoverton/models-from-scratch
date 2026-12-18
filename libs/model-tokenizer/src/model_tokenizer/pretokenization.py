"""Split ordinary text into lossless chunks for byte-level BPE."""

PRETOKENIZATION = "unicode-word-single-number-whitespace-punctuation-v2"
LEADING_SPACE = "unicode-leading-space-word-single-number-whitespace-punctuation-v1"


def validate_pretokenization(pretokenization: str) -> None:
    if pretokenization not in (PRETOKENIZATION, LEADING_SPACE):
        raise ValueError("Unsupported pretokenization.")


def split_chunks(text: str, *, pretokenization: str = PRETOKENIZATION) -> list[bytes]:
    """Keep every character, splitting each numeric character into its own chunk.

    Numeric characters cannot merge with each other or with letters. Non-ASCII
    characters may still need multiple byte tokens within their own chunk.
    """
    validate_pretokenization(pretokenization)
    leading_space = pretokenization == LEADING_SPACE
    chunks = []
    start = 0
    previous = None
    for position, character in enumerate(text):
        kind = ("number" if character.isnumeric() else
                "word" if character.isalnum() else
                "space" if character.isspace() else "punctuation")
        if previous is not None and (kind != previous or kind == "number"):
            boundary = position
            if leading_space and kind == "word" and text[position - 1] == " ":
                boundary -= 1
            if boundary > start:
                chunks.append(text[start:boundary].encode("utf-8"))
            start = boundary
        previous = kind
    if previous is not None:
        chunks.append(text[start:].encode("utf-8"))
    return chunks
