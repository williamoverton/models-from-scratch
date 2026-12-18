"""Merge adjacent byte-BPE token pairs."""


def merge_pair(
    tokens: list[int], pair: tuple[int, int], new_token_id: int
) -> list[int]:
    """Replace non-overlapping occurrences of a pair with one new token ID."""
    merged = []
    position = 0
    while position < len(tokens):
        if (
            position + 1 < len(tokens)
            and (tokens[position], tokens[position + 1]) == pair
        ):
            merged.append(new_token_id)
            position += 2  # Both tokens were consumed by this merge.
        else:
            merged.append(tokens[position])
            position += 1
    return merged


