"""Encode large Waltzer corpora with the Base tokenizer's exact merge order."""

from collections.abc import Callable
from functools import lru_cache
from heapq import heapify, heappop, heappush

from model_tokenizer import Tokenizer


def chunk_encoder(tokenizer: Tokenizer) -> Callable[[bytes], tuple[int, ...]]:
    """Encode repeated byte chunks without scanning every merge rule."""
    ranks = dict(tokenizer.merges)

    def merge_chunk(chunk: bytes) -> tuple[int, ...]:
        if len(chunk) <= 1:
            return tuple(chunk)
        if len(chunk) == 2:
            rank = ranks.get((chunk[0], chunk[1]))
            return tuple(chunk) if rank is None else (rank,)
        queue = [(rank, index) for index, pair in enumerate(zip(chunk, chunk[1:]))
                 if (rank := ranks.get(pair)) is not None]
        if not queue:
            return tuple(chunk)

        # New token IDs are merge ranks: each rule can introduce only pairs with
        # higher ranks. Equal-ranked overlaps merge left-to-right, just as in the
        # tokenizer's full rule scan. Update only the two neighboring pairs.
        heapify(queue)
        size = len(chunk)
        tokens = list(chunk)
        after = list(range(1, size + 1))
        before = list(range(-1, size - 1))
        while queue:
            rank, left = heappop(queue)
            right = after[left]
            if right == size or ranks.get((tokens[left], tokens[right])) != rank:
                continue
            previous, following = before[left], after[right]
            tokens[left] = rank
            after[left] = following
            after[right] = size
            if previous >= 0:
                if (neighbor := ranks.get((tokens[previous], rank))) is not None:
                    heappush(queue, (neighbor, previous))
            if following != size:
                before[following] = left
                if (neighbor := ranks.get((rank, tokens[following]))) is not None:
                    heappush(queue, (neighbor, left))

        result = []
        index = 0
        while index != size:
            result.append(tokens[index])
            index = after[index]
        return tuple(result)

    cached = lru_cache(maxsize=131_072)(merge_chunk)

    def encode(chunk: bytes) -> tuple[int, ...]:
        return cached(chunk) if len(chunk) <= 128 else merge_chunk(chunk)

    return encode
