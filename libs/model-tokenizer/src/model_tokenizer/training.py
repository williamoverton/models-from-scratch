"""Train byte-level BPE using frequency-weighted unique chunks."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from heapq import heapify, heappop, heappush
from itertools import pairwise

from .pairs import merge_pair
from .pretokenization import PRETOKENIZATION, split_chunks, validate_pretokenization
from .tokenizer import Tokenizer


class _PairIndex:
    """Track counts and containing chunks, numbered in first-seen order."""

    def __init__(self, frequencies: Counter[bytes]):
        self.weights = list(frequencies.values())
        self.chunks = [list(chunk) for chunk in frequencies]
        self.counts = Counter()
        self.locations = defaultdict(set)
        for index, tokens in enumerate(self.chunks):
            for pair in pairwise(tokens):
                self.counts[pair] += self.weights[index]
                self.locations[pair].add(index)
        self.queue = [(-count, min(self.locations[pair]), pair)
                      for pair, count in self.counts.items()]
        heapify(self.queue)

    def best_pair(self) -> tuple[int, int]:
        # Every newly created adjacency contains the fresh token ID. Existing
        # pairs can only lose occurrences, so stale priorities are optimistic.
        # Refresh only the heap head, keeping one entry per pair.
        while True:
            negative, first, pair = self.queue[0]
            count = self.counts[pair]
            if count == -negative:
                # Several equally frequent pairs can start in this chunk.
                # Scan in current token order, not lexicographic heap order.
                return next(p for p in pairwise(self.chunks[first]) if self.counts[p] == count)
            heappop(self.queue)
            if count:
                heappush(self.queue, (-count, min(self.locations[pair]), pair))

    def merge(self, pair: tuple[int, int], new_id: int) -> None:
        affected = self.locations.pop(pair)
        created = set()
        for index in affected:
            old = self.chunks[index]
            merged = merge_pair(old, pair, new_id)
            self.chunks[index] = merged
            weight = self.weights[index]
            # Only pairs containing the new ID can gain occurrences.
            current = Counter(pairwise(merged))
            for neighbor, count in current.items():
                if new_id in neighbor:
                    created.add(neighbor)
                    self.counts[neighbor] += count * weight
                    self.locations[neighbor].add(index)
            for neighbor, count in Counter(pairwise(old)).items():
                if neighbor == pair or count == current[neighbor]:
                    continue
                self.counts[neighbor] -= (count - current[neighbor]) * weight
                if neighbor not in current:
                    self.locations[neighbor].remove(index)
                if not self.counts[neighbor]:
                    del self.counts[neighbor], self.locations[neighbor]
        del self.counts[pair]
        for neighbor in created:
            heappush(self.queue, (-self.counts[neighbor], min(self.locations[neighbor]), neighbor))


def train_tokenizer(
    documents: Iterable[str],
    vocab_size: int,
    control_tokens: Sequence[str] = (),
    *,
    pretokenization: str = PRETOKENIZATION,
) -> Tokenizer:
    """Learn within-chunk merges; the size target includes bytes and controls.

    Documents are ordinary text, not formatted control-token sequences.
    Training stops early if no eligible pairs remain. Ties follow first
    occurrence in the input, so document order affects the learned merges.
    """
    validate_pretokenization(pretokenization)
    controls = validate_control_tokens(control_tokens)
    if type(vocab_size) is not int or vocab_size < 256 + len(controls):
        raise ValueError("vocab_size must include 256 bytes and all control tokens.")
    if isinstance(documents, (str, bytes)):
        raise TypeError("documents must be an iterable of text documents.")

    frequencies = Counter()
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("Each document must be a string.")
        frequencies.update(split_chunks(document, pretokenization=pretokenization))

    index = _PairIndex(frequencies)
    del frequencies
    vocabulary = {i: bytes([i]) for i in range(256)}
    merges = []
    while len(vocabulary) + len(controls) < vocab_size and index.counts:
        pair = index.best_pair()
        new_id = len(vocabulary)
        vocabulary[new_id] = vocabulary[pair[0]] + vocabulary[pair[1]]
        merges.append((pair, new_id))
        index.merge(pair, new_id)

    # Controls follow the actual learned vocabulary, including early stopping.
    control_ids = {text: len(vocabulary) + i for i, text in enumerate(controls)}
    return Tokenizer(vocabulary, merges, control_ids, pretokenization)


def validate_control_tokens(control_tokens: Sequence[str]) -> tuple[str, ...]:
    """Reject ambiguous or duplicate control spellings before training."""
    if isinstance(control_tokens, (str, bytes)):
        raise TypeError("control_tokens must be a sequence of strings.")
    controls = tuple(control_tokens)
    if any(not isinstance(text, str) or not text for text in controls):
        raise ValueError("Control tokens must be non-empty strings.")
    if len(set(controls)) != len(controls):
        raise ValueError("Control-token spellings must be unique.")
    return controls
