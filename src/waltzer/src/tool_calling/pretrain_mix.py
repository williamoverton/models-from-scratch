"""Schedule the current pretraining mix and interpret saved source cursors."""

from collections import Counter
import re

# Sampler and validation seeds depend on this order; schedule tie breaks depend on MIX_COUNTS order.
SOURCES = ("wikipedia", "qa", "fineweb", "arxiv", "youtube", "primeintellect_math", "swallow_math", "fineweb_edu")
MIX_COUNTS = {
    "wikipedia": 150, "qa": 36, "fineweb": 287, "arxiv": 165, "youtube": 146,
    "primeintellect_math": 5, "swallow_math": 61, "fineweb_edu": 150,
}


def _make_mix() -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Space each source's updates across the cycle by largest scheduling deficit."""
    total = sum(MIX_COUNTS.values())
    used = dict.fromkeys(MIX_COUNTS, 0)
    mix, offsets = [], []
    for step in range(1, total + 1):
        source = max(MIX_COUNTS, key=lambda name: step * MIX_COUNTS[name] - total * used[name])
        mix.append(source)
        offsets.append(used[source])
        used[source] += 1
    return tuple(mix), tuple(offsets)


MIX, _MIX_OFFSETS = _make_mix()


def _cursor(metadata: dict, step: int, sources: set[str]) -> tuple[int, dict[str, int]] | None:
    start, offsets = metadata.get("mix_start_step"), metadata.get("mix_offsets")
    if (type(step) is not int or type(start) is not int or not 0 <= start <= step
            or not isinstance(offsets, dict) or offsets.keys() != sources
            or any(type(count) is not int or count < 0 for count in offsets.values())
            or sum(offsets.values()) > start):
        return None
    # Retired sources can account for an unitemized remainder before the current cycle.
    return start, offsets


def current_cursor(metadata: dict, step: int, manifest_sha256: str) -> tuple[int, dict[str, int]]:
    """Accept only checkpoints already on the exact current schedule and manifest."""
    if metadata.get("manifest_sha256") != manifest_sha256 or metadata.get("mix") != MIX:
        raise ValueError("Cannot resume after changing the prepared bundles or source mix.")
    cursor = _cursor(metadata, step, set(SOURCES))
    if cursor is None:
        raise ValueError("Invalid pretraining mix cursor.")
    return cursor


def source_batch(step: int, mix_start_step: int, offsets: dict[str, int]) -> tuple[str, int]:
    """Return the source and its next batch index, including pre-cutover batches."""
    cycles, slot = divmod(step - mix_start_step, len(MIX))
    source = MIX[slot]
    return source, offsets[source] + cycles * MIX_COUNTS[source] + _MIX_OFFSETS[slot]


def source_updates(metadata: dict, step: int) -> dict[str, int] | None:
    """Recover release totals from any valid explicit saved schedule, not necessarily today's mix."""
    mix = metadata.get("mix")
    if (not isinstance(mix, (tuple, list)) or not mix
            or any(not isinstance(source, str) or re.fullmatch(r"[a-z][a-z0-9_]*", source) is None for source in mix)):
        return None
    counts = Counter(mix)
    cursor = _cursor(metadata, step, set(counts))
    if cursor is None:
        return None
    start, offsets = cursor
    cycles, tail = divmod(step - start, len(mix))
    prefix = Counter(mix[:tail])
    return {source: offsets[source] + cycles * count + prefix[source] for source, count in counts.items()}
