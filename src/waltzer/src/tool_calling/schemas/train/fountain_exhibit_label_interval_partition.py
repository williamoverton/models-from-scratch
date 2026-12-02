"""Partition archival fountain-label evidence without promoting it to fact."""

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


def _partition(start, stop, rows):
    cuts = sorted(
        {start, stop, *(x for lo, hi, _ in rows for x in (lo, hi) if start < x < stop)}
    )
    spans = []
    for lo, hi in zip(cuts, cuts[1:]):
        readings = tuple(
            sorted(text for left, right, text in rows if left <= lo < right)
        )
        spans.append((lo, hi, readings))
    return tuple(spans)


def _summary(spans):
    parts = []
    for lo, hi, readings in spans:
        distinct = sorted(set(readings))
        if not distinct:
            label = "uncovered"
        elif len(readings) == 1:
            label = f"unique {distinct[0]}"
        elif len(distinct) == 1:
            label = f"equivalent {distinct[0]} ×{len(readings)}"
        else:
            label = f"conflicting {' / '.join(distinct)}"
        parts.append(f"{lo}–{hi}: {label}")
    return "; ".join(parts)


def _fixtures():
    rng = Random(759122)
    outcomes = [False, True] * 240
    rng.shuffle(outcomes)
    for key, agrees in zip(rng.sample(range(1 << 36), len(outcomes)), outcomes):
        start = rng.randrange(1, 90)
        step = rng.randrange(1, 7)
        stop = start + 6 * step
        first, second = rng.choice(
            (
                ((-1, 3), (2, 5)),
                ((1, 5), (2, 4)),
                ((0, 2), (4, 7)),
                ((1, 3), (3, 6)),
                ((0, 6), (0, 6)),
                ((-2, 1), (5, 8)),
            )
        )
        caption, other = rng.sample(
            ("Cascade", "Rill", "Basin", "Jet", "Spout", "Pool"), 2
        )
        rows = [
            (start + a * step, start + b * step, text)
            for (a, b), text in zip(
                (first, second), (caption, rng.choice((caption, other)))
            )
        ]
        # The desk register transcribes a second observation, not the scan result.
        desk_rows = [(max(lo, start), min(hi, stop), text) for lo, hi, text in rows]
        if not agrees:
            lo, hi, text = desk_rows[1]
            options = [(lo, hi, "Unknown text")]
            if hi - lo > 1:
                options.extend(((lo, hi - 1, text), (lo + 1, hi, text)))
            desk_rows[1] = rng.choice(options)
        rng.shuffle(rows)
        proof = f"{rng.getrandbits(45):012x}"
        yield (
            f"{key:09x}",
            (start, stop, tuple(rows), _partition(start, stop, desk_rows), proof),
        )


_PACKETS = dict(_fixtures())


def _raw(packet):
    _, _, rows, _, _ = _PACKETS[packet]
    return {"rows": "; ".join(f"{lo}–{hi} {text}" for lo, hi, text in rows)}


def _spans(packet):
    start, stop, rows, _, proof = _PACKETS[packet]
    return {"spans": _summary(_partition(start, stop, rows)), "desk_ref": proof}


def _desk(packet):
    start, stop, _, observed, proof = _PACKETS[packet]
    return {
        "window": f"[{start},{stop})",
        "desk_ref": proof,
        "spans": _summary(observed),
    }


def _compare(packet, desk_ref):
    start, stop, rows, observed, proof = _PACKETS[packet]
    if desk_ref != proof:
        return {"status": "wrong register"}
    actual = _partition(start, stop, rows)
    return {"status": "agree" if actual == observed else "disagree"}


def _file(packet, desk_ref):
    if _compare(packet, desk_ref)["status"] != "agree":
        return {"status": "not filed"}
    return {"receipt": f"partition/{packet}"}


def _cases(rng, count, *, agrees=None):
    eligible = [
        key
        for key, (lo, hi, rows, desk, _) in _PACKETS.items()
        if agrees is None or (_partition(lo, hi, rows) == desk) == agrees
    ]
    for key in rng.sample(eligible, count):
        yield {"packet": key, "desk_ref": _PACKETS[key][-1]}


_RAW = Call("raw", packet="{packet}")
_SPANS = Call("spans", packet="{packet}", save_as="scan")
_DESK = Call("desk", packet="{packet}")
_AUDIT = User(
    (
        "Partition {packet}'s scan evidence and compare with the linked desk register. File the partition only if they match.",
        "For {packet}, separate unique, overlapping and uncovered spans. Archive it only after the desk register corroborates it.",
        "Check {packet}'s scan partition against its desk register before filing; if they differ, leave it unfiled.",
    )
)


def _audit(agrees):
    compare = Call(
        "compare", packet="{packet}", desk_ref="{scan.desk_ref}", save_as="audit"
    )
    if agrees:
        tail = (
            Call("file", packet="{packet}", desk_ref="{scan.desk_ref}"),
            Assistant(("{scan.spans}. Desk agrees; filed as {result.receipt}.",)),
        )
    else:
        tail = (Assistant(("{scan.spans}. Desk disagrees; nothing filed.",)),)
    return Task(
        "file_match" if agrees else "hold_mismatch",
        ((_AUDIT, _SPANS, compare, *tail),),
        partial(_cases, agrees=agrees),
    )


def _read(id, prompts, call, reply):
    return Task(id, ((User(prompts), call, Assistant((reply,))),), _cases)


_PACKET = Parameter(("packet", "exhibit_packet"))
_REF = Parameter(("desk_ref", "register_ref"))
SCHEMA = Schema(
    "fountain_exhibit_label_interval_partition",
    (
        Tool(
            "raw",
            ("read_label_scans", "open_scan_intervals"),
            (
                "Read original support rows with half-open exhibit days.",
                "List unpartitioned scan ranges and captions.",
            ),
            (_PACKET,),
        ),
        Tool(
            "spans",
            ("partition_label_support", "split_exhibit_spans"),
            (
                "Partition scan coverage, including gaps and equivalent or conflicting overlap.",
                "Split the packet window by scan evidence; return its desk reference.",
            ),
            (_PACKET,),
        ),
        Tool(
            "desk",
            ("read_desk_register", "open_desk_partition"),
            (
                "Read the independently transcribed desk partition.",
                "Look up desk spans and their register reference.",
            ),
            (_PACKET,),
        ),
        Tool(
            "compare",
            ("compare_label_partitions", "audit_scan_partition"),
            (
                "Compare scan and linked desk observations without filing.",
                "Check whether the scan and desk agree on bounds and support.",
            ),
            (_PACKET, _REF),
        ),
        Tool(
            "file",
            ("file_label_partition", "archive_support_spans"),
            (
                "File a partition only when scan and desk agree.",
                "Archive corroborated evidence spans, not historical claims.",
            ),
            (_PACKET, _REF),
        ),
    ),
    (
        _audit(True),
        _audit(False),
        _read(
            "raw_rows",
            (
                "Give me the original scan ranges for {packet}, no grouping.",
                "Transcribe {packet}'s raw caption rows, not the desk version.",
                "What intervals do the scans in {packet} actually list?",
            ),
            _RAW,
            "Scan rows [start,end): {result.rows}.",
        ),
        _read(
            "scan_partition",
            (
                "Split {packet}'s scan window by support; don't file.",
                "What are the gaps and overlaps in {packet}'s scan evidence?",
                "Partition the scan evidence in {packet}; distinguish equivalent from conflicting overlap.",
            ),
            _SPANS,
            "Half-open exhibit days: {scan.spans}.",
        ),
        _read(
            "desk_partition",
            (
                "What does the desk register itself say about {packet}?",
                "Give the independently transcribed spans in {packet}'s desk record.",
                "Read {packet}'s desk partition, not the scan calculation.",
            ),
            _DESK,
            "Desk window {result.window}: {result.spans}.",
        ),
        _read(
            "desk_check",
            (
                "Does {packet}'s scan partition agree with desk register {desk_ref}? Don't file.",
                "Compare the evidence spans in {packet} with {desk_ref}; I only need the verdict.",
                "Validate {packet} against independent desk record {desk_ref}, read-only.",
            ),
            Call("compare", packet="{packet}", desk_ref="{desk_ref}"),
            "Comparison: {result.status}. Nothing filed.",
        ),
        _read(
            "filing_unspecified",
            (
                "Could you file something for {packet}? Start by showing the source scan rows; I haven't picked a claim.",
                "I'll decide what to record for {packet} later. Pull the original scan intervals now.",
                "Before I choose what to archive for {packet}, show the ungrouped caption evidence.",
            ),
            _RAW,
            "Scan rows [start,end): {result.rows}. Nothing filed.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("raw", _raw),
        ("spans", _spans),
        ("desk", _desk),
        ("compare", _compare),
        ("file", _file),
    )
}
