"""Partition local capture times by supported, conflicting, or absent offset evidence."""

from datetime import datetime, timedelta, timezone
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


_OFFSETS = ("-08:00", "-05:00", "-03:30", "+01:00", "+05:30", "+09:00")


def _utc(local, offset):
    instant = datetime.fromisoformat(local + offset).astimezone(timezone.utc)
    clock, _, fraction = local[11:].replace(",", ".").partition(".")
    if fraction or instant.microsecond:
        precision = max(len(fraction), len(f"{instant.microsecond:06d}".rstrip("0")))
        value = instant.isoformat(timespec="microseconds").removesuffix("+00:00")
        return f"{value[: 20 + precision]}Z"
    timespec = "seconds" if clock.count(":") == 2 or instant.second else "minutes"
    return instant.isoformat(timespec=timespec).removesuffix("+00:00") + "Z"


def _stamp(value):
    return value.isoformat(timespec="minutes")


def _records():
    rng = Random(65017)
    ids = iter(rng.sample(range(1000, 9999), 4400))
    for _ in range(1100):
        asset, log, camera, foreign = (str(next(ids)) for _ in range(4))
        local = datetime(2025, 1, 1) + timedelta(
            days=rng.randrange(365),
            hours=rng.choice((0, 1, 9, 16, 22, 23)),
            minutes=rng.randrange(60),
        )
        first, second = rng.sample(_OFFSETS, 2)
        mode = rng.choice(
            ("tag", "agreement", "archive", "travel", "conflict", "uncovered")
        )
        tagged = first if mode in ("tag", "agreement", "conflict") else ""
        # The first row ends exactly at capture. The second belongs to another clock.
        edge = _stamp(local - timedelta(minutes=rng.randrange(15, 55)))
        end = _stamp(local + timedelta(minutes=rng.randrange(12, 91)))
        at = _stamp(local)
        rows = [(camera, edge, at, second), (foreign, edge, end, second)]
        if mode in ("agreement", "archive", "travel", "conflict"):
            rows.append((camera, edge, end, second if mode == "conflict" else first))
        if mode == "travel":
            rows.append((camera, at, end, second))
        rng.shuffle(rows)
        index_offset = rng.choice((first, first, second, second, ""))
        indexed = _utc(at, index_offset) if index_offset else "none"
        yield asset, (log, camera, at, tagged, rows, first, indexed)


_ASSETS = dict(_records())
_ARCHIVES = {row[0]: row[4] for row in _ASSETS.values()}


def _tags(asset):
    log, camera, local, offset, *_ = _ASSETS[asset]
    return {
        "local": local,
        "tag_offset": offset or "none",
        "clock": camera,
        "archive": log,
    }


def _archive(archive):
    return {"rows [clock,start,end,offset]": _ARCHIVES[archive]}


def _convert(local, offset):
    return {"utc": _utc(local, offset)}


def _index(asset):
    return {"indexed_utc": _ASSETS[asset][6]}


def _partition(row):
    _, camera, local, tagged, rows, *_ = row
    covered = {
        offset
        for clock, start, end, offset in rows
        if clock == camera and start <= local < end
    }
    if tagged and covered - {tagged}:
        return f"Conflicting evidence: tag {tagged} versus covered archive {', '.join(sorted(covered))}. No UTC assigned."
    if len(covered) > 1:
        return f"Travel transition: covering records disagree ({', '.join(sorted(covered))}). No UTC assigned."
    offset = tagged or next(iter(covered), "")
    if not offset:
        return "No explicit offset or covering record for this clock. No UTC assigned."
    basis = (
        "explicit tag and agreeing archive"
        if tagged and covered
        else "explicit tag"
        if tagged
        else "covered archive"
    )
    return f"{_utc(local, offset)} from {basis} ({offset})."


def _cases(rng, count):
    for asset, row in rng.sample(tuple(_ASSETS.items()), count):
        log, _, local, _, rows, known_offset, indexed = row
        expected = _utc(local, known_offset)
        verdict = (
            f"The index agrees with the worksheet: {expected}."
            if indexed == expected
            else f"The index has {indexed}; the worksheet says {expected}."
            if indexed != "none"
            else f"The index has no UTC value, so it doesn't confirm {expected}."
        )
        offsets = ", ".join(sorted({offset for _, _, _, offset in rows}))
        yield {
            "asset": asset,
            "archive": log,
            "local": local,
            "offset": known_offset,
            "expected": expected,
            "summary": _partition(row),
            "row_count": len(rows),
            "archive_offsets": offsets,
            "verdict": verdict,
        }


def _clock(asset):
    archive, clock, *_ = _ASSETS[asset]
    return {"clock": clock, "archive": archive}


_RULE = "Use the explicit tag or same-clock archive rows covering local time [start,end); disagreeing applicable offsets stay unresolved. Keep the original timestamp."
_TAGS = Call("tags", asset="{asset}", save_as="tags")
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("tags", _tags),
        ("archive", _archive),
        ("convert", _convert),
        ("index", _index),
        ("clock", _clock),
    )
}


SCHEMA = Schema(
    id="personal_media_timezone_evidence_partition",
    offer_all_tools=True,
    tools=(
        Tool(
            "tags",
            ("read_capture_tags", "inspect_clock_tags"),
            (
                "Read original local time, offset tag and clock provenance.",
                "Show the capture tags without interpreting the time.",
            ),
            (Parameter(("asset", "media_id")),),
        ),
        Tool(
            "archive",
            ("read_offset_archive", "inspect_clock_log"),
            (
                "Read clock-specific offset intervals from an archive.",
                "List archive coverage bounds and recorded offsets.",
            ),
            (Parameter(("archive", "log_id")),),
        ),
        Tool(
            "convert",
            ("convert_capture_to_utc", "compute_utc_instant"),
            (
                "Convert a supplied local timestamp and explicit offset to UTC.",
                "Calculate UTC without reading or changing asset metadata.",
            ),
            (Parameter(("local", "local_time")), Parameter(("offset", "utc_offset"))),
        ),
        Tool(
            "index",
            ("read_indexed_utc", "inspect_import_time"),
            (
                "Read the UTC instant from a separate import index.",
                "Look up the UTC observation stored by the indexer.",
            ),
            (Parameter(("asset", "media_id")),),
        ),
        Tool(
            "clock",
            ("lookup_clock_provenance", "find_capture_clock"),
            (
                "Find only the capture clock and archive reference.",
                "Look up provenance without reading timing tags.",
            ),
            (Parameter(("asset", "media_id")),),
        ),
    ),
    tasks=(
        Task(
            "tags",
            (
                (
                    User(
                        (
                            "Read the untouched local timestamp and offset tag on {asset}.",
                            "For {asset}, show original capture fields without converting.",
                            "What local time and literal offset does asset {asset} record?",
                        )
                    ),
                    _TAGS,
                    Assistant(
                        ("Local capture: {tags.local}; offset tag: {tags.tag_offset}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "clock",
            (
                (
                    User(
                        (
                            "Which clock and archive own asset {asset}? Only provenance, no timestamp tags.",
                            "Find the clock key and archive pointer for {asset}, not its date.",
                            "For {asset}, look up clock provenance alone.",
                        )
                    ),
                    Call("clock", asset="{asset}"),
                    Assistant(
                        ("Capture clock {result.clock}; archive {result.archive}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "archive",
            (
                (
                    User(
                        (
                            "How many interval rows does archive {archive} have, and which offsets appear?",
                            "Summarize {archive}'s row count and distinct offsets; don't match an asset.",
                            "For log {archive}, count coverage records and list the offset values present.",
                        )
                    ),
                    Call("archive", archive="{archive}"),
                    Assistant(
                        ("{row_count} rows; distinct offsets: {archive_offsets}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "partition",
            (
                (
                    User(
                        (
                            "Resolve asset {asset} to UTC if its evidence agrees. "
                            + _RULE,
                            "Classify the timezone evidence for {asset} and calculate UTC when justified. "
                            + _RULE,
                            "Does capture {asset} support a UTC instant? " + _RULE,
                        )
                    ),
                    _TAGS,
                    Call("archive", archive="{tags.archive}", save_as="coverage"),
                    Assistant(
                        (
                            "{summary} Original local value {tags.local} stays unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "convert",
            (
                (
                    User(
                        (
                            "Compute UTC for {local} at {offset}; this is a scratch calculation.",
                            "What UTC instant is {local} with explicit offset {offset}?",
                            "Convert local {local}, UTC offset {offset}, to UTC without editing anything.",
                        )
                    ),
                    Call("convert", local="{local}", offset="{offset}"),
                    Assistant(("UTC: {result.utc}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "The worksheet says {expected} for {asset}. Does the separate import index agree?",
                            "Compare indexed UTC for {asset} with my worksheet's {expected}.",
                            "Verify asset {asset} against the import index; the expected UTC instant is {expected}.",
                        )
                    ),
                    Call("index", asset="{asset}"),
                    Assistant(("{verdict}",)),
                ),
            ),
            _cases,
        ),
    ),
)
