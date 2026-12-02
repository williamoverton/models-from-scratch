"""Count covered audio positions without pooling different recordings."""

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


def _fixtures():
    rng = Random(50217)
    rows = {}
    for i in range(720):
        ref, log = (f"{rng.getrandbits(44):011x}" for _ in range(2))
        master, other = rng.sample(
            ("press", "studio", "vault", "serial", "reed", "room"), 2
        )
        start = rng.randrange(0, 65, 5)
        a, b, c = (rng.randrange(4, 21) for _ in range(3))
        edge = rng.choice((start, start + a // 2, start + a, start + a + b))
        clips = [
            (master, start, start + a),
            (master, edge, edge + b),
            (other, start, rng.choice((None, start + c))),
        ]
        if i % 3 != 0:
            tail = rng.randrange(start, max(start + a, edge + b) + 10)
            if i % 3 == 1:
                clips.append(
                    (master, tail, None)
                    if rng.getrandbits(1)
                    else (master, None, tail + c)
                )
            else:
                clips.append((master, tail, tail + c))
        rng.shuffle(clips)
        rows[ref] = (
            master,
            other,
            clips,
            log,
            rng.choice((156, 168, 180)),
            rng.choice(
                ("car console", "bedside player", "library app", "pocket player")
            ),
        )
    return rows


FILES = _fixtures()
LOGS = {row[3]: row[2] for row in FILES.values()}


def _recording(book):
    master, _, _, log, _, _ = FILES[book]
    return {"recording": master, "log": log}


def _clips(log):
    return {
        "minutes": "; ".join(
            f"{tag} {lo if lo is not None else '?'}–{hi if hi is not None else '?'}"
            for tag, lo, hi in LOGS[log]
        )
    }


def _editions(book):
    master, other, _, _, _, _ = FILES[book]
    return {"editions": f"{master} original audio; {other} separate recording"}


def _runtime(book, recording):
    master, _, _, _, duration, _ = FILES[book]
    return {"runtime": f"{duration} min" if recording == master else "not indexed"}


def _export(book):
    _, _, clips, _, _, device = FILES[book]
    return {"exported": f"{len(clips)} rows from {device}"}


def _coverage(clips):
    exact = sorted((lo, hi) for lo, hi in clips if lo is not None and hi is not None)
    summed = sum(hi - lo for lo, hi in exact)
    end = unique = 0
    for lo, hi in exact:
        unique += max(0, hi - max(lo, end))
        end = max(end, hi)
    return summed, unique


def _cases(rng, count):
    for book in rng.sample(tuple(FILES), count):
        master, _, clips, log, _, _ = FILES[book]
        selected = [(lo, hi) for tag, lo, hi in clips if tag == master]
        summed, unique = _coverage(selected)
        if any(lo is None or hi is None for lo, hi in selected):
            summary = (
                f"Closed spans sum to {summed} min and cover {unique} unique min. "
                "Both are lower bounds: an endpoint is missing on this recording."
            )
        else:
            summary = (
                f"Listening spans sum to {summed} min, covering {unique} unique min."
            )
        yield {"book": book, "log": log, "recording": master, "summary": summary}


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


BOOK = Parameter(("book", "listening_log"))
RECORDING = Parameter(("recording", "audio_master"))
SCHEMA = Schema(
    id="audiobook_listening_overlap_unique_duration",
    offer_all_tools=True,
    tools=(
        Tool(
            "recording",
            ("selected_audio_master", "read_current_recording"),
            (
                "Find the recording selected in a book log.",
                "Read the current recording and linked interval log.",
            ),
            (BOOK,),
        ),
        Tool(
            "clips",
            ("recording_play_spans", "read_audio_intervals"),
            (
                "Read all logged position spans with recording IDs (minutes).",
                "Fetch tagged ranges in audio minutes from an interval log.",
            ),
            (Parameter(("log", "interval_log")),),
        ),
        Tool(
            "editions",
            ("book_audio_editions", "list_recording_editions"),
            (
                "List the distinct audio editions attached to a book log.",
                "Read the log's audio edition roster.",
            ),
            (BOOK,),
        ),
        Tool(
            "runtime",
            ("audio_master_duration", "read_recording_runtime"),
            (
                "Read the catalog runtime of an exact recording.",
                "Look up total audio length, not time listened.",
            ),
            (BOOK, RECORDING),
        ),
        Tool(
            "export",
            ("play_export_header", "read_history_export_info"),
            (
                "Read device and row count for a play-history export.",
                "Inspect the source and size of an exported log.",
            ),
            (BOOK,),
        ),
    ),
    tasks=(
        Task(
            "coverage",
            (
                (
                    User(
                        (
                            "For {book}, how many minutes did I listen to on the selected recording, counting replays both in and out?",
                            "In {book}, compare summed listens with distinct audio coverage for the current recording only.",
                            "Give me total logged span and non-overlapping coverage for the audio selected in {book}; don't fill missing endpoints.",
                        )
                    ),
                    Call("recording", save_as="selection", book="{book}"),
                    Call("clips", log="{selection.log}"),
                    Assistant(
                        (
                            "{selection.recording}: {summary} Other recordings aren't included; nothing was edited.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "clips",
            (
                "Show the raw spans in interval log {log}.",
                "Which positions were logged in {log}, and for which recording? Don't combine them.",
                "Read the interval rows and recording tags in {log}.",
            ),
            "Audio-minute ranges: {result.minutes} (? marks an unknown endpoint).",
            log="{log}",
        ),
        _lookup(
            "editions",
            (
                "What audio editions are listed in {book}?",
                "List {book}'s distinct recordings.",
                "Read the edition roster for {book}, not listening totals.",
            ),
            "{result.editions}.",
            book="{book}",
        ),
        _lookup(
            "runtime",
            (
                "How long is the whole {recording} recording in {book}?",
                "Catalog length for {book}, audio {recording}?",
                "Read the runtime of {recording} in {book}, ignoring play history.",
            ),
            "Catalog runtime: {result.runtime}.",
            book="{book}",
            recording="{recording}",
        ),
        _lookup(
            "export",
            (
                "Which device exported {book} and how many rows?",
                "Read the export header for {book}.",
                "For {book}, I only need the source device and row count.",
            ),
            "Export: {result.exported}.",
            book="{book}",
        ),
    ),
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("recording", _recording),
        ("clips", _clips),
        ("editions", _editions),
        ("runtime", _runtime),
        ("export", _export),
    )
}
