"""Separate edition, excerpt, and performance evidence for a refrain occurrence."""

from functools import partial
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _fixtures():
    rng = Random(478239)
    ids = [rng.sample(range(1000, 9999), 900) for _ in range(4)]
    for i, (packet, excerpt, recording, log) in enumerate(zip(*ids)):
        rows = {}
        for j, occurrence in enumerate(rng.sample(("R1", "R2", "R3", "R4", "R5"), 2)):
            mode = (i + j) % 4
            printed = rng.choice(("present", "omitted"))
            extract = "outside" if mode == 2 else rng.choice(("present", "omitted"))
            sung = rng.choice(("sung", "skipped"))
            logged = {"sung": "skipped", "skipped": "sung"}[sung] if mode == 1 else sung
            rows[occurrence] = (printed, extract, "gap" if mode == 3 else sung, logged)
        yield f"C{packet}", (f"E{excerpt}", f"S{recording}", f"L{log}", rows)


_PACKETS = dict(_fixtures())
_EXCERPTS = {excerpt: rows for excerpt, _, _, rows in _PACKETS.values()}
_RECORDINGS = {recording: (log, rows) for _, recording, log, rows in _PACKETS.values()}
_LOGS = {log: rows for _, _, log, rows in _PACKETS.values()}


def _edition(packet, occurrence):
    excerpt, recording, _, rows = _PACKETS[packet]
    return {"printed": rows[occurrence][0], "excerpt": excerpt, "recording": recording}


def _excerpt(excerpt, occurrence):
    return {"text": _EXCERPTS[excerpt][occurrence][1]}


def _audio(recording, occurrence):
    log, rows = _RECORDINGS[recording]
    return {"heard": rows[occurrence][2], "log": log}


def _log(log, occurrence):
    return {"observed": _LOGS[log][occurrence][3]}


def _annotate(packet, occurrence, printed, excerpted, performed):
    _, _, _, rows = _PACKETS[packet]
    edition, excerpt, audio, observer = rows[occurrence]
    if (
        (printed, excerpted, performed) != (edition, excerpt, audio)
        or excerpt == "outside"
        or audio != observer
    ):
        raise InvalidCombination("the occurrence lacks complete corroborated evidence")
    return {"annotated": occurrence}


def _cases(rng, count, *, branch=None):
    pool = []
    for packet, (excerpt, recording, log, rows) in _PACKETS.items():
        for occurrence, (_, extract, audio, observer) in rows.items():
            outcome = (
                "outside"
                if extract == "outside"
                else "gap"
                if audio == "gap"
                else "conflict"
                if observer != audio
                else "complete"
            )
            if branch is None or branch == outcome:
                pool.append(
                    dict(
                        packet=packet,
                        occurrence=occurrence,
                        excerpt=excerpt,
                        recording=recording,
                        log=log,
                    )
                )
    return rng.sample(pool, count)


PACKET = Parameter(("packet", "edition_ref"))
OCC = Parameter(("occurrence", "refrain_slot"))
EXCERPT = Parameter(("excerpt", "extract_ref"))
RECORDING = Parameter(("recording", "sound_ref"))
LOG = Parameter(("log", "observer_ref"))
READ_EDITION = Call(
    "edition", packet="{packet}", occurrence="{occurrence}", save_as="edition"
)
READ_EXCERPT = Call(
    "excerpt", excerpt="{edition.excerpt}", occurrence="{occurrence}", save_as="extract"
)
READ_AUDIO = Call(
    "audio", recording="{edition.recording}", occurrence="{occurrence}", save_as="audio"
)
READ_LOG = Call("log", log="{audio.log}", occurrence="{occurrence}", save_as="observer")
ANNOTATE = User(
    (
        "Annotate {packet} occurrence {occurrence} with separate print, excerpt and performance findings only if the excerpt covers it and the recording and observer agree.",
        "For {occurrence} in {packet}, save three distinct statuses only if full print and excerpt give a reading and both performance sources agree.",
        "Update {packet}'s record for {occurrence} only with evidence from full print, a covering excerpt, and matching audio and observer accounts. Don't infer absence.",
    )
)

SIMULATIONS = {
    "edition": (direct_case, _edition),
    "excerpt": (direct_case, _excerpt),
    "audio": (direct_case, _audio),
    "log": (direct_case, _log),
    "annotate": (direct_case, _annotate),
}

SCHEMA = Schema(
    "choir_programme_packet_refrain_omission_evidence",
    (
        Tool(
            "edition",
            ("full_print_occurrence", "read_programme_refrain"),
            (
                "Read full print and linked evidence refs.",
                "Read the printed occurrence, with extract and recording IDs.",
            ),
            (PACKET, OCC),
        ),
        Tool(
            "excerpt",
            ("read_excerpt_occurrence", "extract_coverage"),
            (
                "Read excerpt text status or mark outside its coverage.",
                "Distinguish omitted within excerpt from outside its scope.",
            ),
            (EXCERPT, OCC),
        ),
        Tool(
            "audio",
            ("review_refrain_audio", "recording_occurrence"),
            (
                "Read sung, skipped in continuous audio, or gap.",
                "Review occurrence audio and link the observer log.",
            ),
            (RECORDING, OCC),
        ),
        Tool(
            "log",
            ("observer_refrain_log", "read_live_observation"),
            (
                "Read the separate live observer's occurrence note.",
                "Read independently witnessed performance status.",
            ),
            (LOG, OCC),
        ),
        Tool(
            "annotate",
            ("save_refrain_findings", "index_occurrence_evidence"),
            (
                "Save distinct verified print, excerpt and performance statuses.",
                "Annotate one occurrence with three supported statuses.",
            ),
            (
                PACKET,
                OCC,
                Parameter(("printed", "edition_status")),
                Parameter(("excerpted", "extract_status")),
                Parameter(("performed", "live_status")),
            ),
        ),
    ),
    (
        Task(
            "inspect_print",
            (
                (
                    User(
                        (
                            "Was {occurrence} included in the full printed packet {packet}?",
                            "Read full print only for {packet}, refrain {occurrence}.",
                            "Does the complete edition {packet} print the occurrence {occurrence}?",
                        )
                    ),
                    READ_EDITION,
                    Assistant(
                        ("In the full print, {occurrence} is {edition.printed}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_excerpt",
            (
                (
                    User(
                        (
                            "In excerpt {excerpt}, is {occurrence} present, omitted within scope, or outside coverage?",
                            "Look only at extract {excerpt} for {occurrence}; distinguish a cut from an uncovered section.",
                            "Check whether excerpt {excerpt} covers {occurrence} and whether it includes it.",
                        )
                    ),
                    Call("excerpt", excerpt="{excerpt}", occurrence="{occurrence}"),
                    Assistant(
                        (
                            "Excerpt status for {occurrence}: {result.text} ('outside' means not covered).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_recording",
            (
                (
                    User(
                        (
                            "From recording {recording} alone, what happened at {occurrence}? Note any gap.",
                            "Does the sound review for {recording} hear {occurrence}, show it was skipped, or have no coverage?",
                            "Check the audio for {occurrence} in {recording}, not the printed programme.",
                        )
                    ),
                    Call("audio", recording="{recording}", occurrence="{occurrence}"),
                    Assistant(
                        (
                            "Audio for {occurrence}: {result.heard} ('gap' means unknown).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_observer",
            (
                (
                    User(
                        (
                            "What did the live observer mark for {occurrence} in log {log}?",
                            "Read just observer log {log} for refrain {occurrence}.",
                            "Give me the witness's note on {occurrence}, from {log} only.",
                        )
                    ),
                    Call("log", log="{log}", occurrence="{occurrence}"),
                    Assistant(
                        ("The live observer marked {occurrence} as {result.observed}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "annotate_supported",
            (
                (
                    ANNOTATE,
                    READ_EDITION,
                    READ_EXCERPT,
                    READ_AUDIO,
                    READ_LOG,
                    Call(
                        "annotate",
                        packet="{packet}",
                        occurrence="{occurrence}",
                        printed="{edition.printed}",
                        excerpted="{extract.text}",
                        performed="{audio.heard}",
                    ),
                    Assistant(
                        (
                            "Annotated {result.annotated}: print {edition.printed}, excerpt {extract.text}, performance {audio.heard}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="complete"),
        ),
        Task(
            "hold_excerpt_gap",
            (
                (
                    ANNOTATE,
                    READ_EDITION,
                    READ_EXCERPT,
                    Assistant(
                        (
                            "No update: print is {edition.printed}, but {occurrence} is outside the excerpt, not a documented omission.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="outside"),
        ),
        Task(
            "hold_recording_gap",
            (
                (
                    ANNOTATE,
                    READ_EDITION,
                    READ_EXCERPT,
                    READ_AUDIO,
                    Assistant(
                        (
                            "No update: a gap at {occurrence} cannot establish whether it was sung or skipped.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="gap"),
        ),
        Task(
            "hold_performance_conflict",
            (
                (
                    ANNOTATE,
                    READ_EDITION,
                    READ_EXCERPT,
                    READ_AUDIO,
                    READ_LOG,
                    Assistant(
                        (
                            "No update: audio indicates {audio.heard}, while the independent live observer logged {observer.observed}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="conflict"),
        ),
    ),
    offer_all_tools=True,
)
