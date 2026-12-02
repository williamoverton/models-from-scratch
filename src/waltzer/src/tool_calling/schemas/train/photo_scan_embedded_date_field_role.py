"""Keep capture, digitization, and annotation dates in their documented roles."""

from datetime import date, timedelta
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
    rng = Random(9381)
    records = {}
    for number in rng.sample(range(10000, 99000), 384):
        captured = date(
            rng.randrange(1981, 2021), rng.randrange(1, 13), rng.randrange(1, 26)
        )
        scanned = date(2025, rng.randrange(1, 12), rng.randrange(1, 25))
        annotated = scanned + timedelta(days=rng.randrange(0, 33))
        provenance = rng.choice(
            ("camera original", "scanner copied", "unknown", "absent")
        )
        embedded = {
            "camera original": str(captured),
            "scanner copied": str(scanned),
            "unknown": str(captured + timedelta(days=rng.randrange(0, 9))),
            "absent": None,
        }[provenance]
        log_date = captured + timedelta(days=rng.choice((0, 0, 0, 3, 62, 420)))
        precision = rng.choice((4, 7, 10, None))
        caption = rng.choice((str(captured)[:4], str(captured)[:7], str(annotated)))
        caption_role = (
            "caption entry date"
            if caption == str(annotated)
            else "date described in caption"
        )
        records[f"D{number}"] = {
            "embedded": embedded,
            "provenance": provenance,
            "scan": str(scanned),
            "scan_source": rng.choice(("station manifest", "lab digitization log")),
            "caption": caption,
            "caption_role": caption_role,
            "caption_source": rng.choice(
                ("volunteer sidecar", "catalog note", "sleeve transcription")
            ),
            "capture_log": str(log_date)[:precision] if precision is not None else None,
        }
    return records


ITEMS = _fixtures()


def _cases(rng, count):
    for item in rng.choices(tuple(ITEMS), k=count):
        yield {"item": item}


def _embedded(item):
    row = ITEMS[item]
    return {
        "DateTimeOriginal": row["embedded"],
        "origin": row["provenance"],
        "evidence": f"{item}/dates",
    }


def _scan(item):
    row = ITEMS[item]
    return {"date": row["scan"], "source": row["scan_source"]}


def _annotation(item):
    row = ITEMS[item]
    value = row["caption"]
    return {
        "date": value,
        "role": row["caption_role"],
        "source": row["caption_source"],
        "precision": {4: "year", 7: "month", 10: "day"}[len(value)],
    }


def _verify(evidence):
    row = ITEMS[evidence.removesuffix("/dates")]
    original, log = row["embedded"], row["capture_log"]
    if row["provenance"] != "camera original":
        verdict = "no authenticated camera date to compare"
    elif log is None:
        verdict = "no independent capture log date"
    elif not original.startswith(log):
        verdict = "conflict at recorded precision"
    elif len(log) < len(original):
        verdict = "compatible only at log precision"
    else:
        verdict = "same documented day"
    return {
        "camera_field": original if row["provenance"] == "camera original" else None,
        "capture_log": log,
        "verdict": verdict,
    }


def _roles(evidence):
    row = ITEMS[evidence.removesuffix("/dates")]
    check = _verify(evidence)
    if (
        row["provenance"] == "camera original"
        and check["verdict"] != "conflict at recorded precision"
    ):
        capture = f"{row['embedded']} from camera metadata"
    elif check["verdict"] == "conflict at recorded precision":
        capture = f"unresolved: camera {row['embedded']} vs log {row['capture_log']}"
    elif row["capture_log"] is not None:
        capture = f"log records {row['capture_log']}; no verified camera original"
    else:
        capture = "no supported capture date"
    return {
        "capture": capture,
        "scan": row["scan"],
        "annotation": f"{row['caption']} ({row['caption_role']})",
    }


ITEM = Parameter(("item", "image_id"))
EVIDENCE = Parameter(("evidence", "date_evidence_ref"))
DATE_HEADER = Call("embedded", save_as="header", item="{item}")

SCHEMA = Schema(
    id="photo_scan_embedded_date_field_role",
    tools=(
        Tool(
            "embedded",
            ("read_embedded_date", "image_header_date"),
            (
                "Read DateTimeOriginal and its recorded field provenance.",
                "Inspect the embedded date and how it entered the file.",
            ),
            (ITEM,),
        ),
        Tool(
            "scan",
            ("read_digitization_date", "scanner_date_log"),
            (
                "Read when the lab digitized the image.",
                "Find scan date from the operator's digitization records.",
            ),
            (ITEM,),
        ),
        Tool(
            "annotation",
            ("read_caption_date", "annotation_date_evidence"),
            (
                "Read an annotation date with role and precision.",
                "Find the date in the caption or sidecar, not camera metadata.",
            ),
            (ITEM,),
        ),
        Tool(
            "roles",
            ("separate_image_dates", "resolve_date_roles"),
            (
                "Classify capture, scan and annotation dates without inventing precision.",
                "Reconcile date sources by their documented meanings.",
            ),
            (EVIDENCE,),
        ),
        Tool(
            "verify",
            ("verify_camera_date", "compare_capture_log"),
            (
                "Compare authenticated camera metadata against an independent capture log.",
                "Check capture evidence for disagreement or partial precision.",
            ),
            (EVIDENCE,),
        ),
    ),
    tasks=(
        Task(
            "header_provenance",
            (
                (
                    User(
                        (
                            "Read DateTimeOriginal for {item} and tell me where the field came from, not what date to use.",
                            "What is actually stored as DateTimeOriginal in {item}, and who wrote it?",
                            "Check the embedded date and the recorded source of that field for {item}.",
                        )
                    ),
                    Call("embedded", item="{item}"),
                    Assistant(
                        (
                            "DateTimeOriginal: {result.DateTimeOriginal}; field provenance: {result.origin}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "digitized",
            (
                (
                    User(
                        (
                            "When did the lab digitize {item}? I need the scanning date, not the date pictured.",
                            "Find the recorded scanner session date for {item}.",
                            "Which day was {item} scanned, and which log says so?",
                        )
                    ),
                    Call("scan", item="{item}"),
                    Assistant(("Digitized {result.date}, per the {result.source}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "caption_precision",
            (
                (
                    User(
                        (
                            "What date is in the annotation on {item}, and how precise is it?",
                            "Read {item}'s caption date as recorded; say whether it dates the entry or describes the picture.",
                            "Find the annotation date on {item} without turning a month or year into a day.",
                        )
                    ),
                    Call("annotation", item="{item}"),
                    Assistant(
                        (
                            "{result.date} ({result.precision} precision), {result.role}; source: {result.source}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "date_roles",
            (
                (
                    User(
                        (
                            "Separate capture, scan and annotation dates for {item}. Don't fill in an original if the evidence is weak.",
                            "Which dates for {item} refer to shooting, digitizing and annotating? Leave disputes explicit and don't edit.",
                            "Reconcile the date fields for {item} by their meaning, keeping the original precision. Read only.",
                        )
                    ),
                    DATE_HEADER,
                    Call("roles", evidence="{header.evidence}"),
                    Assistant(
                        (
                            "Capture: {result.capture}. Scan: {result.scan}. Annotation: {result.annotation}. No changes.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_capture",
            (
                (
                    User(
                        (
                            "Does the authenticated camera date on {item} agree with the independent capture log?",
                            "Verify the original camera date for {item} against the capture log, no stronger than the log's precision.",
                            "Cross-check the capture date on {item} without substituting scan or caption dates for a missing original.",
                        )
                    ),
                    DATE_HEADER,
                    Call("verify", evidence="{header.evidence}"),
                    Assistant(
                        (
                            "Camera-original date: {result.camera_field}; capture log: {result.capture_log}. Check: {result.verdict}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "embedded": (direct_case, _embedded),
    "scan": (direct_case, _scan),
    "annotation": (direct_case, _annotation),
    "roles": (direct_case, _roles),
    "verify": (direct_case, _verify),
}
