"""Diagnose clipped tones before changing an archival scan workflow."""

from functools import partial
from hashlib import sha256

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


def _record(scan):
    master, delivery, intent, side, amount, depth, rev, roll = sha256(
        scan.encode()
    ).digest()[:8]
    master_clipped = master % 3 == 0
    derivative_clipped = master_clipped or delivery % 3 != 0
    scan_side = ("shadows", "highlights")[side % 2]
    delivery_side = (
        scan_side if master_clipped else ("shadows", "highlights")[(side // 2) % 2]
    )
    return {
        "master": f"MS-{scan[3:]}",
        "copy": f"WEB-{scan[3:]}-{rev % 9 + 1}",
        "logged_intent": ("intentional", "unintentional", "unrecorded")[intent % 3],
        "original": f"NF-{roll:02X}-{scan[3:]}",
        "master_clip": _clip(scan_side, amount % 28 + 2) if master_clipped else "none",
        "copy_clip": _clip(delivery_side, depth % 49 + 4)
        if derivative_clipped
        else "none",
        "clipped_end": scan_side if master_clipped else "none",
    }


def _clip(end, tenths):
    return f"{end}: {tenths / 10:.1f}%"


def _histogram(scan):
    record = _record(scan)
    return {
        key: record[key]
        for key in ("master", "copy", "master_clip", "copy_clip", "clipped_end")
    }


def _capture(master):
    record = _record(f"SC-{master[3:]}")
    return {"intent": record["logged_intent"], "negative": record["original"]}


def _rescan(negative, tonal_end):
    return {
        "ticket": f"RS-{negative[3:]}",
        "review": tonal_end,
        "status": "new capture queued",
    }


def _derivative(master, copy):
    return {
        "output": f"{copy}-neutral",
        "master": master,
        "status": "derived with neutral endpoints",
    }


def _master_info(master):
    return {
        "file": f"{master}.tif",
        "retention": "immutable",
        "working_space": "Gray Gamma 2.2",
    }


def _cases(rng, count, *, branch=None, master_clipped=False):
    for _ in range(count):
        while True:
            scan = f"SC-{rng.randrange(100000, 999999)}"
            record = _record(scan)
            if record["master_clip"] != "none":
                route = {"intentional": 0, "unintentional": 1, "unrecorded": 2}[
                    record["logged_intent"]
                ]
            else:
                route = 3 if record["copy_clip"] != "none" else 4
            if (branch is None or route == branch) and (
                not master_clipped or route < 3
            ):
                yield {"scan": scan, "master_ref": record["master"]}
                break


MASTER = Parameter(("master", "master_ref"))
REVIEW = User(
    (
        "Check {scan} for clipping. If the master clips, consult capture notes and queue a new scan of the negative only for confirmed unintended clipping, targeting that end. If only the web copy clips, rebuild it from the master with a neutral curve. Never replace the master.",
        "Triage tones for {scan}. Leave the master untouched. Check the scan log if it clips; rescan only if the log says it wasn't intended, and check that tonal end. For web-only clipping, make a neutral derivative from the master.",
        "Can you sort out clipping on {scan}? A clipped master needs the capture note: queue the negative for a new scan at the clipped end only if the note confirms a mistake. If the master is clean and the web copy clips, make a neutral replacement copy. Keep the master.",
    )
)
HIST = Call("histogram", scan="{scan}", save_as="tones")
CAPTURE = Call("capture", master="{tones.master}", save_as="log")

SCHEMA = Schema(
    id="photography_scan_tonal_range",
    offer_all_tools=True,
    tools=(
        Tool(
            "histogram",
            ("compare_scan_histograms", "read_scan_clipping"),
            (
                "Read clipped pixel percentages for the archival master and current web derivative.",
                "Compare histogram endpoints of the master and delivery copy for one scan.",
            ),
            (Parameter(("scan", "scan_id")),),
        ),
        Tool(
            "capture",
            ("read_capture_notes", "lookup_scan_intent"),
            (
                "Look up original capture intent and the source negative accession by master reference.",
                "Read whether clipped tones were intentional and identify the physical negative.",
            ),
            (MASTER,),
        ),
        Tool(
            "rescan",
            ("queue_negative_rescan", "request_new_capture"),
            (
                "Queue a fresh scan from the named negative, checking shadows or highlights; retain the master.",
                "Request a new negative capture targeting the given tonal end without overwriting archive files.",
            ),
            (Parameter(("negative", "film_ref")), Parameter(("tonal_end", "endpoint"))),
        ),
        Tool(
            "derivative",
            ("render_neutral_derivative", "rebuild_web_copy"),
            (
                "Regenerate the named web derivative from its master with a neutral tone curve. Preserve the master.",
                "Make a neutral delivery copy from the archival image; only the derivative is staged.",
            ),
            (MASTER, Parameter(("copy", "derivative_ref"))),
        ),
        Tool(
            "master_info",
            ("read_scan_manifest", "get_master_record"),
            (
                "Read only the master filename, working color space and retention status.",
                "Look up archive-file metadata for a scan master without reading its tones or capture intent.",
            ),
            (MASTER,),
        ),
    ),
    tasks=(
        Task(
            "review_01",
            (
                (
                    REVIEW,
                    HIST,
                    CAPTURE,
                    Assistant(
                        (
                            "Master clipping ({tones.master_clip}) was intentional according to the capture notes. No rescan or file change.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=0),
        ),
        Task(
            "review_02",
            (
                (
                    REVIEW,
                    HIST,
                    CAPTURE,
                    Call(
                        "rescan",
                        negative="{log.negative}",
                        tonal_end="{tones.clipped_end}",
                    ),
                    Assistant(
                        (
                            "Queued {result.ticket} to check {result.review}: the capture notes confirm that clipping wasn't intended. I preserved the current master.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=1),
        ),
        Task(
            "review_03",
            (
                (
                    REVIEW,
                    HIST,
                    CAPTURE,
                    Assistant(
                        (
                            "The master clips ({tones.master_clip}), but intent is unrecorded. I left both files alone and didn't order a rescan.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
        Task(
            "review_04",
            (
                (
                    REVIEW,
                    HIST,
                    Call("derivative", master="{tones.master}", copy="{tones.copy}"),
                    Assistant(
                        (
                            "Only the web copy clipped ({tones.copy_clip}). I staged the neutral derivative {result.output} and kept {result.master} unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=3),
        ),
        Task(
            "review_05",
            (
                (
                    REVIEW,
                    HIST,
                    Assistant(
                        (
                            "Neither {tones.master} nor {tones.copy} shows clipped endpoints. No changes or rescan needed.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=4),
        ),
        Task(
            "archive_handoff",
            (
                (
                    User(
                        (
                            "What's the archival filename, color space and retention status for {master_ref}? I don't need an image assessment.",
                            "Read the file record for {master_ref}; I just need the filename, space and retention rule for our inventory.",
                            "Pull the archive metadata for {master_ref}, not the scan notes or histogram. Nothing to change.",
                        )
                    ),
                    Call("master_info", master="{master_ref}"),
                    Assistant(
                        (
                            "{result.file} uses {result.working_space}. Retention: {result.retention}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "capture_readout",
            (
                (
                    User(
                        (
                            "Do the capture notes for {master_ref} say whether its clipping was intentional? Just give me the note and the negative reference.",
                            "Pull the original scan operator's note and negative accession for {master_ref}; no new scan yet.",
                            "Before I decide about a rescan of {master_ref}, tell me whether the recorded clipping was intended and which negative was used.",
                        )
                    ),
                    Call("capture", master="{master_ref}"),
                    Assistant(
                        (
                            "Clipping intent: {result.intent}. Negative: {result.negative}. I haven't queued a new scan.",
                        )
                    ),
                ),
            ),
            partial(_cases, master_clipped=True),
        ),
    ),
)

SIMULATIONS = {
    "histogram": (direct_case, _histogram),
    "capture": (direct_case, _capture),
    "rescan": (direct_case, _rescan),
    "derivative": (direct_case, _derivative),
    "master_info": (direct_case, _master_info),
}
