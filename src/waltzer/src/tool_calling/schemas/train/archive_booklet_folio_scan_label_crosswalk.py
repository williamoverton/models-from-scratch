"""Crosswalk an observed folio to a physical occurrence, not a file rank."""

import random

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


def _records():
    rng = random.Random(89301)
    landmarks = ("rule", "star", "stamp", "box", "rosette", "wave")
    for key in rng.sample(range(1000, 9900), 700):
        first, second = rng.sample(
            ("songs", "notes", "register", "index", "supplement"), 2
        )
        folio = str(rng.randint(1, 23))
        names = (f"{first}/1", f"{first}/2", f"{second}/1")
        anchors = rng.sample(landmarks, 3)
        if rng.randrange(3) == 0:
            anchors[1] = anchors[0]
        physical = dict(zip(names, anchors))
        visible = rng.choice((*anchors, "unreadable", "tear"))
        label = rng.choice((*names, "none"))
        center = rng.randint(20, 89)
        files = (
            f"{center - rng.randint(1, 4):03}",
            f"{center:03}",
            f"{center + rng.randint(1, 4):03}",
        )
        # Only a reviewed physical predecessor is a bound; ordinal gaps are not.
        after = rng.choice(("none", "none", *names[:-1]))
        yield f"V{key}", (first, folio, physical, visible, label, after, files)


_VOLUMES = dict(_records())


def _receipt(booklet, file):
    _, folio, _, visible, label, after, files = _VOLUMES[booklet]
    if file != files[1]:
        return {"error": "no transcription for this file"}
    return {"folio": folio, "mark": visible, "label": label, "physical_after": after}


def _match(booklet, folio, mark, label, after):
    _, source_folio, physical, *_ = _VOLUMES[booklet]
    slots = tuple(physical)
    lower = slots.index(after) + 1 if after != "none" else 0
    candidates = [
        slot
        for slot in slots[lower:]
        if folio == source_folio and (mark == "unreadable" or mark == physical[slot])
    ]
    if len(candidates) != 1:
        reason = (
            "Ambiguous physical slots" if candidates else "No physical slot matches"
        )
        return {
            "finding": f"{reason}: {', '.join(candidates) or 'none'}. No exact label verified."
        }
    exact = candidates[0]
    if label == "none":
        comparison = "the file has no recorded label"
    else:
        comparison = (
            f"the recorded label {label} {'agrees' if label == exact else 'disagrees'}"
        )
    return {"finding": f"Physical slot {exact}; {comparison}."}


def _candidates(booklet, folio):
    _, source_folio, physical, *_ = _VOLUMES[booklet]
    return {"slots": ", ".join(physical) if folio == source_folio else "none"}


def _sequence(booklet, file):
    *_, anchor, files = _VOLUMES[booklet]
    at = files.index(file)
    return {
        "before": files[at - 1] if at else "none",
        "after": files[at + 1] if at + 1 < len(files) else "none",
        "previous_slot": anchor if at == 1 else "none",
    }


def _section(booklet, section, folio):
    _, source_folio, physical, *_ = _VOLUMES[booklet]
    return {
        "marks": "; ".join(
            f"{slot}: {anchor}"
            for slot, anchor in physical.items()
            if folio == source_folio and slot.split("/")[0] == section
        )
        or "none"
    }


def _cases(rng, count):
    for booklet in rng.sample(tuple(_VOLUMES), count):
        section, folio, *_, files = _VOLUMES[booklet]
        yield {"booklet": booklet, "section": section, "folio": folio, "file": files[1]}


BOOKLET = Parameter(("booklet", "volume"))
FILE = Parameter(("file", "scan_number"))
FOLIO = Parameter(("folio", "printed_number"))
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("receipt", _receipt),
        ("match", _match),
        ("candidates", _candidates),
        ("sequence", _sequence),
        ("section", _section),
    )
}

SCHEMA = Schema(
    "archive_booklet_folio_scan_label_crosswalk",
    (
        Tool(
            "receipt",
            ("read_scan_receipt", "get_file_transcription"),
            (
                "Read folio, mark, label and reviewed predecessor bound.",
                "Get scan transcription, logged label and physical order evidence.",
            ),
            (BOOKLET, FILE),
        ),
        Tool(
            "match",
            ("verify_folio_label", "match_physical_slot"),
            (
                "Match a folio using its mark and physical lower bound; compare the label.",
                "Check a logged slot against the physical index, observed mark and predecessor.",
            ),
            (
                BOOKLET,
                FOLIO,
                Parameter(("mark", "landmark")),
                Parameter(("label", "recorded_slot")),
                Parameter(("after", "preceding_physical_slot")),
            ),
        ),
        Tool(
            "candidates",
            ("list_folio_candidates", "find_repeated_folio_slots"),
            (
                "Find every physical slot with this folio.",
                "List candidate section occurrences for a printed number.",
            ),
            (BOOKLET, FOLIO),
        ),
        Tool(
            "sequence",
            ("read_file_neighbors", "get_scan_order"),
            (
                "Get adjacent files and any verified predecessor slot.",
                "Read stored file neighbors and physical anchor, if known.",
            ),
            (BOOKLET, FILE),
        ),
        Tool(
            "section",
            ("list_section_marks", "read_occurrence_landmarks"),
            (
                "Read folio landmarks within the named section.",
                "List physical occurrences and marks for one section's folio.",
            ),
            (BOOKLET, Parameter(("section", "division")), FOLIO),
        ),
    ),
    (
        Task(
            "verify_scan_label",
            (
                (
                    User(
                        (
                            "Crosswalk scan {file} in {booklet}. Does its logged label match the physical slot?",
                            "Check {booklet} file {file} against the booklet index, retaining any ambiguous matches.",
                            "Where does scan {file} belong in {booklet}, and is that what its label says?",
                        )
                    ),
                    Call("receipt", booklet="{booklet}", file="{file}", save_as="scan"),
                    Call(
                        "match",
                        booklet="{booklet}",
                        folio="{scan.folio}",
                        mark="{scan.mark}",
                        label="{scan.label}",
                        after="{scan.physical_after}",
                    ),
                    Assistant(("File {file}, folio {scan.folio}: {result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_scan_transcription",
            (
                (
                    User(
                        (
                            "What folio, landmark and logged label does the receipt show for {booklet} file {file}?",
                            "Read the existing transcription for scan {file} in {booklet}, without resolving it.",
                            "Give me the printed number, visible mark and current label on file {file} in {booklet}.",
                        )
                    ),
                    Call("receipt", booklet="{booklet}", file="{file}"),
                    Assistant(
                        (
                            "Observed folio {result.folio}, mark {result.mark}; logged label: {result.label}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_underspecified_relabel",
            (
                (
                    User(
                        (
                            "Someone asked to relabel folio {folio} in {booklet}, but gave no section or scan. Where could it be?",
                            "Before any relabeling in {booklet}, list the possible slots for folio {folio}; that's all I know.",
                            "I only have {booklet} and folio {folio} on this correction slip. Show every candidate.",
                        )
                    ),
                    Call("candidates", booklet="{booklet}", folio="{folio}"),
                    Assistant(
                        (
                            "Candidates: {result.slots}. No label changed; a specific scan and matching evidence are needed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_sequence",
            (
                (
                    User(
                        (
                            "Which stored files flank {file} in {booklet}? Include the previous file's verified slot if known.",
                            "List the neighbors of scan {file} in {booklet} and any physical anchor on the preceding file.",
                            "What are {booklet} file {file}'s actual neighbors? Give the predecessor's physical slot if verified.",
                        )
                    ),
                    Call("sequence", booklet="{booklet}", file="{file}"),
                    Assistant(
                        (
                            "Previous file: {result.before}; its verified slot: {result.previous_slot}. Next file: {result.after}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_section_landmarks",
            (
                (
                    User(
                        (
                            "In {booklet}'s {section} section, what marks are indexed for each occurrence of folio {folio}?",
                            "Show the physical landmarks for folio {folio} in {section} only, in {booklet}.",
                            "List the indexed occurrences and marks for {booklet}, section {section}, folio {folio}.",
                        )
                    ),
                    Call(
                        "section",
                        booklet="{booklet}",
                        section="{section}",
                        folio="{folio}",
                    ),
                    Assistant(("Occurrence landmarks: {result.marks}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
