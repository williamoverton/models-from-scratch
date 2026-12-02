"""Audit printed plate numbers separately from digitization frame numbers."""

from collections import defaultdict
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

_MODES = (
    "agrees",
    "reversed",
    "plate_copied",
    "frame_copied",
    "other_mismatch",
    "frame_unknown",
)
_RUNS = ("main pass", "oversize pass", "rescan", "supplement pass")
_NOTES = (
    "fold opens to the left",
    "fold opens to the right",
    "linen hinge",
    "two hinged panels",
    "gatefold",
    "narrow inner flap",
)


def _fixtures():
    rng = Random(61547)
    modes = list(_MODES) * 180
    rng.shuffle(modes)
    codes = iter(rng.sample(range(0x1000, 0xFFFF), 2 * len(modes)))
    for mode in modes:
        entry, leaf = (f"{next(codes):04X}" for _ in range(2))
        plate, frame, other_plate, other_frame = map(str, rng.sample(range(8, 96), 4))
        if mode == "agrees" and rng.randrange(4) == 0:
            frame = plate
        indexed = {
            "agrees": (plate, frame),
            "reversed": (frame, plate),
            "plate_copied": (plate, plate),
            "frame_copied": (frame, frame),
            "other_mismatch": (other_plate, other_frame),
            "frame_unknown": (plate, rng.choice((frame, other_frame))),
        }[mode]
        run, note = rng.choice(_RUNS), rng.choice(_NOTES)
        manifest = {
            "run": run,
            "frame": frame if mode != "frame_unknown" else "not recorded",
        }
        before = int(frame) - rng.randint(1, 3)
        after = int(frame) + rng.randint(1, 3)
        neighbors = (
            f"{before} and {after}" if mode != "frame_unknown" else "not recorded"
        )
        yield entry, (leaf, plate, manifest, indexed, note, neighbors, mode)


_ENTRIES = dict(_fixtures())
_MANIFEST = {leaf: manifest for leaf, _, manifest, _, _, _, _ in _ENTRIES.values()}
_SEQUENCE = {leaf: neighbors for leaf, _, _, _, _, neighbors, _ in _ENTRIES.values()}
_BY_MODE = defaultdict(list)
for _entry, (_leaf, _, _, _, _, _, _mode) in _ENTRIES.items():
    _BY_MODE[_mode].append({"entry": _entry, "leaf": _leaf})


def _index(entry):
    plate, frame = _ENTRIES[entry][3]
    return {"plate": plate, "frame": frame}


def _plate(entry):
    leaf, plate, *_ = _ENTRIES[entry]
    return {"plate": plate, "leaf": leaf}


def _frame(leaf):
    return _MANIFEST[leaf]


def _binding(entry):
    return {"note": _ENTRIES[entry][4]}


def _neighbor_frames(leaf):
    return {"neighbors": _SEQUENCE[leaf], "run": _MANIFEST[leaf]["run"]}


def _cases(rng, count, *, mode=None):
    pool = (
        _BY_MODE[mode]
        if mode
        else [case for group in _BY_MODE.values() for case in group]
    )
    return rng.sample(pool, count)


ENTRY = Parameter(("entry", "index_record"))
LEAF = Parameter(("leaf", "foldout_id"))
INDEX = Call("index", entry="{entry}", save_as="indexed")
PLATE = Call("plate", entry="{entry}", save_as="printed")
AUDIT = User(
    (
        "Audit foldout {entry}'s index against the plate register and scan manifest. Flag swapped or copied numbers; don't edit it.",
        "Check both numbers on {entry}. Use the printed plate and scan frame sources separately; report reversals, conflation or other discrepancies only.",
        "Verify {entry}'s stored locator against the independent print and scan records. Keep those numbering systems separate; this is read-only.",
    )
)
_AUDIT_FINDINGS = {
    "agrees": "The index matches both sources: printed plate {printed.plate}, scan frame {scan.frame}.",
    "reversed": "The fields are swapped: index plate {indexed.plate} is the scan frame; index frame {indexed.frame} is the printed plate.",
    "plate_copied": "Printed plate {printed.plate} is correct, but both index fields contain it. The manifest gives frame {scan.frame}.",
    "frame_copied": "Scan frame {scan.frame} is correct, but both index fields contain it. The register gives plate {printed.plate}.",
    "other_mismatch": "Neither field matches: indexed plate {indexed.plate}, frame {indexed.frame}; sources give plate {printed.plate}, frame {scan.frame}.",
    "frame_unknown": "Printed plate {printed.plate} checks out. The manifest has no frame number for this leaf, so indexed frame {indexed.frame} remains unverified.",
}


def _audit_trace(mode):
    return (
        AUDIT,
        INDEX,
        PLATE,
        Call("frame", leaf="{printed.leaf}", save_as="scan"),
        Assistant((_AUDIT_FINDINGS[mode],)),
    )


SIMULATIONS = {
    "index": (direct_case, _index),
    "plate": (direct_case, _plate),
    "frame": (direct_case, _frame),
    "binding": (direct_case, _binding),
    "neighbors": (direct_case, _neighbor_frames),
}

SCHEMA = Schema(
    id="atlas_index_foldout_locator_dual_numbering",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("read_foldout_index", "get_stored_locator"),
            (
                "Read the index's stored plate and frame fields.",
                "Fetch both locator values as entered, not as verified.",
            ),
            (ENTRY,),
        ),
        Tool(
            "plate",
            ("read_plate_register", "printed_foldout_locator"),
            (
                "Read the printed plate and the leaf ID from the binder's register.",
                "Get the plate number as printed and the physical foldout ID.",
            ),
            (ENTRY,),
        ),
        Tool(
            "frame",
            ("read_scan_manifest", "find_foldout_frame"),
            (
                "Get the scan run and exact frame recorded for a leaf.",
                "Read the digitization log's frame number for one foldout ID.",
            ),
            (LEAF,),
        ),
        Tool(
            "binding",
            ("read_folding_note", "get_binding_observation"),
            (
                "Read the conservator's physical fold note, not the locator.",
                "Retrieve the binding observation about one foldout.",
            ),
            (ENTRY,),
        ),
        Tool(
            "neighbors",
            ("adjacent_scan_frames", "foldout_frame_neighbors"),
            (
                "Read the frame numbers immediately flanking a foldout in its scan run.",
                "Find the preceding and following frame positions around a leaf.",
            ),
            (LEAF,),
        ),
    ),
    tasks=(
        *(
            Task(mode, (_audit_trace(mode),), partial(_cases, mode=mode))
            for mode in _MODES
        ),
        Task(
            "read_printed_plate",
            (
                (
                    User(
                        (
                            "From the binder's register, what plate and leaf ID are recorded for {entry}?",
                            "Look up the printed plate number and physical leaf for {entry}, not the scan locator.",
                            "I need the register's plate and leaf for foldout {entry}; don't consult the manifest.",
                        )
                    ),
                    PLATE,
                    Assistant(
                        ("Printed plate {printed.plate}; leaf ID {printed.leaf}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_frame",
            (
                (
                    User(
                        (
                            "What scan frame and run does the manifest record for leaf {leaf}?",
                            "Pull the digitization frame number for foldout leaf {leaf} and name the pass.",
                            "Find the manifest locator for physical leaf {leaf}; I don't need its printed plate number.",
                        )
                    ),
                    Call("frame", leaf="{leaf}"),
                    Assistant(("{result.run}: frame {result.frame}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_fold_note",
            (
                (
                    User(
                        (
                            "What's the conservator's physical binding note for foldout {entry}?",
                            "For {entry}, read the note about how the sheet is bound or folds, not where it's indexed.",
                            "Open the folding observation for {entry}, without checking the locator.",
                        )
                    ),
                    Call("binding", entry="{entry}"),
                    Assistant(("Binding note: {result.note}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_scan_neighbors",
            (
                (
                    User(
                        (
                            "Which frames immediately precede and follow leaf {leaf} in its scan run?",
                            "Give me the flanking frame numbers for {leaf}, not the foldout's own frame.",
                            "Look up the adjacent scan positions on either side of foldout leaf {leaf}.",
                        )
                    ),
                    Call("neighbors", leaf="{leaf}"),
                    Assistant(
                        ("Flanking frames in the {result.run}: {result.neighbors}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
