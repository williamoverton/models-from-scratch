"""Distinguish negative image polarity from differences in a tile's ornament."""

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


BRANCHES = (
    "negative_match",
    "negative_difference",
    "direct_match",
    "direct_difference",
    "no_control",
    "no_overlap",
)
MOTIFS = (
    "five petals",
    "seven petals",
    "linked rings",
    "split palmette",
    "forked vine",
    "paired buds",
)
ZONES = ("inner band", "corner panel", "outer band", "central panel", "rim cartouche")


def _records():
    rng = Random(54083)
    keys = iter(rng.sample(range(1000, 10000), len(BRANCHES) * 224))
    records = {}
    for branch in BRANCHES:
        for _ in range(224):
            zone = rng.choice(ZONES)
            reference = rng.choice(MOTIFS)
            different = branch.endswith("difference") or (
                branch == "no_control" and rng.choice((True, False))
            )
            candidate = (
                rng.choice([m for m in MOTIFS if m != reference])
                if different
                else reference
            )
            dark, light = rng.choice((31, 42, 54, 63)), rng.choice((187, 201, 214, 230))
            if branch == "no_control":
                control = {"status": "no labeled tones"}
            elif branch.startswith("direct") or (
                branch == "no_overlap" and rng.choice((True, False))
            ):
                control = {"known_dark": dark, "known_light": light, "zone": zone}
            else:
                control = {"known_dark": light, "known_light": dark, "zone": zone}
            features = (
                {
                    "status": rng.choice(
                        ("anchor not shared", "candidate obscured", "reference cropped")
                    )
                }
                if branch == "no_overlap"
                else {"reference": reference, "candidate": candidate}
            )
            records[f"NP-{next(keys)}"] = {
                "zone": zone,
                "control": control,
                "features": features,
                "claim": rng.choice(
                    (
                        "awaiting review",
                        "older impression note is unverified",
                        "none filed",
                    )
                ),
            }
    return records


RECORDS = _records()


def _control(ref):
    return RECORDS[ref]["control"]


def _motifs(ref, zone):
    row = RECORDS[ref]
    return row["features"] if zone == row["zone"] else {"status": "no registered patch"}


def _claim(ref):
    return {"current": RECORDS[ref]["claim"]}


def _reference(ref):
    return {"zone": RECORDS[ref]["zone"], "basis": "registered face landmark"}


def _branch(ref):
    control = _control(ref)
    if "status" in control:
        return "no_control"
    motifs = _motifs(ref, control["zone"])
    if "status" in motifs:
        return "no_overlap"
    negative = control["known_dark"] > control["known_light"]
    match = motifs["reference"] == motifs["candidate"]
    return ("negative" if negative else "direct") + (
        "_match" if match else "_difference"
    )


def _file(ref, zone):
    if _branch(ref) != "negative_match" or _control(ref)["zone"] != zone:
        return {"status": "refused"}
    return {"negative_impression_zone": zone}


def _cases(rng, count, *, branch=None):
    refs = [ref for ref in RECORDS if branch is None or _branch(ref) in branch]
    yield from (
        {"ref": ref, "zone": RECORDS[ref]["zone"]} for ref in rng.sample(refs, count)
    )


REQUEST = User(
    (
        "For {ref}, file a patch-level negative-impression claim only if the labeled tone control shows reversal and the same aligned motif is visible in both. Otherwise explain; don't file it.",
        "Is the difference on {ref} just negative imaging? Add that claim for the inspected patch only if the tone control is inverted and the aligned motifs agree.",
        "Check the tone control and the local ornament for {ref}. File a negative-impression annotation only for proven inversion with a matching motif at the registered patch.",
    )
)


def _review(branch, reply):
    trace = [REQUEST, Call("control", ref="{ref}", save_as="tones")]
    zone = "{tones.zone}"
    if branch == "no_control":
        trace.append(Call("reference", ref="{ref}", save_as="registered"))
        zone = "{registered.zone}"
    trace.append(Call("motifs", ref="{ref}", zone=zone, save_as="shape"))
    if branch == "negative_match":
        trace.append(Call("file", ref="{ref}", zone="{tones.zone}"))
    return Task(
        branch, ((*trace, Assistant((reply,))),), partial(_cases, branch=(branch,))
    )


def _read(task, tool, prompts, reply, *, branch=None, **arguments):
    return Task(
        task,
        ((User(prompts), Call(tool, ref="{ref}", **arguments), Assistant((reply,))),),
        partial(_cases, branch=branch),
    )


COMPARE = (
    "For {ref}, read the visible motif in both views of the {zone}. Don't make a tone or catalog claim.",
    "What shapes are actually readable in the {zone} on both views of {ref}? No edits.",
    "Compare the ornament geometry for {ref} at the {zone}, without judging image polarity.",
)

REF = Parameter(("ref", "comparison_id"))
ZONE = Parameter(("zone", "ornament_patch"))
SCHEMA = Schema(
    id="tile_rubbing_negative_impression_claim",
    offer_all_tools=True,
    tools=(
        Tool(
            "control",
            ("read_tone_control", "scan_swatches"),
            (
                "Get pixel brightness of labeled dark and light control swatches.",
                "Read the polarity control; higher brightness is lighter.",
            ),
            (REF,),
        ),
        Tool(
            "motifs",
            ("compare_patch_ornament", "read_aligned_shapes"),
            (
                "Read motif geometry in two registered views, independent of tone.",
                "Get reference and candidate ornament readings, or why they cannot be aligned.",
            ),
            (REF, ZONE),
        ),
        Tool(
            "reference",
            ("find_reference_patch", "reference_register"),
            (
                "Find the nominated reference patch and registration basis.",
                "Read the reference patch index, not the comparison.",
            ),
            (REF,),
        ),
        Tool(
            "claim",
            ("read_impression_claim", "current_catalog_claim"),
            (
                "Read the current impression claim without editing it.",
                "Fetch the existing catalog claim status.",
            ),
            (REF,),
        ),
        Tool(
            "file",
            ("file_patch_negative", "annotate_negative_impression"),
            (
                "File a negative-impression claim for one patch only.",
                "Save verified inversion with matching ornament, scoped to the inspected patch.",
            ),
            (REF, ZONE),
        ),
    ),
    tasks=(
        _review(
            "negative_match",
            "The swatches are inverted and both readings show {shape.reference}. I filed the negative-impression claim for the {result.negative_impression_zone} only.",
        ),
        _review(
            "negative_difference",
            "The swatches are inverted, but {shape.reference} and {shape.candidate} are different motifs in the aligned patch. I didn't file a reversal-only claim.",
        ),
        _review(
            "direct_match",
            "Both show {shape.reference}, but the known dark swatch remains darker. I didn't file a negative-impression claim.",
        ),
        _review(
            "direct_difference",
            "The control shows normal polarity. {shape.reference} versus {shape.candidate} is a genuine difference in the aligned patch. Nothing filed.",
        ),
        _review(
            "no_control",
            "At the {registered.zone}, the reference shows {shape.reference} and the candidate shows {shape.candidate}. There are no labeled tones to establish polarity, so I didn't file a negative-impression claim.",
        ),
        _review(
            "no_overlap",
            "The motif comparison is unavailable: {shape.status}. A tone check alone can't show whether the same ornament is present. Nothing filed.",
        ),
        _read(
            "get_reference",
            "reference",
            (
                "Which patch is registered as the reference for {ref}, and on what basis?",
                "Look up the nominated reference patch for {ref}, without comparing impressions.",
                "For {ref}, give me the reference register entry, not a claim verdict.",
            ),
            "The registered reference is the {result.zone}, based on a {result.basis}.",
        ),
        _read(
            "get_claim",
            "claim",
            (
                "Is there an impression claim already on file for {ref}? Read it without editing.",
                "What does the current claim record for {ref} say? No reanalysis needed.",
                "Pull the existing catalog claim status for {ref}; don't file anything.",
            ),
            "Current impression claim status: {result.current}.",
        ),
        _read(
            "compare_readable",
            "motifs",
            COMPARE,
            "At the aligned patch, the reference shows {result.reference} and the candidate shows {result.candidate}.",
            branch=tuple(b for b in BRANCHES if b != "no_overlap"),
            zone="{zone}",
        ),
        _read(
            "compare_unavailable",
            "motifs",
            COMPARE,
            "There isn't a usable comparison for that patch: {result.status}.",
            branch=("no_overlap",),
            zone="{zone}",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("control", _control),
        ("motifs", _motifs),
        ("reference", _reference),
        ("claim", _claim),
        ("file", _file),
    )
}
