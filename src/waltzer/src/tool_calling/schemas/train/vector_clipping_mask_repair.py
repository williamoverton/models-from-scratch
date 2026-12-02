"""Keep the cutout, clipped art, and protected source distinct."""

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


def _clip(file):
    rng = Random(f"clip/editor/{file}")
    art_guide = rng.randrange(18, 29)
    mask_guide = art_guide + rng.randrange(3, 10)
    art_error = rng.choice((-8, -4, 4, 8))
    mask_error = rng.choice((-6, -3, 3, 6))
    art_off, mask_off = rng.choice(((True, False), (False, True), (True, True)))
    return (
        art_guide,
        mask_guide,
        art_error if art_off else 0,
        mask_error if mask_off else 0,
    )


def _move(errors):
    art, mask = errors
    if art and mask:
        return "none", 0
    return ("art", -art) if art else ("mask", -mask)


def _inspect(file):
    ax, mx, ae, me = _clip(file)
    part, dx = _move((ae, me))
    return {
        "art_x": ax + ae,
        "mask_x": mx + me,
        "art_guide": ax,
        "mask_guide": mx,
        "single_fix": part,
        "dx": dx,
    }


def _source(file):
    rng = Random(f"clip/source/{file}")
    return {
        "version": f"v{rng.randrange(2, 15)}",
        "source": "locked",
        "mask_type": rng.choice(("live rectangle", "editable compound path")),
    }


def _preview(file, part, dx):
    ax, mx, ae, me = _clip(file)
    ax += ae + (int(dx) if part == "art" else 0)
    mx += me + (int(dx) if part == "mask" else 0)
    # The art and rectangular crop both cross the sampled horizontal scanline.
    left, right = max(ax, mx), min(ax + 35, mx + 20)
    return {"visible_width": max(0, right - left), "unit": "px"}


def _save(file, part, dx):
    if part == "none" or (part, int(dx)) != _move(_clip(file)[2:]):
        return {"status": "not saved"}
    return {"copy": f"{file}-repair", "status": "saved"}


def _reread(copy):
    file = copy.removesuffix("-repair")
    ga, gm, ea, em = _clip(file)
    part, dx = _move((ea, em))
    original = (ga + ea, gm + em)
    # Read the saved geometry and the source geometry, not the save receipt.
    rng = Random(f"clip/reopen/{file}")
    a, m = original
    if part == "art":
        a += dx
    elif part == "mask":
        m += dx
    if rng.randrange(5) == 0:
        m += rng.choice((-2, 2))
    reopened_source = original if rng.randrange(9) else (original[0] + 1, original[1])
    return {
        "copy_x": f"{a}/{m}",
        "source_x": f"{reopened_source[0]}/{reopened_source[1]}",
        "guides": f"{ga}/{gm}",
        "original_x": f"{original[0]}/{original[1]}",
        "check": "passes"
        if (a, m) == (ga, gm) and reopened_source == original
        else "fails",
    }


def _cases(rng, count, *, repair=None):
    while count:
        file = f"{rng.choice(('awning', 'puffin', 'tile', 'kite'))}-{rng.randrange(1000, 100000)}"
        if repair is not None and _move(_clip(file)[2:])[0] != repair:
            continue
        yield {
            "file": file,
            "part": rng.choice(("art", "mask")),
            "dx": str(rng.choice((-32, -12, -6, 5, 14, 33))),
        }
        count -= 1


FILE = Parameter(("file", "drawing"))
PART = Parameter(("part", "element"))
DX = Parameter(("dx", "shift"))
REPAIR = User(
    (
        "Use the guides in {file}. If only one of the art or mask is off, fix that part in a new copy and reopen it to check both it and the original. Otherwise leave it alone.",
        "Please fix {file} only if exactly one element misses its x guide. Save a separate copy and verify both versions; don't touch the original.",
        "For {file}, make and check a repair copy only if there's a single misplaced element. Check the original stayed put too.",
    )
)


def _repair_task(part):
    inspect = Call("inspect", save_as="clip", file="{file}")
    if part == "none":
        trace = (
            REPAIR,
            inspect,
            Assistant(
                (
                    "I left it unchanged. The art is at {clip.art_x} instead of {clip.art_guide}, and the mask is at {clip.mask_x} instead of {clip.mask_guide}. Which should I move?",
                )
            ),
        )
    else:
        trace = (
            REPAIR,
            inspect,
            Call(
                "save",
                save_as="saved",
                file="{file}",
                part="{clip.single_fix}",
                dx="{clip.dx}",
            ),
            Call("reopen", copy="{saved.copy}"),
            Assistant(
                (
                    "I shifted only the {clip.single_fix} by {clip.dx} px in {saved.copy}. Verification {result.check}: copy art/mask {result.copy_x} (guides {result.guides}); original now {result.source_x} (was {result.original_x}).",
                )
            ),
        )
    return Task(f"repair-{part}", (trace,), partial(_cases, repair=part))


SCHEMA = Schema(
    id="vector_clipping_mask_repair",
    tools=(
        Tool(
            "inspect",
            ("clip_positions", "inspect_mask"),
            (
                "Read art and mask x positions and guides.",
                "Find clip offsets and any single-part fix.",
            ),
            (FILE,),
        ),
        Tool(
            "source",
            ("clip_source", "original_clip"),
            (
                "Read the locked source version and mask type.",
                "Identify the original and its clipping path type.",
            ),
            (FILE,),
        ),
        Tool(
            "preview",
            ("preview_crop", "sample_clip"),
            (
                "Dry-run an art or mask x shift; report visible width.",
                "Sample the crop after a proposed horizontal move without saving.",
            ),
            (FILE, PART, DX),
        ),
        Tool(
            "save",
            ("save_clip_copy", "duplicate_shift"),
            (
                "Copy the drawing and move just art or mask by dx px.",
                "Save a separate repair copy with one x offset changed.",
            ),
            (FILE, PART, DX),
        ),
        Tool(
            "reopen",
            ("check_clip_copy", "reopen_repair"),
            (
                "Reopen the copy and compare with guides and original positions.",
                "Verify saved crop geometry and source preservation.",
            ),
            (Parameter(("copy", "artifact")),),
        ),
    ),
    tasks=(
        Task(
            "inspect-alignment",
            (
                (
                    User(
                        (
                            "Read the x positions for the art and clip in {file}. I need the guides too, no edits.",
                            "Is the art or the mask off its guide in {file}? Just inspect.",
                            "For {file}, compare the current content and cutout positions to their guides; leave everything in place.",
                        )
                    ),
                    Call("inspect", file="{file}"),
                    Assistant(
                        (
                            "Art: {result.art_x} px, guide {result.art_guide}. Mask: {result.mask_x} px, guide {result.mask_guide}. No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "source-version",
            (
                (
                    User(
                        (
                            "Which locked source version is behind {file}, and what kind of mask does it use?",
                            "I need the original revision and its mask type for {file}, not a repair.",
                            "Identify the protected original for {file} and tell me what sort of clipping path it has.",
                        )
                    ),
                    Call("source", file="{file}"),
                    Assistant(
                        (
                            "The locked source is {result.version}; it uses a {result.mask_type} mask.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview-width",
            (
                (
                    User(
                        (
                            "Preview an x shift of {dx} px for the {part} in {file}. How wide would the visible art be? Don't save.",
                            "If only the {part} moves by {dx} px horizontally in {file}, what's the visible width? Just a dry run.",
                            "No edits yet. Sample the crop width in {file} after moving the {part} {dx} px in x.",
                        )
                    ),
                    Call("preview", file="{file}", part="{part}", dx="{dx}"),
                    Assistant(
                        (
                            "The preview shows {result.visible_width} px of visible art along the sample line. Nothing was saved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(_repair_task(part) for part in ("art", "mask", "none")),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "inspect": (direct_case, _inspect),
    "source": (direct_case, _source),
    "preview": (direct_case, _preview),
    "save": (direct_case, _save),
    "reopen": (direct_case, _reread),
}
