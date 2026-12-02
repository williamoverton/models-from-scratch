"""Plan exact-ratio crops around a protected rectangle without editing the source."""

from math import gcd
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

_RATIOS = ("1:1", "4:5", "16:9", "3:2")


def _geometry(asset):
    rng = Random(f"geometry:{asset}")
    w, h = rng.choice(((1200, 900), (960, 1280), (1440, 1080), (1080, 1080)))
    fw = rng.randrange(200, w, 80)
    fh = rng.randrange(160, h, 80)
    return w, h, rng.randrange(w - fw + 1), rng.randrange(h - fh + 1), fw, fh


def source_bounds(asset):
    w, h, x, y, fw, fh = _geometry(asset)
    return {"image": f"{w}x{h}", "focus_xywh": f"{x},{y},{fw},{fh}"}


def _origin(size, crop, start, span):
    return max(0, min(size - crop, start + (span - crop) // 2))


def crop_plan(asset, ratio):
    w, h, x, y, fw, fh = _geometry(asset)
    rw, rh = map(int, ratio.split(":"))
    divisor = gcd(rw, rh)
    rw, rh = rw // divisor, rh // divisor
    scale = min(w // rw, h // rh)
    cw, ch = rw * scale, rh * scale
    if cw < fw or ch < fh:
        return {"blocked": f"Largest crop {cw}x{ch}; protected region {fw}x{fh}"}
    rect = f"{_origin(w, cw, x, fw)},{_origin(h, ch, y, fh)},{cw},{ch}"
    return {"xywh": rect, "candidate": f"{asset}/{ratio}"}


def save_crop(candidate):
    asset, ratio = candidate.split("/")
    plan = crop_plan(asset, ratio)
    if "blocked" in plan:
        return plan["blocked"]
    return {"variant": f"crop-{asset}-{ratio}", "source_changed": False}


def _archived_rect(variant):
    rng = Random(f"crop-brief:{variant}")
    w, h = rng.choice(((800, 800), (720, 900), (960, 540)))
    return rng.randrange(20, 200), rng.randrange(30, 180), w, h


def approved_crop(variant):
    if variant.startswith("crop-"):
        return {"error": "no recorded approval"}
    return {"approved_xywh": ",".join(map(str, _archived_rect(variant)))}


def saved_crop(variant):
    if variant.startswith("crop-"):
        asset, ratio = variant.removeprefix("crop-").rsplit("-", 1)
        plan = crop_plan(asset, ratio)
        if "blocked" in plan:
            return plan["blocked"]
        return {"stored_xywh": plan["xywh"]}

    x, y, w, h = _archived_rect(variant)
    x += Random(f"stored-viewport:{variant}").choice((0, 0, -12, 16))
    return {"stored_xywh": f"{x},{y},{w},{h}"}


def _crop_cases(rng, count, fits=None):
    while count:
        asset = f"img-{rng.randrange(16**6):06x}"
        ratio = rng.choice(_RATIOS)
        plan = crop_plan(asset, ratio)
        if fits is None or ("candidate" in plan) == fits:
            yield {"asset": asset, "ratio": ratio}
            count -= 1


def _fit_cases(rng, count):
    yield from _crop_cases(rng, count, True)


def _blocked_cases(rng, count):
    yield from _crop_cases(rng, count, False)


def _audit(rng, count, matches):
    while count:
        variant = f"cut-{rng.randrange(16**6):06x}"
        if (
            saved_crop(variant)["stored_xywh"]
            == approved_crop(variant)["approved_xywh"]
        ) == matches:
            yield {"variant": variant}
            count -= 1


def _matching(rng, count):
    yield from _audit(rng, count, True)


def _shifted(rng, count):
    yield from _audit(rng, count, False)


_ASSET = Parameter(("asset", "image_id"))
_VARIANT = Parameter(("variant", "crop_id"))
_PLAN = Call("plan", save_as="plan", asset="{asset}", ratio="{ratio}")
_SAVE = User(
    (
        "Save a new {ratio} crop of {asset} only if it keeps the whole protected region. Leave the source alone.",
        "Make a separate {ratio} variant from {asset} if none of its marked subject gets clipped. Otherwise skip it.",
        "For {asset}, create a non-destructive {ratio} crop only when it contains the full focal box.",
    )
)
_PREVIEW = User(
    (
        "Would a {ratio} crop of {asset} keep the marked focus? Preview only.",
        "Check crop geometry for {asset} at {ratio}; don't save anything.",
        "Preview a focal-safe {ratio} crop of {asset}, if possible.",
    )
)
_AUDIT = User(
    (
        "Does saved crop {variant} match its approved viewport exactly? Don't alter it.",
        "For {variant}, compare the saved crop rectangle with the approved brief.",
        "Was the approved crop box saved for {variant}, or did it shift?",
    )
)
_AUDIT_CALLS = (
    Call("saved", save_as="stored", variant="{variant}"),
    Call("brief", save_as="brief", variant="{variant}"),
)

SCHEMA = Schema(
    id="image_crop_focal_point_revision",
    offer_all_tools=True,
    tools=(
        Tool(
            "bounds",
            ("inspect_image_bounds", "read_focal_region"),
            (
                "Read image size and protected box.",
                "Get source dimensions and focal rectangle.",
            ),
            (_ASSET,),
        ),
        Tool(
            "plan",
            ("preview_protected_crop", "plan_focal_crop"),
            (
                "Plan the largest exact-ratio crop containing the focus; no save.",
                "Return a focal-safe crop candidate or a fit failure.",
            ),
            (_ASSET, Parameter(("ratio", "aspect"))),
        ),
        Tool(
            "save",
            ("save_crop_variant", "create_crop_copy"),
            (
                "Save a planned candidate as a variant only.",
                "Create a separate crop from a candidate ID.",
            ),
            (Parameter(("candidate", "plan_id")),),
        ),
        Tool(
            "saved",
            ("read_crop_variant", "inspect_saved_viewport"),
            (
                "Read the stored crop rectangle.",
                "Inspect the actual viewport on a saved crop.",
            ),
            (_VARIANT,),
        ),
        Tool(
            "brief",
            ("read_approved_crop", "get_crop_brief"),
            (
                "Read the approved viewport for a variant.",
                "Retrieve the signed-off crop rectangle.",
            ),
            (_VARIANT,),
        ),
    ),
    tasks=(
        Task(
            "save_focal_crop",
            (
                (
                    _SAVE,
                    _PLAN,
                    Call("save", candidate="{plan.candidate}"),
                    Assistant(("Saved {result.variant}; the source was not changed.",)),
                ),
            ),
            _fit_cases,
        ),
        Task(
            "blocked_focal_crop",
            (
                (
                    _SAVE,
                    _PLAN,
                    Assistant(
                        (
                            "No variant saved. {plan.blocked}; the full region won't fit.",
                        )
                    ),
                ),
            ),
            _blocked_cases,
        ),
        Task(
            "preview_crop",
            (
                (
                    _PREVIEW,
                    _PLAN,
                    Assistant(
                        ("Yes. Crop box (x,y,w,h): {plan.xywh}. Nothing saved.",)
                    ),
                ),
            ),
            _fit_cases,
        ),
        Task(
            "preview_crop_unavailable",
            (
                (
                    _PREVIEW,
                    _PLAN,
                    Assistant(("No. {plan.blocked}; the full region won't fit.",)),
                ),
            ),
            _blocked_cases,
        ),
        Task(
            "missing_crop_direction",
            (
                (
                    User(
                        (
                            "Can you crop {asset} better? I haven't picked the format.",
                            "Take a look at cropping {asset}. I'm undecided on the ratio.",
                            "Before I choose an aspect ratio, what area of {asset} needs protecting?",
                        )
                    ),
                    Call("bounds", asset="{asset}"),
                    Assistant(
                        (
                            "{result.image}; protected box (x,y,w,h): {result.focus_xywh}. What ratio should I use? Nothing was saved.",
                        )
                    ),
                ),
            ),
            _crop_cases,
        ),
        Task(
            "approved_crop_matches",
            (
                (
                    _AUDIT,
                    *_AUDIT_CALLS,
                    Assistant(("Yes. Both rectangles are {stored.stored_xywh}.",)),
                ),
            ),
            _matching,
        ),
        Task(
            "approved_crop_moved",
            (
                (
                    _AUDIT,
                    *_AUDIT_CALLS,
                    Assistant(
                        (
                            "No. Saved {stored.stored_xywh}; approved {brief.approved_xywh}. No change made.",
                        )
                    ),
                ),
            ),
            _shifted,
        ),
    ),
)

SIMULATIONS = {
    "bounds": (direct_case, source_bounds),
    "plan": (direct_case, crop_plan),
    "save": (direct_case, save_crop),
    "saved": (direct_case, saved_crop),
    "brief": (direct_case, approved_crop),
}
