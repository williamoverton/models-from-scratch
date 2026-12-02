"""Distinguish attaching a color label from transforming encoded raster values."""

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

_PROFILES = ("sRGB", "Display P3")
# Linear-light RGB matrices keyed by the exact source and target profiles.
_MATRICES = {
    ("Display P3", "sRGB"): (
        (1.22494, -0.22494, 0),
        (-0.04206, 1.04206, 0),
        (-0.01964, -0.07864, 1.09828),
    ),
    ("sRGB", "Display P3"): (
        (0.82246, 0.17754, 0),
        (0.03319, 0.96681, 0),
        (0.01708, 0.07240, 0.91052),
    ),
}


def _raster(image):
    rng = Random(f"profile-raster:{image}")
    return rng.choice((*_PROFILES, "untagged")), tuple(
        rng.randrange(24, 232) for _ in range(3)
    )


def embedded_profile(image):
    return {"tag": _raster(image)[0]}


def color_manifest(image):
    return {
        "encoding": Random(f"production-notes:{image}").choice(
            (*_PROFILES, "undocumented")
        )
    }


def attach_profile(image, profile):
    tag, _ = _raster(image)
    if tag != "untagged":
        return {"refused": f"Already tagged {tag}"}
    return {"tag": profile, "rgb_changed": False}


def _linear(v):
    v /= 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _encoded(v):
    v = max(0, min(1, v))
    return round(
        255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)
    )


def _transform_sample(image, source, target, *, require_embedded):
    if source not in _PROFILES or target not in _PROFILES:
        return {"refused": "Unsupported color profile pair"}
    tag, rgb = _raster(image)
    if require_embedded and tag != source:
        return {"refused": "No matching embedded source"}
    if source == target:
        out = rgb
    else:
        matrix = _MATRICES.get((source, target))
        if matrix is None:
            return {"refused": "Unsupported color profile pair"}
        linear = tuple(map(_linear, rgb))
        out = tuple(_encoded(sum(a * b for a, b in zip(row, linear))) for row in matrix)
    return {"before": ",".join(map(str, rgb)), "after": ",".join(map(str, out))}


def proof_transform(image, source, target):
    return _transform_sample(image, source, target, require_embedded=False)


def convert_profile(image, source, target):
    proof = _transform_sample(image, source, target, require_embedded=True)
    if "refused" in proof:
        return proof
    return {
        "copy": f"{image}-converted",
        "tag": target,
        "sample": f"{proof['before']} → {proof['after']}",
    }


def _cases(rng, count, group=None):
    while count:
        image = f"r-{rng.randrange(16**6):06x}"
        source, target = rng.sample(_PROFILES, 2)
        tag = embedded_profile(image)["tag"]
        declared = color_manifest(image)["encoding"]
        if group is None or group in (
            "untagged" if tag == "untagged" else "tagged",
            "already"
            if tag == target
            else "convert"
            if tag in _PROFILES
            else "unknown",
            "matches"
            if tag == declared
            else "differs"
            if declared in _PROFILES
            else "no_manifest",
        ):
            yield {"image": image, "source": source, "target": target}
            count -= 1


def _group(group):
    def cases(rng, count):
        yield from _cases(rng, count, group)

    return cases


_IMAGE = Parameter(("image", "raster_id"))
_SOURCE = Parameter(("source", "from_profile"))
_TARGET = Parameter(("target", "to_profile"))
_TAG = Call("tag", save_as="tag", image="{image}")
_ASSIGN = User(
    (
        "I know the RGB in {image} is {target}. Assign that profile only if untagged; don't change pixels.",
        "If {image} has no profile, label its current RGB as {target}; do not convert it.",
        "Tag untagged {image} with {target} without touching sample values. Keep any existing tag.",
    )
)
_CONVERT = User(
    (
        "Make a converted {target} copy of {image} only if it has a different embedded profile. Don't guess the source.",
        "Convert {image} to {target} in a new copy if its source is known and different. Never just retag it.",
        "I need {image} in {target}. Make a converted copy only if its embedded profile is known and differs.",
    )
)
_COMPARE = User(
    (
        "Does the embedded profile of {image} agree with the documented RGB encoding? Check only.",
        "Compare the color manifest and actual ICC tag for {image}; don't change either.",
        "Tell me whether {image}'s embedded color tag matches the production notes.",
    )
)
_COMPARE_CALLS = (Call("manifest", save_as="manifest", image="{image}"), _TAG)

SCHEMA = Schema(
    id="color_profile_assignment_conversion",
    offer_all_tools=True,
    tools=(
        Tool(
            "tag",
            ("read_embedded_icc", "inspect_color_tag"),
            (
                "Read the raster's embedded ICC tag.",
                "Report which profile is embedded, or untagged.",
            ),
            (_IMAGE,),
        ),
        Tool(
            "manifest",
            ("read_encoding_manifest", "get_color_notes"),
            (
                "Read the separately documented RGB encoding.",
                "Look up production's declared encoding.",
            ),
            (_IMAGE,),
        ),
        Tool(
            "assign",
            ("assign_icc", "attach_color_label"),
            (
                "Attach a tag to an untagged raster; keep RGB values.",
                "Label untagged RGB without conversion.",
            ),
            (_IMAGE, Parameter(("profile", "icc_label"))),
        ),
        Tool(
            "convert",
            ("convert_color_copy", "transform_profile_copy"),
            (
                "Convert between sRGB and Display P3 using the embedded source; write a tagged copy.",
                "Use the embedded sRGB or Display P3 source to write a converted copy.",
            ),
            (_IMAGE, _SOURCE, _TARGET),
        ),
        Tool(
            "proof",
            ("proof_color_transform", "preview_profile_sample"),
            (
                "Preview RGB under explicitly named sRGB or Display P3 profiles; no save.",
                "Show sample RGB for a hypothetical sRGB or Display P3 transform.",
            ),
            (_IMAGE, _SOURCE, _TARGET),
        ),
    ),
    tasks=(
        Task(
            "assign_untagged",
            (
                (
                    _ASSIGN,
                    _TAG,
                    Call("assign", image="{image}", profile="{target}"),
                    Assistant(("Assigned {result.tag}; RGB values were unchanged.",)),
                ),
            ),
            _group("untagged"),
        ),
        Task(
            "preserve_existing_tag",
            (
                (
                    _ASSIGN,
                    _TAG,
                    Assistant(
                        ("{image} already has {tag.tag} embedded. I left it alone.",)
                    ),
                ),
            ),
            _group("tagged"),
        ),
        Task(
            "convert_known_source",
            (
                (
                    _CONVERT,
                    _TAG,
                    Call(
                        "convert",
                        image="{image}",
                        source="{tag.tag}",
                        target="{target}",
                    ),
                    Assistant(
                        (
                            "Created {result.copy}, tagged {result.tag}. Sample RGB: {result.sample}.",
                        )
                    ),
                ),
            ),
            _group("convert"),
        ),
        Task(
            "warn_unknown_source",
            (
                (
                    _CONVERT,
                    _TAG,
                    Assistant(
                        (
                            "{image} is untagged. I didn't guess the source or make a copy; I need the original RGB encoding.",
                        )
                    ),
                ),
            ),
            _group("unknown"),
        ),
        Task(
            "skip_target_already_embedded",
            (
                (
                    _CONVERT,
                    _TAG,
                    Assistant(
                        (
                            "{image} is already tagged {tag.tag}; no conversion or copy needed.",
                        )
                    ),
                ),
            ),
            _group("already"),
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "Proof {image} from {source} to {target}. Show sample values without saving.",
                            "What happens to a sample in {image} if interpreted as {source} then converted to {target}?",
                            "Preview the RGB transform for {image}: assume {source}, output {target}, no write.",
                        )
                    ),
                    Call(
                        "proof", image="{image}", source="{source}", target="{target}"
                    ),
                    Assistant(
                        (
                            "Sample RGB: {result.before} → {result.after}. Nothing saved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "confirm_color_tag",
            ((_COMPARE, *_COMPARE_CALLS, Assistant(("They agree on {tag.tag}.",))),),
            _group("matches"),
        ),
        Task(
            "flag_color_tag_disagreement",
            (
                (
                    _COMPARE,
                    *_COMPARE_CALLS,
                    Assistant(
                        (
                            "The file shows {tag.tag}; the manifest says {manifest.encoding}. They don't agree. No change made.",
                        )
                    ),
                ),
            ),
            _group("differs"),
        ),
        Task(
            "no_manifest_to_verify",
            (
                (
                    _COMPARE,
                    *_COMPARE_CALLS,
                    Assistant(
                        (
                            "The file shows {tag.tag}, but the encoding is undocumented. I can't verify agreement.",
                        )
                    ),
                ),
            ),
            _group("no_manifest"),
        ),
    ),
)

SIMULATIONS = {
    "tag": (direct_case, embedded_profile),
    "manifest": (direct_case, color_manifest),
    "assign": (direct_case, attach_profile),
    "convert": (direct_case, convert_profile),
    "proof": (direct_case, proof_transform),
}
