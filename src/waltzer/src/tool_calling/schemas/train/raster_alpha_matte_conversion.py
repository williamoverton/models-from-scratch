"""Convert linear RGBA representations or flatten against an explicitly chosen matte."""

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

_MODES = ("straight", "premultiplied")
_MATTES = ("#20304A", "#B29278", "#000000", "#D6E4A1")


def _csv(values):
    return ",".join(map(str, values))


def _rgba(image):
    rng = Random(f"linear-rgba:{image}")
    mode = rng.choice(_MODES)
    rgb = tuple(rng.randrange(256) for _ in range(3))
    a = rng.choice((0, 64, 112, 160, 224, 255))
    if mode == "premultiplied":
        rgb = tuple(round(v * a / 255) for v in rgb)
    return mode, rgb, a


def alpha_layout(image):
    return {"mode": _rgba(image)[0]}


def convert_alpha(image, source, target):
    mode, rgb, a = _rgba(image)
    if mode != source:
        return {"refused": "Source representation does not match"}
    if target not in _MODES:
        return {"refused": "Unsupported target alpha representation"}
    if mode != target:
        if target == "premultiplied":
            rgb = tuple(round(v * a / 255) for v in rgb)
        else:
            rgb = tuple(min(255, round(v * 255 / a)) if a else 0 for v in rgb)
    return {"copy": f"{image}-{target}", "sample_rgba": _csv((*rgb, a))}


def composite_matte(image, source, matte):
    mode, rgb, a = _rgba(image)
    if mode != source:
        return {"refused": "Source representation does not match"}
    bg = tuple(int(matte[i : i + 2], 16) for i in (1, 3, 5))
    src = tuple(v * a / 255 for v in rgb) if mode == "straight" else rgb
    out = tuple(min(255, round(v + b * (255 - a) / 255)) for v, b in zip(src, bg))
    return {"copy": f"{image}-opaque", "sample_rgb": _csv(out)}


def _specimen(export):
    rng = Random(f"alpha-delivery-sheet:{export}")
    return rng.choice(_MATTES), tuple(rng.randrange(12, 244) for _ in range(3))


def matte_spec(export):
    matte, rgb = _specimen(export)
    return {"matte": matte, "expected_rgb": _csv(rgb)}


def pixel_probe(export):
    _, (r, g, b) = _specimen(export)
    issue = Random(f"decoded-delivery:{export}").choice(
        ("none", "none", "rgb", "alpha")
    )
    pixel = (
        (r - 8, g, b)
        if issue == "rgb"
        else (r, g, b, 216)
        if issue == "alpha"
        else (r, g, b)
    )
    return {"read_pixel": _csv(pixel), "channels": "RGBA" if len(pixel) == 4 else "RGB"}


def _cases(rng, count, group=None):
    while count:
        image = f"px-{rng.randrange(16**6):06x}"
        export = f"out-{rng.randrange(16**6):06x}"
        target = rng.choice(_MODES)
        matte = rng.choice(_MATTES)
        probe = pixel_probe(export)
        if group is None or group in (
            "same" if target == alpha_layout(image)["mode"] else "change",
            "leak"
            if probe["channels"] == "RGBA"
            else "match"
            if probe["read_pixel"] == matte_spec(export)["expected_rgb"]
            else "drift",
        ):
            yield {"image": image, "export": export, "target": target, "matte": matte}
            count -= 1


def _group(group):
    def cases(rng, count):
        yield from _cases(rng, count, group)

    return cases


_IMAGE = Parameter(("image", "raster_id"))
_EXPORT = Parameter(("export", "delivery_id"))
_SOURCE = Parameter(("source", "input_alpha"))
_READ = Call("layout", save_as="layout", image="{image}")
_CONVERT = User(
    (
        "Give me a transparency-preserving {target} copy of {image} if its alpha format needs changing.",
        "Keep transparency in {image}. Convert its alpha to {target} in a new copy only if it differs.",
        "Needs {target} alpha for {image}; if it isn't already that, make a converted copy. No matte.",
    )
)
_AUDIT = User(
    (
        "Check that {export} has only RGB and its edge sample matches the delivery specification.",
        "Does {export} pass the specified edge pixel and no-alpha checks? Don't edit it.",
        "Read the edge of {export} and compare it with the opaque RGB proof; no changes.",
    )
)
_PROBE = Call("probe", save_as="probe", export="{export}")
_SPEC = Call("spec", save_as="spec", export="{export}")

SCHEMA = Schema(
    id="raster_alpha_matte_conversion",
    offer_all_tools=True,
    tools=(
        Tool(
            "layout",
            ("read_alpha_layout", "inspect_alpha_storage"),
            (
                "Read straight or premultiplied storage mode.",
                "Get the raster's alpha encoding.",
            ),
            (_IMAGE,),
        ),
        Tool(
            "convert",
            ("convert_alpha_copy", "rewrite_alpha_encoding"),
            (
                "Change alpha representation in a copy; retain alpha.",
                "Convert linear RGBA storage without flattening.",
            ),
            (_IMAGE, _SOURCE, Parameter(("target", "output_alpha"))),
        ),
        Tool(
            "matte",
            ("flatten_with_matte", "composite_opaque_copy"),
            (
                "Write an RGB copy using the specified linear RGB hex matte.",
                "Composite to opaque RGB against an explicit linear hex background.",
            ),
            (_IMAGE, _SOURCE, Parameter(("matte", "background_hex"))),
        ),
        Tool(
            "probe",
            ("probe_delivered_edge", "read_export_edge_pixel"),
            (
                "Decode the delivered edge pixel and channel layout.",
                "Read actual edge RGB(A) and channels.",
            ),
            (_EXPORT,),
        ),
        Tool(
            "spec",
            ("read_matte_delivery_spec", "get_opaque_edge_proof"),
            (
                "Fetch the approved matte and expected edge RGB.",
                "Read the independent delivery proof.",
            ),
            (_EXPORT,),
        ),
    ),
    tasks=(
        Task(
            "convert_alpha_representation",
            (
                (
                    _CONVERT,
                    _READ,
                    Call(
                        "convert",
                        image="{image}",
                        source="{layout.mode}",
                        target="{target}",
                    ),
                    Assistant(
                        (
                            "Created {result.copy}; sample RGBA {result.sample_rgba}. Alpha was retained.",
                        )
                    ),
                ),
            ),
            _group("change"),
        ),
        Task(
            "skip_current_representation",
            (
                (
                    _CONVERT,
                    _READ,
                    Assistant(
                        ("{image} already uses {layout.mode} alpha. No copy needed.",)
                    ),
                ),
            ),
            _group("same"),
        ),
        Task(
            "flatten_chosen_matte",
            (
                (
                    User(
                        (
                            "Make an opaque copy of {image} against linear RGB {matte}.",
                            "Flatten {image} in a separate RGB copy using linear hex {matte} as the background.",
                            "Use matte {matte} (linear RGB) to make an alpha-free copy of {image}.",
                        )
                    ),
                    _READ,
                    Call(
                        "matte",
                        image="{image}",
                        source="{layout.mode}",
                        matte="{matte}",
                    ),
                    Assistant(
                        (
                            "Created opaque {result.copy} using {matte}; sample RGB {result.sample_rgb}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "ask_for_missing_matte",
            (
                (
                    User(
                        (
                            "Make an opaque copy of {image}, but I haven't settled on a background color.",
                            "I want to flatten {image}. I don't know what color should go behind it yet.",
                            "Look at {image} for an RGB export. I've not picked the matte.",
                        )
                    ),
                    _READ,
                    Assistant(
                        (
                            "{image} uses {layout.mode} alpha. Which matte color should I use? No copy made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "report_matte_spec",
            (
                (
                    User(
                        (
                            "What matte and edge RGB are specified for {export}?",
                            "Read the approved matte and edge sample for {export}, not the delivered file.",
                            "Get the proof values for {export}: background and expected edge RGB.",
                        )
                    ),
                    _SPEC,
                    Assistant(
                        ("Matte {spec.matte}; expected edge RGB {spec.expected_rgb}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "confirm_opaque_edge",
            (
                (
                    _AUDIT,
                    _PROBE,
                    _SPEC,
                    Assistant(
                        ("Pass: RGB only, and the edge matches at {probe.read_pixel}.",)
                    ),
                ),
            ),
            _group("match"),
        ),
        Task(
            "flag_retained_alpha",
            (
                (
                    _AUDIT,
                    _PROBE,
                    _SPEC,
                    Assistant(
                        (
                            "Fail: decoded {probe.channels} ({probe.read_pixel}), not the required RGB ({spec.expected_rgb}).",
                        )
                    ),
                ),
            ),
            _group("leak"),
        ),
        Task(
            "flag_edge_drift",
            (
                (
                    _AUDIT,
                    _PROBE,
                    _SPEC,
                    Assistant(
                        (
                            "The file is RGB only, but the edge is {probe.read_pixel}; expected {spec.expected_rgb}.",
                        )
                    ),
                ),
            ),
            _group("drift"),
        ),
    ),
)

SIMULATIONS = {
    "layout": (direct_case, alpha_layout),
    "convert": (direct_case, convert_alpha),
    "matte": (direct_case, composite_matte),
    "probe": (direct_case, pixel_probe),
    "spec": (direct_case, matte_spec),
}
