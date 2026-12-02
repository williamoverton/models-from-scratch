"""Keep backdrop-dependent appearance distinct from a transparent export."""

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


def _scene(file):
    rng = Random(f"blend/layers/{file}")
    mode, scope = rng.choice(
        (
            ("normal", "none"),
            ("multiply", "inside"),
            ("screen", "inside"),
            ("multiply", "outside"),
            ("screen", "outside"),
        )
    )
    return mode, scope, rng.randrange(76, 158), rng.randrange(96, 182)


def _dependency(file):
    mode, scope, _, _ = _scene(file)
    return {"blend": mode, "backdrop": scope}


def _blend(mode, ink, base):
    if mode == "multiply":
        return round(ink * base / 255)
    if mode == "screen":
        return 255 - round((255 - ink) * (255 - base) / 255)
    return ink


def _samples(file):
    mode, scope, ink, base = _scene(file)
    composited = _blend(mode, ink, base)
    return {
        "isolated": ink if scope == "outside" else composited,
        "composited": composited,
    }


def _preset(file):
    rng = Random(f"blend/presets/{file}")
    return {
        "alpha_format": rng.choice(("PNG", "WebP")),
        "opaque_format": rng.choice(("PNG", "JPEG")),
        "working_profile": rng.choice(("sRGB", "Display P3")),
    }


def _export(file, mode):
    if mode == "isolated" and _scene(file)[1] == "outside":
        return {"status": "appearance depends on outside backdrop"}
    return {"proof": f"{file}-{mode}", "status": "exported"}


def _verify(proof):
    file, mode = proof.rsplit("-", 1)
    expected_tone = _samples(file)[mode]
    expected_alpha = 0 if mode == "isolated" else 255
    # Inspect the output sample and empty-margin alpha, and compare the project
    # digest in the editor with its baseline. Export receipt carries none of this.
    rng = Random(f"blend/reader/{proof}")
    blend, scope, ink, backdrop = _scene(file)
    if rng.randrange(13) == 0:
        blend = "normal"  # Reader found an export with the blend dropped.
    tone = (
        ink
        if mode == "isolated" and scope == "outside"
        else _blend(blend, ink, backdrop)
    )
    alpha = 255 if rng.randrange(7) == 0 or mode == "composited" else 0
    before_digest = Random(f"blend/source/{file}").getrandbits(64)
    after_digest = before_digest ^ (1 if rng.randrange(17) == 0 else 0)
    source_matches = after_digest == before_digest
    return {
        "sample": f"{tone}/{alpha}",
        "expected": f"{expected_tone}/{expected_alpha}",
        "source": "unchanged" if source_matches else "different",
        "check": "passes"
        if (tone, alpha, source_matches) == (expected_tone, expected_alpha, True)
        else "fails",
    }


def _cases(rng, count, *, external=None):
    while count:
        file = f"{rng.choice(('lagoon', 'orchard', 'mist', 'paper'))}-{rng.randrange(1000, 100000)}"
        if external is not None and (_scene(file)[1] == "outside") != external:
            continue
        yield {"file": file}
        count -= 1


FILE = Parameter(("file", "illustration"))
MODE = Parameter(("mode", "render_mode"))
ALPHA = User(
    (
        "Export a transparent proof from {file} only if it preserves the layer appearance without its outside backdrop. Verify the proof if made; don't edit the project.",
        "I need the layer appearance in {file} on alpha. Only export and verify it if removing the outside backdrop won't change the look. Otherwise just explain.",
        "For {file}, check whether the layer can keep its look in a transparent export. If it can, make and check a separate proof; if not, don't export anything.",
    )
)
PROOF_REPLY = Assistant(
    (
        "Exported {saved.proof}; verification {result.check}. Sample tone/margin alpha: {result.sample} (expected {result.expected}). Working project: {result.source}.",
    )
)


SCHEMA = Schema(
    id="illustration_layer_blend_isolation",
    tools=(
        Tool(
            "dependency",
            ("blend_stack", "inspect_backdrop"),
            (
                "Read blend mode and backdrop scope: inside, outside or none.",
                "Find whether the selected group blends with anything outside it.",
            ),
            (FILE,),
        ),
        Tool(
            "sample",
            ("blend_preview", "sample_two_renders"),
            (
                "Compare isolated and composited proof tones without exporting.",
                "Read the same 8-bit tone in both preview modes.",
            ),
            (FILE,),
        ),
        Tool(
            "preset",
            ("proof_presets", "render_file_options"),
            (
                "Read proof formats and working color profile.",
                "List transparent and opaque presets for the illustration.",
            ),
            (FILE,),
        ),
        Tool(
            "export",
            ("export_blend_proof", "save_layer_render"),
            (
                "Save a separate isolated or composited proof, not an edit.",
                "Render a proof: isolated is transparent; composited includes the backdrop.",
            ),
            (FILE, MODE),
        ),
        Tool(
            "verify",
            ("inspect_render_file", "verify_layer_proof"),
            (
                "Read saved tone and margin alpha; check the project digest.",
                "Verify saved proof pixels and whether the source changed.",
            ),
            (Parameter(("proof", "render")),),
        ),
    ),
    tasks=(
        Task(
            "explain-dependency",
            (
                (
                    User(
                        (
                            "Which blend mode does {file} use, and is the backdrop it needs inside the selected group?",
                            "Check for an outside-group blend dependency in {file}; no export.",
                            "Read the layer blend mode and backdrop scope for {file} without changing it.",
                        )
                    ),
                    Call("dependency", file="{file}"),
                    Assistant(
                        (
                            "The blend mode is {result.blend}; backdrop dependency scope: {result.backdrop}. No export was made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare-proof-tones",
            (
                (
                    User(
                        (
                            "Compare the same sample tone in isolated and composited previews of {file}; no files please.",
                            "For {file}, what does the tone sample read with and without the outside backdrop in preview?",
                            "Sample an isolated preview and a composited preview for {file}. I only need their tone values.",
                        )
                    ),
                    Call("sample", file="{file}"),
                    Assistant(
                        (
                            "Isolated: {result.isolated}; composited: {result.composited}, on the 0–255 tone scale. Nothing was exported.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-presets",
            (
                (
                    User(
                        (
                            "Which transparent and opaque proof formats are configured for {file}, and what's the working profile?",
                            "Read the export presets and color profile for {file}; don't run an export.",
                            "I need the alpha and opaque file options plus the document color space for {file}.",
                        )
                    ),
                    Call("preset", file="{file}"),
                    Assistant(
                        (
                            "Transparent preset: {result.alpha_format}; opaque preset: {result.opaque_format}; working profile: {result.working_profile}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "export-transparent",
            (
                (
                    ALPHA,
                    Call("dependency", save_as="stack", file="{file}"),
                    Call("export", save_as="saved", file="{file}", mode="isolated"),
                    Call("verify", proof="{saved.proof}"),
                    PROOF_REPLY,
                ),
            ),
            partial(_cases, external=False),
        ),
        Task(
            "transparent-incompatible",
            (
                (
                    ALPHA,
                    Call("dependency", file="{file}"),
                    Assistant(
                        (
                            "I didn't export. The {result.blend} blend reads a backdrop outside the group, so transparent isolation changes the look. An opaque composited proof could retain it if you want one.",
                        )
                    ),
                ),
            ),
            partial(_cases, external=True),
        ),
        Task(
            "export-composited",
            (
                (
                    User(
                        (
                            "Export {file} composited against its current backdrop as a separate opaque proof, and verify it.",
                            "I want a checked opaque composite of {file} with the backdrop baked in. Don't alter the working layers.",
                            "Keep the backdrop visible in a separate composited render of {file}. Save and check the proof; leave the project alone.",
                        )
                    ),
                    Call("export", save_as="saved", file="{file}", mode="composited"),
                    Call("verify", proof="{saved.proof}"),
                    PROOF_REPLY,
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "dependency": (direct_case, _dependency),
    "sample": (direct_case, _samples),
    "preset": (direct_case, _preset),
    "export": (direct_case, _export),
    "verify": (direct_case, _verify),
}
