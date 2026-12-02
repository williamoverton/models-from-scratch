from functools import partial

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


CLASSES = (
    ("rain gardens", "porous paving"),
    ("hand launches", "boat ramps"),
    ("seasonal trails", "maintained trails"),
    ("public orchards", "community plots"),
)
SWATCHES = (
    ("teal dot", "violet ring"),
    ("orange hatch", "blue square"),
    ("plum triangle", "green diamond"),
)


def cases(rng, count, *, issue="marks"):
    for _ in range(count):
        sheet, baseline, revised = rng.sample(range(110, 990), 3)
        expected, second = rng.choice(CLASSES)
        first_swatch, second_swatch = rng.choice(SWATCHES)
        legend = (
            rng.choice((second, f"proposed {expected}"))
            if issue == "text"
            else expected
        )
        if issue == "style" or (issue == "text" and rng.random() < 0.35):
            second_swatch = first_swatch
        marks = "no" if issue == "marks" else rng.choice(("yes", "no"))
        yield {
            "sheet": f"MAP-{sheet}",
            "class_name": expected,
            "other_class": second,
            "legend_label": legend,
            "swatches": f"{first_swatch} / {second_swatch}",
            "marks": marks,
            "revision": f"R-{revised}",
            "baseline_image": f"IMG-{sheet}-{baseline}",
            "revised_image": f"IMG-{sheet}-{revised}",
        }


def legend_audit(class_name, legend_label):
    return {
        "expected": class_name,
        "printed": legend_label,
        "status": "matches" if class_name == legend_label else "mismatches",
    }


def style_audit(swatches):
    first, second = swatches.split(" / ")
    return {
        "first": first,
        "second": second,
        "status": "indistinguishable" if first == second else "distinct",
    }


def class_rollup(sheet, class_name):
    index = int(sheet.split("-")[1]) + sum(map(ord, class_name))
    count = (0, 0, 3, 7, 11)[index % 5]
    return {
        "features": count,
        "finding": "class absent from this sheet's data"
        if count == 0
        else "class present; no marks points to a rendering or visibility issue",
    }


def render_preview(sheet, revision):
    return {
        "image_id": f"IMG-{sheet.split('-')[1]}-{revision.split('-')[1]}",
        "published": False,
    }


def render_profile(image_id):
    _, sheet, commit = image_id.split("-")
    sheet, commit = int(sheet), int(commit)
    swatch_count = (commit + sheet) % 3 + 2
    label_count = (commit + 2 * sheet) % 3 + 2
    return swatch_count, label_count


def compare_images(baseline_image, revised_image):
    s0, l0 = render_profile(baseline_image)
    s1, l1 = render_profile(revised_image)
    return {
        "before_swatches": s0,
        "after_swatches": s1,
        "before_labels": l0,
        "after_labels": l1,
        "summary": "same counts" if (s0, l0) == (s1, l1) else "counts changed",
    }


PROOF = (
    "On {sheet}, the data class is {class_name}; its legend reads {legend_label}. The displayed symbol pair "
    "for it and {other_class} is {swatches}, respectively. Any visible marks for {class_name}? {marks}."
)
TRIAGE = User(
    (
        PROOF
        + " Diagnose in this order: check the wording if it differs, then the swatches if they collide, then the source count if there are no marks. Don't change the proof.",
        "Pick the first applicable desk check: class/legend text mismatch, indistinguishable symbols, or missing marks that need a data count. Hold edits. "
        + PROOF,
        "Read-only proof triage: verify wrong text first, duplicate styling second, and absent marks against the data last. "
        + PROOF,
    )
)
DIFF = Assistant(
    (
        "The compared proofs report {result.summary}: distinct swatches {result.before_swatches} → {result.after_swatches}; legend labels {result.before_labels} → {result.after_labels}. Counts alone don't prove the legend is correct.",
    )
)


SCHEMA = Schema(
    id="map_legend_consistency_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "legend",
            ("audit_legend_caption", "check_class_label_alignment"),
            (
                "Compare the printed legend wording with the expected data class name.",
                "Read-only check for a mismatch between a class and its purported legend label.",
            ),
            (
                Parameter(("class_name", "expected_label")),
                Parameter(("legend_label", "printed_label")),
            ),
        ),
        Tool(
            "style",
            ("inspect_symbol_collision", "compare_print_swatches"),
            (
                "Check whether two displayed swatches are distinguishable; pass them as first / second.",
                "Compare a symbol pair separated by ' / ' for an exact visual-key collision.",
            ),
            (Parameter(("swatches", "symbol_pair")),),
        ),
        Tool(
            "data",
            ("read_sheet_class_count", "count_mapped_source_features"),
            (
                "Retrieve the source feature count of a data class by map sheet and class name.",
                "Check whether data for a named class exists in the sheet's extraction.",
            ),
            (Parameter(("sheet", "map_id")), Parameter(("class_name", "data_class"))),
        ),
        Tool(
            "render",
            ("render_private_map_proof", "generate_draft_map_image"),
            (
                "Render the specified revision as a private preview for a sheet; do not publish it.",
                "Generate a temporary proof image and return its image ID without changing the source.",
            ),
            (
                Parameter(("sheet", "map_sheet")),
                Parameter(("revision", "draft_revision")),
            ),
        ),
        Tool(
            "diff",
            ("compare_rendered_map_keys", "diff_map_proof_counts"),
            (
                "Compare two rendered proof IDs in baseline/revised order by distinct swatch and legend label counts.",
                "Report counts of visual keys and labels in two existing proof images; no rendering or publishing.",
            ),
            (
                Parameter(("baseline_image", "older_proof")),
                Parameter(("revised_image", "newer_proof")),
            ),
        ),
    ),
    tasks=(
        Task(
            "proof_a",
            (
                (
                    TRIAGE,
                    Call(
                        "legend",
                        class_name="{class_name}",
                        legend_label="{legend_label}",
                    ),
                    Assistant(
                        (
                            "The wording {result.status}: the legend says '{result.printed}' where the class is '{result.expected}'. No edits made.",
                        )
                    ),
                ),
            ),
            partial(cases, issue="text"),
        ),
        Task(
            "proof_b",
            (
                (
                    TRIAGE,
                    Call("style", swatches="{swatches}"),
                    Assistant(
                        (
                            "The two swatches are {result.status}: both display as {result.first}. The class wording wasn't the issue; no edits made.",
                        )
                    ),
                ),
            ),
            partial(cases, issue="style"),
        ),
        Task(
            "proof_c",
            (
                (
                    TRIAGE,
                    Call("data", sheet="{sheet}", class_name="{class_name}"),
                    Assistant(
                        (
                            "{result.features} source features for {class_name}: {result.finding}. I haven't changed the proof.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "private_revision",
            (
                (
                    User(
                        (
                            "Render {sheet} at revision {revision} as a private proof, then compare its swatch and legend label counts to baseline {baseline_image}. Don't publish anything.",
                            "I approve a temporary render of {revision} for {sheet}. Compare that new image against {baseline_image} for distinct swatches and label counts.",
                            "Make an unpublished preview of {sheet} revision {revision}, then use its returned image ID for a key-count comparison with {baseline_image}.",
                        )
                    ),
                    Call(
                        "render",
                        save_as="preview",
                        sheet="{sheet}",
                        revision="{revision}",
                    ),
                    Call(
                        "diff",
                        baseline_image="{baseline_image}",
                        revised_image="{preview.image_id}",
                    ),
                    DIFF,
                ),
            ),
            cases,
        ),
        Task(
            "archived_proofs",
            (
                (
                    User(
                        (
                            "Both proofs already exist: baseline {baseline_image}, revised {revised_image}. Compare distinct swatch and legend label counts without reopening the draft.",
                            "Just diff the rendered keys and label counts between {baseline_image} (old) and {revised_image} (new). Don't generate a proof.",
                            "Compare label totals and distinct swatches for revision image {revised_image} against baseline {baseline_image}. Work from the two archived images.",
                        )
                    ),
                    Call(
                        "diff",
                        baseline_image="{baseline_image}",
                        revised_image="{revised_image}",
                    ),
                    DIFF,
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "legend": (direct_case, legend_audit),
    "style": (direct_case, style_audit),
    "data": (direct_case, class_rollup),
    "render": (direct_case, render_preview),
    "diff": (direct_case, compare_images),
}
