from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


SWATCHES = (
    ("#142D4E", "#EDF4FC"),
    ("#922F41", "#FFF5E6"),
    ("#CB7349", "#FBF2D8"),
    ("#7F9B89", "#EAF1E8"),
    ("#D69B43", "#FFF4D9"),
    ("#625883", "#DED9E8"),
    ("#627C85", "#FFFFFF"),
    ("#3B3151", "#FAE8BA"),
    ("#CCB3CD", "#E4D3E5"),
)
MARKS = (
    ("none", "none"),
    ("dot", "dot"),
    ("stripe", "dots"),
    ("solid", "outline"),
    ("square", "triangle"),
)
REVISIONS = ("r2", "r3", "r4", "r5", "r6")
SYMBOLS = (("star", "circle"), ("cross", "diamond"), ("triangle", "square"))


def design(board, revision):
    ink, marks = blake2s(f"{board}/{revision}".encode(), digest_size=2).digest()
    return SWATCHES[ink % len(SWATCHES)], MARKS[marks % len(MARKS)]


def luminance(color):
    channels = (int(color[index : index + 2], 16) / 255 for index in (1, 3, 5))
    linear = (
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels
    )
    return sum(
        coefficient * value
        for coefficient, value in zip((0.2126, 0.7152, 0.0722), linear)
    )


def contrast(foreground, background, target):
    dark, light = sorted((luminance(foreground), luminance(background)))
    ratio = (light + 0.05) / (dark + 0.05)
    return {
        "ratio": f"{ratio:.3f}",
        "status": "passes" if ratio >= float(target) else "fails",
    }


def swatches(board, revision):
    (foreground, background), _ = design(board, revision)
    return {
        "board": board,
        "revision": revision,
        "ink": foreground,
        "ground": background,
    }


def encoding(board, revision):
    _, (primary, secondary) = design(board, revision)
    return {
        "primary": primary,
        "secondary": secondary,
        "status": "distinct" if primary != secondary else "not distinct",
    }


def compare(board, first, second, target):
    report = {}
    for name, revision in (("first", first), ("second", second)):
        colors = swatches(board, revision)
        metrics = contrast(colors["ink"], colors["ground"], target)
        marks = encoding(board, revision)
        report[name] = {
            "ratio": metrics["ratio"],
            "contrast": metrics["status"],
            "marks": marks["status"],
            "overall": "qualifies"
            if metrics["status"] == "passes" and marks["status"] == "distinct"
            else "does not qualify",
        }
    return report


def preview_marks(board, revision, primary, secondary):
    before = encoding(board, revision)
    return {
        "before": f"{before['primary']} / {before['secondary']}",
        "after": f"{primary} / {secondary}",
        "status": "distinct" if primary != secondary else "not distinct",
    }


def cases(contrast_status=None):
    def generate(rng, count):
        for _ in range(count):
            while True:
                board = f"IL-{rng.randrange(10000, 99000)}"
                first, second = sorted(rng.sample(REVISIONS, 2))
                target = rng.choice(("3.0", "4.5", "7.0"))
                (ink, ground), _ = design(board, first)
                if (
                    contrast_status is None
                    or contrast(ink, ground, target)["status"] == contrast_status
                ):
                    break
            primary, secondary = rng.choice(SYMBOLS)
            yield dict(
                board=board,
                first=first,
                second=second,
                target=target,
                ink=ink,
                ground=ground,
                primary=primary,
                secondary=secondary,
            )

    return generate


GATE = User(
    (
        "Triage {board} {first}: check ink/background against {target}:1 first. Check the two legend marks only if contrast passes. Report the first blocker or say both pass; no edits.",
        "For {board} {first}, the first gate is {target}:1 contrast. If it clears that, see whether the categories have distinct non-color marks. Stop at the first failure.",
        "Preflight {board} {first} without changes. Test the label swatches at {target}:1; don't inspect non-color coding unless that test passes.",
    )
)
SWATCH_CALL = Call("swatches", save_as="colors", board="{board}", revision="{first}")
RATIO_CALL = Call(
    "contrast",
    save_as="measurement",
    foreground="{colors.ink}",
    background="{colors.ground}",
    target="{target}",
)
MARK_CALL = Call("encoding", board="{board}", revision="{first}")

SCHEMA = Schema(
    id="illustration_palette_accessibility",
    offer_all_tools=True,
    tools=(
        Tool(
            "swatches",
            ("read_label_swatches", "inspect_revision_colors"),
            (
                "Read label ink and background hex swatches for a revision.",
                "Fetch the artwork's actual foreground and ground colors.",
            ),
            (P(("board", "artwork_id")), P(("revision", "rev"))),
        ),
        Tool(
            "contrast",
            ("measure_srgb_contrast", "test_swatch_ratio"),
            (
                "Calculate sRGB luminance contrast for two hex colors against a minimum ratio.",
                "Test a foreground/background pair numerically; does not check legend marks.",
            ),
            (
                P(("foreground", "ink")),
                P(("background", "ground")),
                P(("target", "minimum_ratio")),
            ),
        ),
        Tool(
            "encoding",
            ("inspect_category_marks", "read_legend_encoding"),
            (
                "Read both legend marks and whether they differ without color.",
                "Inspect the category symbols or textures; does not measure contrast.",
            ),
            (P(("board", "artwork_id")), P(("revision", "rev"))),
        ),
        Tool(
            "compare",
            ("compare_artwork_revisions", "audit_revision_pair"),
            (
                "Audit two revisions against minimum contrast and distinct non-color legend marks.",
                "Compare two revisions on a contrast threshold and a mandatory non-color distinction.",
            ),
            (
                P(("board", "artwork_id")),
                P(("first", "earlier_rev")),
                P(("second", "later_rev")),
                P(("target", "minimum_ratio")),
            ),
        ),
        Tool(
            "preview",
            ("simulate_mark_proof", "proof_legend_symbols"),
            (
                "Simulate two specified category marks in a proof; never changes colors or source.",
                "Make an offline legend-mark proof from approved first and second marks.",
            ),
            (
                P(("board", "artwork_id")),
                P(("revision", "rev")),
                P(("primary", "first_mark")),
                P(("secondary", "second_mark")),
            ),
        ),
    ),
    tasks=(
        Task(
            "triage_a",
            (
                (
                    GATE,
                    SWATCH_CALL,
                    RATIO_CALL,
                    Assistant(
                        (
                            "The first blocker is contrast: {measurement.ratio}:1 is below {target}:1. I stopped before checking legend marks.",
                        )
                    ),
                ),
            ),
            cases("fails"),
        ),
        Task(
            "triage_b",
            (
                (
                    GATE,
                    SWATCH_CALL,
                    RATIO_CALL,
                    MARK_CALL,
                    Assistant(
                        (
                            "Contrast passes at {measurement.ratio}:1. The legend uses '{result.primary}' and '{result.secondary}'; the non-color marks are {result.status}.",
                        )
                    ),
                ),
            ),
            cases("passes"),
        ),
        Task(
            "revision_review",
            (
                (
                    User(
                        (
                            "Compare {first} and {second} on {board}. For each, require at least {target}:1 ink/background contrast AND distinct marks without color. Which qualifies?",
                            "Audit both revisions of {board}, {first} vs {second}, at {target}:1 minimum and with a separate shape or texture for each category. Report both criteria.",
                            "Can either {board} revision ({first}, {second}) ship? The gate is contrast ≥ {target}:1 plus two distinguishable non-color legend marks. No changes.",
                        )
                    ),
                    Call(
                        "compare",
                        board="{board}",
                        first="{first}",
                        second="{second}",
                        target="{target}",
                    ),
                    Assistant(
                        (
                            "{first}: {result.first.ratio}:1 ({result.first.contrast}), marks {result.first.marks}, {result.first.overall}. {second}: {result.second.ratio}:1 ({result.second.contrast}), marks {result.second.marks}, {result.second.overall}.",
                        )
                    ),
                ),
            ),
            cases(),
        ),
        Task(
            "swatch_math",
            (
                (
                    User(
                        (
                            "For text ink {ink} on {ground}, calculate actual sRGB contrast and whether it reaches {target}:1. No legend review.",
                            "Does {ink} on {ground} clear {target}:1? I only need the color contrast ratio.",
                            "Measure the luminance ratio of {ink} against {ground}; the minimum is {target}:1.",
                        )
                    ),
                    Call(
                        "contrast",
                        foreground="{ink}",
                        background="{ground}",
                        target="{target}",
                    ),
                    Assistant(
                        (
                            "The ratio is {result.ratio}:1; it {result.status} the {target}:1 minimum.",
                        )
                    ),
                ),
            ),
            cases(),
        ),
        Task(
            "proof_request",
            (
                (
                    User(
                        (
                            "For {board} {first}, make a simulated proof with {primary} for category one and {secondary} for category two. Keep the colors.",
                            "Proof the legend in {board} {first} offline. First mark {primary}, second {secondary}; don't touch the palette.",
                            "Use {primary} then {secondary} as the two category symbols in a test copy of {board} {first}. Color changes are out of scope.",
                        )
                    ),
                    Call(
                        "preview",
                        board="{board}",
                        revision="{first}",
                        primary="{primary}",
                        secondary="{secondary}",
                    ),
                    Assistant(
                        (
                            "The proof changes {result.before} to {result.after}; the marks are {result.status}. The source and its colors are unchanged.",
                        )
                    ),
                ),
            ),
            cases(),
        ),
        Task(
            "mark_request",
            (
                (
                    User(
                        (
                            "The palette is locked for {board} {first}. I might want to change the category marks. What's in the legend now?",
                            "Check {board} {first} for non-color coding. I don't have replacement symbols approved yet.",
                            "For {board} {first}, can you inspect the current two marks before I decide on a new legend?",
                        )
                    ),
                    MARK_CALL,
                    Assistant(
                        (
                            "Current marks: '{result.primary}' and '{result.secondary}' ({result.status}). No proof made; send approved replacements if you want one.",
                        )
                    ),
                ),
            ),
            cases(),
        ),
    ),
)

SIMULATIONS = {
    "swatches": (direct_case, swatches),
    "contrast": (direct_case, contrast),
    "encoding": (direct_case, encoding),
    "compare": (direct_case, compare),
    "preview": (direct_case, preview_marks),
}
