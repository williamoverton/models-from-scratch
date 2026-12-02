"""Keep the recorded grain axis separate from what test creases actually did."""

from datetime import date, timedelta
from functools import partial
from random import Random

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


def _samples():
    rng = Random(4213)
    stock = {}
    axes = ("north", "cross", "unknown")
    grades = ("clean", "frayed", "split")
    sources = ("bend test", "tear test", "wet-strip test")
    missing = ("intake left blank", "test inconclusive", "not tested")
    methods = ("hand fold", "bone-folder crease", "scored fold")
    sheets = rng.sample(range(1 << 24), 864)
    dimensions = rng.sample(range(151 * 211), len(sheets))
    days = rng.sample(range(len(sheets)), len(sheets))
    for index, (sheet, size, offset) in enumerate(
        zip(sheets, dimensions, days, strict=True)
    ):
        axis = axes[index % len(axes)]
        day = str(date(2024, 1, 1) + timedelta(days=offset))
        north_mm, cross_mm = divmod(size, 211)
        stock[f"S{sheet:06x}"] = (
            (axis, rng.choice(missing if axis == "unknown" else sources), day),
            (rng.choice(grades), rng.choice(grades), rng.choice(methods), day),
            (60 + north_mm, 85 + cross_mm),
        )
    return stock


STOCK = _samples()


def cases(rng, count, known=None):
    sheets = [
        key
        for key, (ref, _, _) in STOCK.items()
        if known is None or (ref[0] != "unknown") == known
    ]
    for sheet in rng.sample(sheets, count):
        yield {"sheet": sheet}


def grain_reference(sheet):
    axis, basis, day = STOCK[sheet][0]
    return {"axis": axis, "basis": basis, "day": day}


def fold_trials(sheet):
    north, cross, method, day = STOCK[sheet][1]
    return {"north": north, "cross": cross, "method": method, "day": day}


def compare_folds(axis, north, cross):
    if axis == "unknown":
        return "No recorded grain axis; which direction did the grain check identify?"
    if north == cross:
        return f"Both creases were {north}; the trial does not favor a direction."
    scale = {"split": 0, "frayed": 1, "clean": 2}
    best = "north" if scale[north] > scale[cross] else "cross"
    if best == axis:
        return f"The cleaner {best} crease agrees with the grain reference."
    return (
        f"The cleaner {best} crease runs across the recorded grain. Keep both readings."
    )


def draft_fold_label(sheet, axis):
    if axis not in ("north", "cross") or axis != STOCK[sheet][0][0]:
        raise ValueError("a confirmed grain axis is required")
    return {"label": f"{sheet}: grain runs {axis}."}


def read_sheet_edges(sheet):
    north, cross = STOCK[sheet][2]
    return {"north_mm": north, "cross_mm": cross}


SHEET = P(("sheet", "sample"))
AXIS = P(("axis", "grain_line"))
REFERENCE = Call("grain_reference", save_as="ref", sheet="{sheet}")
TRIALS = Call("fold_trials", save_as="trial", sheet="{sheet}")
LABEL_REQUEST = User(
    (
        "Draft a grain label for {sheet} only if its axis is recorded. Ask me if it isn't.",
        "I need label copy for {sheet}. Use the recorded grain direction, or check with me if it's missing.",
        "For {sheet}, turn the grain record into label text if it's definite; otherwise ask me for the direction.",
    )
)

SCHEMA = Schema(
    id="craft_paper_grain_fold_trial",
    tools=(
        Tool(
            "grain_reference",
            ("grain_reference", "read_grain_axis"),
            (
                "Read grain axis (north, cross, or unknown), its record date, and the basis for the entry.",
                "Get the logged grain direction relative to the marked north edge and the grain-check note.",
            ),
            (SHEET,),
        ),
        Tool(
            "fold_trials",
            ("fold_trials", "crease_results"),
            (
                "Read north and cross trial grades (clean, frayed, or split), along with method and date.",
                "Get observed crease grades and the setup for the two fold trials.",
            ),
            (SHEET,),
        ),
        Tool(
            "compare_folds",
            ("compare_folds", "check_grain_agreement"),
            (
                "Compare the two crease grades with the recorded grain axis.",
                "Check whether the better trial crease follows the reference grain.",
            ),
            (AXIS, P(("north", "north_grade")), P(("cross", "cross_grade"))),
        ),
        Tool(
            "draft_fold_label",
            ("draft_fold_label", "compose_grain_label"),
            (
                "Draft unsaved label text using the confirmed grain axis.",
                "Compose a paper grain label draft without printing it.",
            ),
            (SHEET, AXIS),
        ),
        Tool(
            "read_sheet_edges",
            ("read_sheet_edges", "sample_dimensions"),
            (
                "Read lengths of the marked edge and the cross edge in mm.",
                "Get north and cross edge measurements, not grain directions.",
            ),
            (SHEET,),
        ),
    ),
    tasks=(
        Task(
            "reference",
            (
                (
                    User(
                        (
                            "What grain axis is actually logged for {sheet}?",
                            "Pull up the grain direction on file for {sheet}, not the fold results.",
                            "Which direction does the stock record give for the grain on {sheet}?",
                        )
                    ),
                    REFERENCE,
                    Assistant(
                        ("{ref.day}: recorded grain axis {ref.axis} ({ref.basis}).",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "observations",
            (
                (
                    User(
                        (
                            "How did each test crease on {sheet} come out?",
                            "Read the north and cross fold trial grades for {sheet}.",
                            "For {sheet}, show the two observed crease grades rather than the grain note.",
                        )
                    ),
                    TRIALS,
                    Assistant(
                        (
                            "{trial.day} ({trial.method}): north {trial.north}; cross {trial.cross}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "agreement",
            (
                (
                    User(
                        (
                            "Does the cleaner test fold on {sheet} follow its logged grain?",
                            "Compare the crease trials on {sheet} against the stock's grain note.",
                            "Check whether the {sheet} fold trials favor the direction reported in the grain record.",
                        )
                    ),
                    REFERENCE,
                    TRIALS,
                    Call(
                        "compare_folds",
                        axis="{ref.axis}",
                        north="{trial.north}",
                        cross="{trial.cross}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "label_confirmed",
            (
                (
                    LABEL_REQUEST,
                    REFERENCE,
                    Call("draft_fold_label", sheet="{sheet}", axis="{ref.axis}"),
                    Assistant(("Draft only: {result.label}",)),
                ),
            ),
            partial(cases, known=True),
        ),
        Task(
            "label_ambiguous",
            (
                (
                    LABEL_REQUEST,
                    REFERENCE,
                    Assistant(
                        (
                            "The axis is not recorded ({ref.basis}). Is the grain parallel to the marked north edge or across it?",
                        )
                    ),
                ),
            ),
            partial(cases, known=False),
        ),
        Task(
            "dimensions",
            (
                (
                    User(
                        (
                            "How long are the marked north and cross edges of {sheet}?",
                            "Give me the two edge lengths in millimeters for {sheet}.",
                            "Read the north and cross dimensions on the sheet record for {sheet}.",
                        )
                    ),
                    Call("read_sheet_edges", sheet="{sheet}"),
                    Assistant(
                        ("North: {result.north_mm} mm. Cross: {result.cross_mm} mm.",)
                    ),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "grain_reference": (direct_case, grain_reference),
    "fold_trials": (direct_case, fold_trials),
    "compare_folds": (direct_case, compare_folds),
    "draft_fold_label": (direct_case, draft_fold_label),
    "read_sheet_edges": (direct_case, read_sheet_edges),
}
