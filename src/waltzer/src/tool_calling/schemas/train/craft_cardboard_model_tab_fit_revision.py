"""Check cardboard tab measurements before copying a template for adjustment."""

from functools import partial
from random import Random

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


CLEARANCES = (1, 2, 3, 4, 5, 6)


def _samples():
    rng = Random(485)
    models = {}
    ids = rng.sample(range(1 << 24), 900)
    specs = rng.sample(range(32 * 31), len(ids))
    for index, (model, spec) in enumerate(zip(ids, specs, strict=True)):
        rev, tab = divmod(spec, 31)
        rev, tab = rev + 3, tab + 4
        cut_rev, cut_tab = rev, tab
        scenario = index % 6
        if scenario == 0:
            cut_rev -= rng.randrange(1, 4)
        elif scenario == 1:
            cut_tab += rng.choice((-2, -1, 1, 2))
        if scenario == 2:
            slot = max(3, tab - rng.randrange(0, 5))
        elif scenario == 3:
            slot = rng.randrange(3, 7)
        else:
            slot = max(3, tab + rng.randrange(-3, 9))
        depth = rng.randrange(4, 36)
        note = rng.choice(
            (
                f"Slid in cleanly to the {depth} mm pencil line.",
                f"Caught at {depth} mm; the outer corner started to fray.",
                f"Buckled at the shoulder after {depth} mm of insertion.",
                f"Reached {depth} mm with light pressure but pulled out without tearing.",
                f"Sat flush at {depth} mm; the tab still rocked sideways.",
                "Not tested; the cut edges were still damp.",
                "Not tested; the matching slot piece was missing at assembly.",
            )
        )
        models[f"M{model:06x}"] = (rev, tab, cut_rev, cut_tab, slot, note)
    return models


MODELS = _samples()


def read_template(model):
    rev, width, *_ = MODELS[model]
    return {"rev": rev, "tab_mm": width}


def read_cut_sheet(model):
    _, _, rev, width, slot, _ = MODELS[model]
    return {"rev": rev, "tab_mm": width, "slot_mm": slot}


def compare_fit(template_rev, template_tab, cut_rev, cut_tab, slot, clearance):
    template_rev, template_tab, cut_rev, cut_tab, slot, clearance = map(
        int, (template_rev, template_tab, cut_rev, cut_tab, slot, clearance)
    )
    if template_rev != cut_rev:
        return {
            "finding": f"Cut sheet r{cut_rev} is not evidence for template r{template_rev}."
        }
    if template_tab != cut_tab:
        return {
            "finding": f"The cut tab measures {cut_tab} mm but the template says {template_tab} mm. Check the cut before changing the design."
        }
    target = slot - clearance
    if target <= 0:
        return {"finding": "The requested clearance leaves no positive tab width."}
    if cut_tab <= target:
        return {
            "finding": f"The tab already leaves at least {clearance} mm clearance; no narrowing needed."
        }
    return {
        "finding": f"The measured tab exceeds the {target} mm target by {cut_tab - target} mm.",
        "target_mm": target,
    }


def copy_revision(model, rev, width, clearance):
    current, *_ = MODELS[model]
    target = compare_fit(*MODELS[model][:5], clearance).get("target_mm")
    if int(rev) != current or int(width) != target:
        raise ValueError("a measured adjustment for the current revision is required")
    return f"{model} r{rev} fit copy: {width} mm tab. Original r{rev} unchanged."


def read_fit_test(model):
    return MODELS[model][5]


def cases(rng, count, adjustable=None):
    candidates = []
    for model, row in MODELS.items():
        gaps = (
            CLEARANCES
            if adjustable is None
            else tuple(
                gap
                for gap in CLEARANCES
                if ("target_mm" in compare_fit(*row[:5], gap)) == adjustable
            )
        )
        if gaps:
            candidates.append((model, gaps))
    for model, gaps in rng.sample(candidates, count):
        yield {"model": model, "clearance": str(rng.choice(gaps))}


MODEL = P(("model", "pattern"))
GAP = P(("clearance", "gap_mm"))
TEMPLATE = Call("read_template", save_as="design", model="{model}")
CUT = Call("read_cut_sheet", save_as="cut", model="{model}")
COMPARE = Call(
    "compare_fit",
    template_rev="{design.rev}",
    template_tab="{design.tab_mm}",
    cut_rev="{cut.rev}",
    cut_tab="{cut.tab_mm}",
    slot="{cut.slot_mm}",
    clearance="{clearance}",
)
COPY_REQUEST = User(
    (
        "For {model}, if the cut sheet confirms the current tab needs narrowing to leave {clearance} mm total clearance, make a fit copy. Leave the source alone.",
        "I want a separate revision of {model} with {clearance} mm total gap only if a matching cut proves the tab is too wide. Don't overwrite the template.",
        "Check the current {model} tab against its cut sheet for {clearance} mm total clearance. Narrow it in a copy only if the measurements justify it.",
    )
)

SCHEMA = Schema(
    id="craft_cardboard_model_tab_fit_revision",
    tools=(
        Tool(
            "read_template",
            ("read_template", "pattern_spec"),
            (
                "Read source revision and designed tab width in mm.",
                "Get the current design revision and its nominal tab width.",
            ),
            (MODEL,),
        ),
        Tool(
            "read_cut_sheet",
            ("read_cut_sheet", "cut_measurements"),
            (
                "Read cut-sheet revision and measured tab and slot widths in mm.",
                "Get physical tab and slot dimensions with the cut's source revision.",
            ),
            (MODEL,),
        ),
        Tool(
            "compare_fit",
            ("compare_fit", "assess_tab_clearance"),
            (
                "Compare revision and measured tab against design; evaluate total clearance.",
                "Find a justified narrower tab width from matched cut and template evidence.",
            ),
            (
                P(("template_rev", "design_rev")),
                P(("template_tab", "design_mm")),
                P(("cut_rev", "sheet_rev")),
                P(("cut_tab", "cut_mm")),
                P(("slot", "slot_mm")),
                GAP,
            ),
        ),
        Tool(
            "copy_revision",
            ("copy_revision", "make_fit_copy"),
            (
                "Copy the source revision with a verified narrower tab; leave the original intact.",
                "Create a separate fit design at the justified tab width and requested clearance.",
            ),
            (MODEL, P(("rev", "source_rev")), P(("width", "tab_mm")), GAP),
        ),
        Tool(
            "read_fit_test",
            ("read_fit_test", "dry_fit_note"),
            (
                "Read the assembler's recorded dry-fit behavior.",
                "Get what the physical tab did during the unglued fit trial.",
            ),
            (MODEL,),
        ),
    ),
    tasks=(
        Task(
            "template",
            (
                (
                    User(
                        (
                            "Which design revision is current for {model}, and what tab width does it specify?",
                            "Read the source pattern revision and nominal tab width for {model}.",
                            "Show the designed tab dimension for {model} with its template revision.",
                        )
                    ),
                    TEMPLATE,
                    Assistant(("Template r{design.rev}: {design.tab_mm} mm tab.",)),
                ),
            ),
            cases,
        ),
        Task(
            "cut_measurement",
            (
                (
                    User(
                        (
                            "Which revision was actually cut for {model}, and what did the tab and slot measure?",
                            "Read {model}'s actual cut dimensions and the revision on the cut sheet.",
                            "Show me the cut sheet for {model}: revision and measured widths, not nominal values.",
                        )
                    ),
                    CUT,
                    Assistant(
                        (
                            "Cut sheet r{cut.rev}: {cut.tab_mm} mm tab, {cut.slot_mm} mm slot.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "review",
            (
                (
                    User(
                        (
                            "Does the current {model} design need a narrower tab for {clearance} mm total clearance? Don't change it.",
                            "Check {model}'s cut evidence against the current template for a {clearance} mm total gap. Report only.",
                            "Evaluate {clearance} mm total tab clearance on {model}. Compare the cut and design but leave both as they are.",
                        )
                    ),
                    TEMPLATE,
                    CUT,
                    COMPARE,
                    Assistant(("{result.finding}",)),
                ),
            ),
            cases,
        ),
        Task(
            "copy_supported",
            (
                (
                    COPY_REQUEST,
                    TEMPLATE,
                    CUT,
                    COMPARE,
                    Call(
                        "copy_revision",
                        save_as="copy",
                        model="{model}",
                        rev="{design.rev}",
                        width="{result.target_mm}",
                        clearance="{clearance}",
                    ),
                    Assistant(("{copy}",)),
                ),
            ),
            partial(cases, adjustable=True),
        ),
        Task(
            "copy_held",
            (
                (
                    COPY_REQUEST,
                    TEMPLATE,
                    CUT,
                    COMPARE,
                    Assistant(("No copy made. {result.finding}",)),
                ),
            ),
            partial(cases, adjustable=False),
        ),
        Task(
            "dry_fit",
            (
                (
                    User(
                        (
                            "What happened when the assembler dry-fitted {model}?",
                            "Read the physical fit note for {model}, not the cut measurements.",
                            "How did {model}'s tab behave before gluing, according to the fit log?",
                        )
                    ),
                    Call("read_fit_test", model="{model}"),
                    Assistant(("Dry-fit note: {result}.",)),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_template": (direct_case, read_template),
    "read_cut_sheet": (direct_case, read_cut_sheet),
    "compare_fit": (direct_case, compare_fit),
    "copy_revision": (direct_case, copy_revision),
    "read_fit_test": (direct_case, read_fit_test),
}
