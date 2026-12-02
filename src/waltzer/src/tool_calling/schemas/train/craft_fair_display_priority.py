from itertools import combinations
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


GOODS = (
    "bowls",
    "mugs",
    "cards",
    "prints",
    "pins",
    "scarves",
    "vases",
    "soaps",
    "trays",
    "pouches",
)


def _booth_records():
    refs, data = Random(5012), Random(904)
    for number in refs.sample(range(10000, 100000), 320):
        names = data.sample(GOODS, 4)
        featured = data.choice(names)
        widths = {
            name: data.choice((38, 48, 58))
            if name == featured
            else data.choice((12, 18, 24, 30))
            for name in names
        }
        allowed = data.choice((45, 54, 60, 72, 84))
        measured = data.choice((39, 45, 54, 60, 66, 72, 84, 90))
        catalog = ", ".join(
            f"{name}:{width}{'*' if name == featured else ''}"
            for name, width in widths.items()
        )
        yield f"F{number}", (allowed, measured, catalog)


BOOTHS = dict(_booth_records())


def _limit(booth):
    return {"cm": BOOTHS[booth][0]}


def _goods(booth):
    return {"catalog": BOOTHS[booth][2]}


def _width(allowed, measured):
    ceiling, tape = int(allowed), int(measured)
    if ceiling == tape:
        finding = "approval and tape agree"
    elif ceiling < tape:
        finding = "approval is narrower than the tape reading"
    else:
        finding = "the tape reading is narrower than approval"
    return {"usable": min(ceiling, tape), "finding": finding}


def _layout(catalog, width, *, prioritize_feature):
    entries = [entry.split(":") for entry in catalog.split(", ")]
    goods = [(name, int(cm.rstrip("*")), cm.endswith("*")) for name, cm in entries]
    featured = next(item for item in goods if item[2])
    capacity = int(width)
    require_feature = prioritize_feature and featured[1] <= capacity
    # Combinations preserve roster order, so the first feasible subset at the largest size wins.
    displayed = next(
        selection
        for size in range(len(goods), -1, -1)
        for selection in combinations(goods, size)
        if (not require_feature or featured in selection)
        and sum(cm for _, cm, _ in selection) <= capacity
    )
    overflow = [item[0] for item in goods if item not in displayed]
    return {
        "display": ", ".join(name for name, _, _ in displayed) or "none",
        "overflow": ", ".join(overflow) or "none",
        "featured": featured[0],
        "unused_cm": capacity - sum(cm for _, cm, _ in displayed),
    }


def _feature(catalog, width):
    return _layout(catalog, width, prioritize_feature=True)


def _breadth(catalog, width):
    return _layout(catalog, width, prioritize_feature=False)


def _cases(rng, count):
    for booth in rng.sample(tuple(BOOTHS), count):
        allowed, measured, catalog = BOOTHS[booth]
        yield {
            "booth": booth,
            "allowed": str(allowed),
            "tape": str(measured),
            "catalog": catalog,
        }


BOOTH = Parameter(("booth", "stall_ref"))
LAYOUT_ARGS = (
    Parameter(("catalog", "goods_widths")),
    Parameter(("width", "usable_cm")),
)
LIMIT = User(
    (
        "What's the organizer-approved display width for {booth}? No setup changes.",
        "Read the approved frontage for {booth}, in cm. Don't infer our physical measurements.",
        "Before I bring the table, tell me the permitted display width on {booth}'s approval.",
    )
)
GOODS_ONLY = User(
    (
        "Read the display list for {booth}: each product's width and which one is featured. Don't plan the layout yet.",
        "Which goods are in {booth}'s display roster, how wide are they, and which has the star?",
        "Give me the facing widths and featured product on {booth}'s catalog. Just the list.",
    )
)
FEATURE = User(
    (
        "Plan one display row, {allowed} cm usable. Product widths in cm: {catalog} (* featured). Keep the featured good if it fits, then fit as many other types as possible. List overflow; tie by list order.",
        "On our {allowed} cm shelf, give the starred item first dibs, then maximize the rest. Widths: {catalog} (cm, * featured). One facing per type; list what doesn't fit. Ties follow the list.",
        "{catalog} gives the widths in cm; * marks the feature. Fit the feature first if possible in {allowed} cm, then the most other types, ties by list order. Name overflow. One row, one facing per type.",
    )
)
BREADTH = User(
    (
        "Plan one display row, {allowed} cm usable. Product widths in cm: {catalog} (* featured). Fit the most distinct types; no space reserved for the feature. List overflow; ties by list order.",
        "Use the {allowed} cm shelf to show the broadest selection. Widths: {catalog} (cm, * featured). One facing per type; don't favor the star. Name overflow. Ties follow the list.",
        "Given {catalog} (widths in cm, * featured), use {allowed} cm for as many types as possible. Same treatment for starred and unstarred goods. One facing per type; ties by list order. Report overflow.",
    )
)
MEASURE = User(
    (
        "I measured {tape} cm at {booth}. Check it against approval; use the smaller width. Read the roster and plan one facing per type, featured first if it fits, then maximize the rest. Ties by roster order. Include overflow.",
        "Tape says {tape} cm for {booth}. Compare with the organizer's approval and take the smaller. Use the catalog to keep the feature if possible and fit as many other types as possible. One row, ties by roster order. What stays off?",
        "For {booth}, the actual clear span I measured is {tape} cm. Don't exceed that or the approved width. Look up the goods, prioritize the star if it fits, then fit the most other types. Ties by roster order; report overflow.",
    )
)
VERIFY = User(
    (
        "The tape says {tape} cm at {booth}. Compare to approval and tell me the safe width. No product layout.",
        "For {booth}, verify my {tape} cm measurement against the organizer's width; tell me which constrains it. Don't pick goods.",
        "I measured {tape} cm of clear table at {booth}. Does that agree with the approved width? Report the tighter limit only; no layout.",
    )
)
NO_TAPE = User(
    (
        "Nobody's measured the clear frontage at {booth}. Look up the approved limit, but don't confirm any product layout until we have a tape reading.",
        "For {booth}, we have no physical measurement yet. Can you check the organizer's approved width and tell me what still needs measuring before we can verify a layout?",
        "Read the approval for {booth}. Nobody has checked the actual span, so leave the layout unverified and tell me what information is missing.",
    )
)
APPROVAL = Call("limit", save_as="approval", booth="{booth}")
CHECK = Call("width", save_as="span", allowed="{approval.cm}", measured="{tape}")
PLAN = "Display: {result.display}. Overflow: {result.overflow}. Featured type: {result.featured}. Unused: {result.unused_cm} cm."


SCHEMA = Schema(
    id="craft_fair_display_priority",
    offer_all_tools=True,
    tools=(
        Tool(
            "limit",
            ("read_booth_width", "approved_display_frontage"),
            (
                "Read the organizer's approved display width in cm.",
                "Get the permitted linear frontage for the booth.",
            ),
            (BOOTH,),
        ),
        Tool(
            "goods",
            ("read_display_catalog", "booth_goods_roster"),
            (
                "Read goods as name:cm; * marks the feature.",
                "Get facing widths and the starred product.",
            ),
            (BOOTH,),
        ),
        Tool(
            "width",
            ("reconcile_display_width", "compare_approval_and_tape"),
            (
                "Compare approval to independent tape reading; take the smaller.",
                "Report any width discrepancy and the usable span.",
            ),
            (Parameter(("allowed", "approved_cm")), Parameter(("measured", "tape_cm"))),
        ),
        Tool(
            "feature",
            ("plan_feature_first", "starred_goods_layout"),
            (
                "Keep the feature if it fits, then maximize other types with ties by catalog order.",
                "Give the feature first dibs; maximize variety, breaking ties by catalog order and reporting overflow.",
            ),
            LAYOUT_ARGS,
        ),
        Tool(
            "breadth",
            ("plan_product_breadth", "maximize_display_variety"),
            (
                "Fit the most distinct goods; do not reserve space for the star. Break ties by catalog order.",
                "Maximize one-facing variety, ties by catalog order; show overflow.",
            ),
            LAYOUT_ARGS,
        ),
    ),
    tasks=(
        Task(
            "approved_frontage",
            (
                (
                    LIMIT,
                    APPROVAL,
                    Assistant(("The approved frontage is {approval.cm} cm.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "roster",
            (
                (
                    GOODS_ONLY,
                    Call("goods", booth="{booth}"),
                    Assistant(("Facing widths in cm: {result.catalog} (* featured).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "feature_priority",
            (
                (
                    FEATURE,
                    Call("feature", catalog="{catalog}", width="{allowed}"),
                    Assistant((PLAN,)),
                ),
            ),
            _cases,
        ),
        Task(
            "assortment_priority",
            (
                (
                    BREADTH,
                    Call("breadth", catalog="{catalog}", width="{allowed}"),
                    Assistant((PLAN,)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_width",
            (
                (
                    VERIFY,
                    APPROVAL,
                    CHECK,
                    Assistant(
                        ("Use {span.usable} cm: {span.finding}. No layout proposed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "await_floor_measurement",
            (
                (
                    NO_TAPE,
                    APPROVAL,
                    Assistant(
                        (
                            "Approval allows {approval.cm} cm. Measure the actual clear span before verifying a layout.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "measured_feature_plan",
            (
                (
                    MEASURE,
                    APPROVAL,
                    CHECK,
                    Call("goods", save_as="roster", booth="{booth}"),
                    Call("feature", catalog="{roster.catalog}", width="{span.usable}"),
                    Assistant(("Using {span.usable} cm: {span.finding}. " + PLAN,)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "limit": (direct_case, _limit),
    "goods": (direct_case, _goods),
    "width": (direct_case, _width),
    "feature": (direct_case, _feature),
    "breadth": (direct_case, _breadth),
}
