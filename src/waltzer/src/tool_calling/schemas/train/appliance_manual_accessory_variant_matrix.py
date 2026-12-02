"""Distinguish boxed, documented-compatible, and illustrated accessories by variant."""

from itertools import product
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


FAMILIES = ("Ash", "Bramble", "Clove", "Drift", "Ember", "Grove", "Haze", "Linden")
MARKETS = ("CA", "GB", "IE", "NZ")
ACCESSORIES = (
    "brush",
    "cover",
    "divider",
    "drip tray",
    "housing",
    "insert",
    "rack",
    "spacer",
)
SUFFIXES = ("A1", "A2", "B1", "B3", "C2", "C4", "D1", "D3", "E2", "F1", "J2", "K4")


def _fixtures():
    rng = Random(45383)
    guides, lists, receipts, cases = {}, {}, {}, []
    combinations = list(product(FAMILIES, MARKETS, ACCESSORIES))
    codes = iter(rng.sample(range(10000, 99999), len(combinations) * 5))
    for family, market, accessory in combinations:
        guide = f"G{next(codes)}"
        variant, other, third, unlisted = (
            f"{family}-{suffix}" for suffix in rng.sample(SUFFIXES, 4)
        )
        figures = ("fig. 2", "fig. 4", "fig. 7", "fig. 9")
        figure = rng.choice(figures)
        rows = {}
        for option in rng.sample((variant, other, third), 3):
            boxed = rng.choice((True, False, False, None))
            compatible = rng.choice((True, False, None))
            pictured = rng.choice((None, None, figure))
            rows[option] = (boxed, compatible, pictured)
        independent = {
            option: row[:2]
            if rng.getrandbits(1)
            else (rng.choice((True, False, None)), rng.choice((True, False, None)))
            for option, row in rows.items()
        }
        if rng.randrange(5) == 0:
            independent.pop(variant)
        if rng.getrandbits(1):
            independent[unlisted] = (False, rng.choice((True, False, None)))
        badge = rng.choice((variant, other, None))
        guides[guide] = (market, accessory, rows, figure, badge)
        lists[guide] = independent
        for option in (variant, other, third, unlisted):
            receipts[str(next(codes))] = (guide, option)
        cases.append(
            {
                "guide": guide,
                "family": family,
                "market": market,
                "accessory": accessory,
                "variant": rng.choice((variant, variant, other, third, unlisted)),
                "figure": figure,
            }
        )
    return guides, lists, receipts, cases


GUIDES, RELEASE_ROWS, RECEIPTS, FIXTURES = _fixtures()
TOKENS = {scope: token for token, scope in RECEIPTS.items()}


def _word(value):
    return {True: "yes", False: "no", None: "unspecified"}[value]


def _claims(boxed, compatible):
    return f"included: {_word(boxed)}, documented compatible: {_word(compatible)}"


def _row_contents(row):
    boxed, compatible, figure = row
    return f"{_claims(boxed, compatible)}, pictured: {figure or 'no'}"


def _preview(guide, variant, accessory):
    _, indexed, rows, _, _ = GUIDES[guide]
    row = rows.get(variant) if indexed == accessory else None
    return {
        "entry": _row_contents(row)
        if row is not None
        else "No exact row for this request.",
        "receipt": TOKENS.get((guide, variant), "not issued")
        if indexed == accessory
        else "not issued",
    }


def _verify(receipt):
    if receipt not in RECEIPTS:
        return {"status": "No scoped preview receipt; no register comparison was made."}
    guide, variant = RECEIPTS[receipt]
    row = GUIDES[guide][2].get(variant)
    release = RELEASE_ROWS[guide].get(variant)
    if release is None:
        return {
            "status": "Independent register has no exact row; inclusion and compatibility remain uncorroborated."
        }
    if row is None:
        return {
            "status": f"Only the release register has an exact row ({_claims(*release)}); the manual has no corresponding claim."
        }
    comparison = (
        "agrees"
        if release == row[:2]
        else "differs; don't treat the preview as confirmed"
    )
    return {
        "status": f"Release register ({_claims(*release)}) {comparison}. It does not check illustrations."
    }


def _options(guide, accessory):
    _, indexed, rows, _, _ = GUIDES[guide]
    if indexed != accessory:
        return {"options": "No rows for this accessory."}
    options = (
        f"{variant}: {_word(box)} / {_word(fit)} / {figure or 'no'}"
        for variant, (box, fit, figure) in sorted(rows.items())
    )
    return {"options": "; ".join(options)}


def _figure(guide, figure):
    _, accessory, rows, caption, _ = GUIDES[guide]
    variants = ", ".join(
        sorted(variant for variant, row in rows.items() if row[2] == figure)
    )
    if figure != caption or not variants:
        return {"caption": "No indexed illustration for this number."}
    return {"caption": f"Shows {accessory}; caption lists {variants}."}


def _badge(guide):
    return {"badge": GUIDES[guide][4] or "no exact variant recorded"}


def _cases(rng, count):
    return rng.sample(FIXTURES, count)


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


GUIDE = Parameter(("guide", "manual_ref"))
ACCESSORY = Parameter(("accessory", "part_label"))
PREVIEW = Call("preview", guide="{guide}", variant="{variant}", accessory="{accessory}")

SCHEMA = Schema(
    id="appliance_manual_accessory_variant_matrix",
    tools=(
        Tool(
            "preview",
            ("preview_accessory_row", "read_exact_variant_matrix"),
            (
                "Preview inclusion, documented compatibility and picture separately for an exact variant.",
                "Read the accessory matrix row for one exact model variant, not the whole family.",
            ),
            (GUIDE, Parameter(("variant", "variant_code")), ACCESSORY),
        ),
        Tool(
            "verify",
            ("compare_accessory_register", "verify_variant_claims"),
            (
                "Use the matrix preview receipt to compare inclusion and compatibility with the release register.",
                "Check the exact row independently; this register does not verify illustrations.",
            ),
            (Parameter(("receipt", "matrix_token")),),
        ),
        Tool(
            "options",
            ("list_possible_accessory_rows", "read_family_matrix_options"),
            (
                "List the documented accessory outcomes across possible variants when identity is unresolved.",
                "Read every relevant variant row without guessing which unit the user owns.",
            ),
            (GUIDE, ACCESSORY),
        ),
        Tool(
            "figure",
            ("read_manual_figure_caption", "lookup_illustration_scope"),
            (
                "Read what an illustration depicts, without treating it as evidence of inclusion or fit.",
                "Read the caption and depicted variants for one numbered figure.",
            ),
            (GUIDE, Parameter(("figure", "figure_label"))),
        ),
        Tool(
            "badge",
            ("read_saved_variant_badge", "lookup_recorded_variant"),
            (
                "Read the saved variant badge from the guide dossier, without interpreting accessory rows.",
                "Check whether the dossier identifies an exact variant yet.",
            ),
            (GUIDE,),
        ),
    ),
    tasks=(
        _task(
            "preview",
            (
                "Preview the {accessory} row in {guide} for {variant}; distinguish boxed, compatible and pictured.",
                "In {guide}, what does the {variant} row say about {accessory}? Just the matrix, no register check.",
                "For {variant}, read the {accessory} entry in {guide} and keep illustration separate from documented fit.",
            ),
            "Manual preview: {result.entry}.",
            PREVIEW,
        ),
        _task(
            "confirm",
            (
                "Read the {accessory} row in {guide} for {variant}, then independently check inclusion and compatibility.",
                "Verify the {variant} {accessory} claims: compare the matrix in {guide} with the release register.",
                "Check {guide}'s entry for {accessory} on {variant} against the independent register; don't infer from pictures.",
            ),
            "Matrix: {result.entry}. {release.status}",
            PREVIEW,
            Call("verify", save_as="release", receipt="{result.receipt}"),
        ),
        _task(
            "possibilities",
            (
                "My {family} variant is unreadable. What does {guide} document for {accessory} across the possible variants?",
                "I know it's a {family}, not the suffix. Show the {accessory} alternatives in {guide} without choosing one.",
                "In {guide}, list possible {accessory} rows. No exact variant identified.",
            ),
            "Possible rows (included / documented compatible / pictured): {result.options}. A variant code is needed to choose one.",
            Call("options", guide="{guide}", accessory="{accessory}"),
        ),
        _task(
            "caption",
            (
                "Read the caption of {figure} in {guide}, not the fit matrix.",
                "What accessory and variants does {guide} show at {figure}? Caption only.",
                "Look up the illustration scope of {guide} / {figure}; I'm not asking what comes in the box.",
            ),
            "{result.caption} Illustration alone does not establish inclusion or compatibility.",
            Call("figure", guide="{guide}", figure="{figure}"),
        ),
        _task(
            "identity",
            (
                "Can you read the saved variant badge in {guide}? Don't choose an accessory row yet.",
                "Before checking {accessory}, see whether {guide} contains an exact variant badge.",
                "Just recover the recorded variant for the {market} {family} dossier {guide}.",
            ),
            "Saved badge: {result.badge}. No accessory row selected.",
            Call("badge", guide="{guide}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "preview": (direct_case, _preview),
    "verify": (direct_case, _verify),
    "options": (direct_case, _options),
    "figure": (direct_case, _figure),
    "badge": (direct_case, _badge),
}
