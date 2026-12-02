"""Read partial returns under distinct item-box and bundle-header punch conventions."""

from itertools import product
import random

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


_GLYPHS = ("ring", "slot", "diamond")
_EDITIONS = ("Ash", "Beech", "Cedar", "Elm", "Fir", "Lime", "Maple", "Oak", "Yew")
_ITEMS = ("compass", "ruler", "punch", "scissors", "stamp", "stapler", "brush")


def _rules():
    choices = list(product(_GLYPHS, repeat=2))
    random.Random(45227).shuffle(choices)
    return dict(zip(_EDITIONS, choices))


_RULES = _rules()


def _bundles():
    rng = random.Random(45233)
    refs = rng.sample(range(0x1000, 0x10000), 960)
    for key, image in zip(refs[:480], refs[480:]):
        printed = rng.choice(_EDITIONS)
        items = tuple(rng.sample(_ITEMS, 2))
        where = rng.choice((*items, "bundle header", "bundle header", "gutter"))
        glyph = rng.choice((*_GLYPHS, "smudge"))
        receipts = dict(
            zip(items, rng.choices(("in", "out", "missing"), weights=(6, 3, 2), k=2))
        )
        yield f"{key:x}", (f"{image:x}", printed, items, where, glyph, receipts)


_BUNDLES = dict(_bundles())


def _scan(bundle):
    image, printed, _, where, glyph, _ = _BUNDLES[bundle]
    return {"scan": image, "edition": printed, "mark": glyph, "at": where}


def _item_key(edition):
    return {"mark": _RULES[edition][0]}


def _bundle_key(edition):
    return {"mark": _RULES[edition][1]}


def _receipts(bundle):
    receipts = _BUNDLES[bundle][5]
    return {
        "intake": ", ".join(f"{item}: {receipt}" for item, receipt in receipts.items())
    }


def _preview(bundle, scan):
    image, printed, items, where, glyph, receipts = _BUNDLES[bundle]
    if image != scan:
        return {"draft": "No preview: scan does not match the bundle"}
    item_mark, bundle_mark = _RULES[printed]
    if where in items and glyph == item_mark:
        scope = (where,)
    elif where == "bundle header" and glyph == bundle_mark:
        scope = items
    else:
        return {
            "draft": "No preview: the edition's rule and placement do not establish a return"
        }
    exceptions = [
        f"{item}: {receipts[item]}" for item in scope if receipts[item] != "in"
    ]
    if exceptions:
        return {
            "draft": f"No preview: the claimed scope lacks check-in ({', '.join(exceptions)})"
        }
    if len(scope) == 1:
        return {"draft": f"Preview: return {where} only; leave bundle open"}
    return {
        "draft": f"Preview: return both items ({', '.join(items)}) and close bundle"
    }


def _cases(rng, count):
    bundles = tuple(_BUNDLES)
    for _ in range(count):
        bundle = rng.choice(bundles)
        yield {"bundle": bundle, "edition": _BUNDLES[bundle][1]}


_BUNDLE = Parameter(("bundle", "bundle_ref"))
_EDITION = Parameter(("edition", "card_printing"))
_SCAN = Parameter(("scan", "card_image"))


def _read(tool, parameter, prompts, answer):
    return Task(
        tool,
        (
            (
                User(prompts),
                Call(tool, **{parameter: "{" + parameter + "}"}),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SCHEMA = Schema(
    id="stationery_lending_punch_partial_return_mark_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "scan",
            ("read_return_card", "inspect_return_punch"),
            (
                "Read the mark, edition and placement on a bundle card.",
                "Find the scan and raw return punch.",
            ),
            (_BUNDLE,),
        ),
        Tool(
            "item_key",
            ("read_item_return_key", "item_box_punch_rule"),
            (
                "Read the edition's return convention for a single item box.",
                "Find the return glyph valid in an item box.",
            ),
            (_EDITION,),
        ),
        Tool(
            "bundle_key",
            ("read_bundle_return_key", "header_punch_rule"),
            (
                "Read the edition's return convention for the bundle header.",
                "Find the whole-bundle glyph valid in the header.",
            ),
            (_EDITION,),
        ),
        Tool(
            "receipts",
            ("read_item_checkins", "list_intake_slips"),
            (
                "Show the independent receipt status for each item.",
                "Read intake slips, not card marks.",
            ),
            (_BUNDLE,),
        ),
        Tool(
            "preview",
            ("preview_scoped_return", "draft_local_return"),
            (
                "Preview, never save, a return only when the full marked scope has intake receipts.",
                "Check scan scope and independent check-ins; draft only corroborated returns.",
            ),
            (_BUNDLE, _SCAN),
        ),
    ),
    tasks=(
        _read(
            "scan",
            "bundle",
            (
                "What punch is visible on bundle {bundle}'s card, and where is it?",
                "Read the raw mark and printing on the card for {bundle}.",
                "Give me the scan and placement for the punch on {bundle}, without interpreting it.",
            ),
            "Scan {result.scan}, {result.edition}: {result.mark} at {result.at}.",
        ),
        _read(
            "item_key",
            "edition",
            (
                "What mark in an item box records a return in the {edition} edition?",
                "Read the {edition} convention for a single-item box, not the bundle header.",
                "Which glyph goes in an item box on a {edition} card to mark that item returned?",
            ),
            "The item box uses {result.mark}.",
        ),
        _read(
            "bundle_key",
            "edition",
            (
                "Which punch in the header of a {edition} card records a whole-bundle return?",
                "Read the {edition} bundle-header return key, not the marks for individual boxes.",
                "What glyph in the {edition} header means the entire bundle is back?",
            ),
            "The bundle header uses {result.mark}.",
        ),
        _read(
            "receipts",
            "bundle",
            (
                "Which items have check-in slips for {bundle}? Don't interpret punches or draft any return.",
                "For bundle {bundle}, show recorded intake item by item, including missing slips.",
                "Read the independent intake receipts for {bundle}; don't touch the loan record.",
            ),
            "Intake: {result.intake}.",
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "For {bundle}, preview a return using the punch only if slips confirm its full scope. Don't save.",
                            "Can you draft an unsaved return for {bundle}? Check the card rules and every item the punch claims.",
                            "Compare {bundle}'s card with the intake slips. Preview only if they confirm everything the mark covers.",
                        )
                    ),
                    Call("scan", bundle="{bundle}", save_as="card"),
                    Call("preview", bundle="{bundle}", scan="{card.scan}"),
                    Assistant(("{result.draft}. No record was changed.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("scan", _scan),
        ("item_key", _item_key),
        ("bundle_key", _bundle_key),
        ("receipts", _receipts),
        ("preview", _preview),
    )
}
