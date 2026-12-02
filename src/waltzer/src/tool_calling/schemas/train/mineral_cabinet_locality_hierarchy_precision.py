"""Use only corroborated locality precision in fictional cabinet metadata."""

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


OUTCOMES = ("town", "region", "stale", "conflict")
REGIONS = (
    "Velm Fold",
    "Ternovar Reach",
    "Eldritchmere Tract",
    "Ordelune Belt",
    "Vosselin Range",
    "Marweth Vale",
)
TOWNS = (
    "Trimblefen",
    "Dalverwick",
    "Ploveret",
    "Kestrelune",
    "Ordlemoss",
    "Greylint",
    "Alderquill",
    "Tallowhush",
)


def _fixtures():
    rng = Random(34814)
    refs = iter(rng.sample(range(0x10000, 0x100000), len(OUTCOMES) * 192 * 3))
    cards, sheets, slips, public = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for index in range(192):
            card, sheet, slip = (f"{next(refs):05X}" for _ in range(3))
            region, different_region = rng.sample(REGIONS, 2)
            tentative, first_town, different_town = rng.sample(TOWNS, 3)
            second_region = different_region if outcome == "conflict" else region
            same_town = (first_town, first_town)
            other_towns = (
                (first_town, different_town),
                (first_town, "none"),
                ("none", different_town),
                ("none", "none"),
            )
            town_pairs = (
                (same_town,)
                if outcome == "town"
                else (*other_towns, same_town)
                if outcome == "conflict"
                else other_towns
            )
            first_town, second_town = town_pairs[index % len(town_pairs)]
            cards[card] = {
                "region": region,
                "town": tentative,
                "sheet": sheet,
                "slip": slip,
            }
            sheets[sheet] = {"region": region, "town": first_town}
            slips[slip] = {"region": second_region, "town": second_town}
            exported_town = (
                first_town
                if outcome == "town"
                else "none"
                if outcome == "region"
                else tentative
            )
            public[card] = {"region": region, "town": exported_town}
            pools[outcome].append({"card": card, "sheet_ref": sheet, "slip_ref": slip})
    return cards, sheets, slips, public, pools


CARDS, SHEETS, SLIPS, PUBLIC, POOLS = _fixtures()


def _card(card):
    return CARDS[card]


def _sheet(sheet):
    return SHEETS[sheet]


def _slip(slip):
    return SLIPS[slip]


def _patch(card, region, town):
    working = CARDS[card]
    sheet, slip = SHEETS[working["sheet"]], SLIPS[working["slip"]]
    common_town = sheet["town"] if sheet["town"] == slip["town"] else "none"
    approved = region == sheet["region"] == slip["region"] and town == common_town
    return {"status": "accepted" if approved else "refused"}


def _public(card):
    return PUBLIC[card]


def _cases(rng, count, *, outcome=None):
    return rng.sample(POOLS[outcome] if outcome else sum(POOLS.values(), []), count)


CORRECT = User(
    (
        "For card {card}, compare its caption sheet and intake slip. Replace the locality with the region they agree on, plus a town only if both name the same one there. If the regions differ, leave it alone. Check the public card after posting.",
        "Reconcile locality on {card} using both linked sources. Record the shared region and only a jointly named town; if no shared region, don't edit. Verify any edit on the public card.",
        "Card {card}: use the most specific locality the sheet and slip both support. Keep just the region if they don't support the same town there. Don't post without a common region, and verify what goes public.",
    )
)
REPLIES = {
    "town": "Both records support {result.town} in {result.region}, and the public card now shows both.",
    "region": "The records agree on {result.region} but not a named town. The public card now lists the region alone.",
    "stale": "Both records support {sheet.region} at region level only. The correction was accepted, but the public card still lists {result.town}, so I can't verify it.",
    "conflict": "The sheet names {sheet.region}, but the slip names {slip.region}. The sources don't agree on a region, so I left the card unchanged.",
}


def _correct(outcome):
    trace = (
        CORRECT,
        Call("card", card="{card}", save_as="working"),
        Call("sheet", sheet="{working.sheet}", save_as="sheet"),
        Call("slip", slip="{working.slip}", save_as="slip"),
    )
    if outcome != "conflict":
        town = "{sheet.town}" if outcome == "town" else "none"
        trace += (
            Call(
                "patch",
                card="{card}",
                region="{sheet.region}",
                town=town,
                save_as="posted",
            ),
            Call("public", card="{card}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


CARD = Parameter(("card", "card_key"))
SCHEMA = Schema(
    id="mineral_cabinet_locality_hierarchy_precision",
    tools=(
        Tool(
            "card",
            ("read_locality_working_card", "locality_card_sources"),
            (
                "Read the working locality and its source references.",
                "Look up the card's locality claim, sheet key and slip key.",
            ),
            (CARD,),
        ),
        Tool(
            "sheet",
            ("read_caption_sheet_locality", "lookup_caption_sheet"),
            (
                "Read the region and town named on a caption sheet.",
                "Find the caption sheet's own locality, or town none.",
            ),
            (Parameter(("sheet", "sheet_key")),),
        ),
        Tool(
            "slip",
            ("read_intake_slip_locality", "lookup_intake_slip"),
            (
                "Read the locality transcribed from the intake slip.",
                "Find the intake slip's region and optional town.",
            ),
            (Parameter(("slip", "slip_key")),),
        ),
        Tool(
            "patch",
            ("post_supported_locality", "replace_locality_fields"),
            (
                "Replace locality with corroborated region and town; town=none for region only.",
                "Post an agreed region and town, using none for the town if not agreed.",
            ),
            (
                CARD,
                Parameter(("region", "region_name")),
                Parameter(("town", "town_name")),
            ),
        ),
        Tool(
            "public",
            ("read_public_locality", "lookup_public_card_locality"),
            (
                "Read the separate public card's actual region and town.",
                "Check the published locality, not the working copy.",
            ),
            (CARD,),
        ),
    ),
    tasks=(
        *(_correct(outcome) for outcome in OUTCOMES),
        Task(
            "working",
            (
                (
                    User(
                        (
                            "For {card}, give the working locality and both source references without resolving them.",
                            "Read the internal locality claim and evidence keys on {card}.",
                            "What locality and source IDs are currently on working card {card}?",
                        )
                    ),
                    Call("card", card="{card}"),
                    Assistant(
                        (
                            "Working locality: {result.town}, {result.region}. Caption sheet {result.sheet}; intake slip {result.slip}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "sheet",
            (
                (
                    User(
                        (
                            "Transcribe locality from caption sheet {sheet_ref}, not the public card.",
                            "What does caption sheet {sheet_ref} give for region and town?",
                            "Read the raw locality fields on the caption sheet {sheet_ref}. No editing.",
                        )
                    ),
                    Call("sheet", sheet="{sheet_ref}"),
                    Assistant(
                        (
                            "Caption sheet — region: {result.region}; town: {result.town}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "slip",
            (
                (
                    User(
                        (
                            "Read the locality on intake slip {slip_ref}; don't change any cards.",
                            "What region and town does the intake slip {slip_ref} name?",
                            "Transcribe locality fields from slip {slip_ref} without reconciling other sources.",
                        )
                    ),
                    Call("slip", slip="{slip_ref}"),
                    Assistant(
                        ("Intake slip — region: {result.region}; town: {result.town}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "public",
            (
                (
                    User(
                        (
                            "What's the public locality on card {card}? Include its town field.",
                            "Read the rendered card {card}, not the draft or source notes. How specific is its locality?",
                            "For {card}, report just the locality actually published on the display.",
                        )
                    ),
                    Call("public", card="{card}"),
                    Assistant(
                        ("Public card — region: {result.region}; town: {result.town}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "card": _card,
        "sheet": _sheet,
        "slip": _slip,
        "patch": _patch,
        "public": _public,
    }.items()
}
