"""Audit per-region sourcing of a partial fictional box-art reconstruction."""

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


EDITIONS = ("Reed", "Frost", "Clover", "Tide")
TRIOS = (
    ("badge", "ribbon", "border"),
    ("arch", "seal", "trim"),
    ("crest", "banner", "corner"),
)


def _catalog():
    rng = Random(62041)
    records = {}
    for number, ticket in zip(
        rng.sample(range(12000, 98000), 800), rng.sample(range(12000, 98000), 800)
    ):
        edition = rng.choice(EDITIONS)
        regions = rng.choice(TRIOS)
        sources = {}
        for region in regions:
            medium = rng.choice(("crop", "crop", "sketch", "unlogged"))
            plate = rng.choice(
                (edition, rng.choice([item for item in EDITIONS if item != edition]))
            )
            sources[region] = {
                "medium": medium,
                "edition": plate if medium == "crop" else None,
                "ref": f"P{rng.randrange(1000, 9999)}"
                if medium != "unlogged"
                else None,
            }
        records[f"M{number}"] = {
            "edition": edition,
            "ledger": f"L{ticket}",
            "regions": regions,
            "sources": sources,
            "missing": rng.choice(
                ("back panel", "left flap", "top flap", "barcode strip")
            ),
            "recipe": rng.choice(("ink wash", "colored pencil", "stipple", "graphite")),
            "scale": rng.choice(("1:12", "1:16", "1:24", "1:32")),
        }
    return records


CATALOG = _catalog()
LEDGERS = {row["ledger"]: row["sources"] for row in CATALOG.values()}


def _plan(mockup):
    row = CATALOG[mockup]
    return {"edition": row["edition"], "ledger": row["ledger"], "omits": row["missing"]}


def _sources(ledger):
    return LEDGERS[ledger]


def _source(ledger, region):
    return _sources(ledger)[region]


def _notes(mockup):
    row = CATALOG[mockup]
    return {"technique": row["recipe"], "scale": row["scale"]}


def _editions(mockup):
    edition = CATALOG[mockup]["edition"]
    return {
        "target": edition,
        "variants": [item for item in EDITIONS if item != edition],
    }


def _describe(region, source, target):
    medium, edition, ref = (source[key] for key in ("medium", "edition", "ref"))
    if medium == "unlogged":
        return f"{region}: unverified, no source logged"
    if medium == "sketch":
        return f"{region}: inferred from sketch {ref}"
    if edition != target:
        return f"{region}: {edition} variant crop {ref}"
    return f"{region}: {edition} original crop {ref}"


def _cases(rng, count):
    for mockup in rng.sample(tuple(CATALOG), count):
        row = CATALOG[mockup]
        region = rng.choice(row["regions"])
        yield {
            "mockup": mockup,
            "ledger": row["ledger"],
            "region": region,
            "credits": "; ".join(
                _describe(area, row["sources"][area], row["edition"])
                for area in row["regions"]
            ),
        }


MOCKUP = Parameter(("mockup", "board"))
LEDGER = Parameter(("ledger", "source_register"))
PLAN = Call("plan", mockup="{mockup}", save_as="plan")

SCHEMA = Schema(
    "miniature_box_art_reconstruction_source_boundary",
    (
        Tool(
            "plan",
            ("read_board_plan", "reconstruction_scope"),
            (
                "Read the mockup's target edition, omission and source ledger.",
                "Get reconstruction scope and ledger key.",
            ),
            (MOCKUP,),
        ),
        Tool(
            "sources",
            ("read_source_ledger", "list_region_sources"),
            (
                "Read all region source records for one ledger.",
                "List actual plate editions and media by region.",
            ),
            (LEDGER,),
        ),
        Tool(
            "source",
            ("read_region_record", "lookup_region_source"),
            (
                "Get the raw source record for one region in a ledger.",
                "Read a single region's provenance entry.",
            ),
            (LEDGER, Parameter(("region", "box_area"))),
        ),
        Tool(
            "notes",
            ("read_mockup_notes", "board_finish_notes"),
            (
                "Get the mockup's rendering method and scale.",
                "Read the finish recipe and prototype scale.",
            ),
            (MOCKUP,),
        ),
        Tool(
            "editions",
            ("list_box_editions", "read_variant_register"),
            (
                "List the target and other editions by mockup.",
                "Read the edition roster, not region evidence.",
            ),
            (MOCKUP,),
        ),
    ),
    (
        Task(
            "credit_boundary",
            (
                (
                    User(
                        (
                            "Credit each reconstructed region of {mockup}: original crop, variant, inference or unknown. State what's missing.",
                            "Audit provenance by area for {mockup}. Separate target crops from other editions and guessed art; flag the limit.",
                            "I need source credits for {mockup}, not a full-original label. Check the target against the region ledger and note gaps.",
                        )
                    ),
                    PLAN,
                    Call("sources", ledger="{plan.ledger}"),
                    Assistant(
                        (
                            "{credits}. {plan.omits} is omitted, so this is a partial mockup, not a full original.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "scope_only",
            (
                (
                    User(
                        (
                            "Which edition is {mockup} aiming for and what does the board leave out? No sourcing audit yet.",
                            "Get the scope card for {mockup}, including the omission. Hold off on approving the reconstruction.",
                            "For {mockup}, tell me the intended edition, missing area, and ledger key; don't certify anything.",
                        )
                    ),
                    PLAN,
                    Assistant(
                        (
                            "{plan.edition} target; omits {plan.omits}. Source ledger: {plan.ledger}. No certification made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "one_source",
            (
                (
                    User(
                        (
                            "Read just the raw {region} record from ledger {ledger}.",
                            "In {ledger}, what source is logged for the {region}? Don't infer a target edition.",
                            "Pull the {region} entry in {ledger}: I need its recorded medium, edition and reference only.",
                        )
                    ),
                    Call("source", ledger="{ledger}", region="{region}"),
                    Assistant(
                        (
                            "{region}: medium {result.medium}, edition {result.edition}, reference {result.ref}. "
                            "An unlogged source has no reference; a logged sketch has a reference but no applicable edition.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "finish",
            (
                (
                    User(
                        (
                            "What's the technique and scale in the notes for {mockup}?",
                            "Read the finish recipe for prototype {mockup} and include its scale.",
                            "I'm reproducing the mockup treatment, not the art sources. Which method and scale does {mockup} use?",
                        )
                    ),
                    Call("notes", mockup="{mockup}"),
                    Assistant(
                        (
                            "The mockup notes specify {result.technique} at {result.scale}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "variant_roster",
            (
                (
                    User(
                        (
                            "List the alternate print editions for {mockup}, with its target edition.",
                            "Pull the edition roster for {mockup}; don't look up individual crop sources.",
                            "What variants could I compare with the planned edition of {mockup}?",
                        )
                    ),
                    Call("editions", mockup="{mockup}"),
                    Assistant(
                        (
                            "The target is {result.target}; other editions are {result.variants}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "plan": (direct_case, _plan),
    "sources": (direct_case, _sources),
    "source": (direct_case, _source),
    "notes": (direct_case, _notes),
    "editions": (direct_case, _editions),
}
