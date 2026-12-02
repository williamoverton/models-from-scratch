"""Select accessible packs by exact approval, stock and physical insert edition."""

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

FORMATS = ("large print", "braille", "tactile", "plain text")


def _selection(rows, approved, edition):
    stocked = [pack for pack in approved if rows[pack][4] == "complete"]
    matches = [pack for pack in stocked if rows[pack][5] == edition]
    wrong = [pack for pack in stocked if rows[pack][5] != edition]
    return stocked, matches, wrong


def _fixtures():
    rng = Random(2842)
    sources, packs = {}, {}
    pools = {
        key: [] for key in ("no_approval", "no_complete", "wrong_editions", "verified")
    }
    codes = iter(rng.sample(range(1000, 9900), 6000))
    for _ in range(500):
        source = f"P{next(codes)}"
        form = rng.choice(FORMATS)
        other_form = rng.choice(tuple(item for item in FORMATS if item != form))
        content = f"E{rng.randrange(10, 70)}r{rng.randrange(2, 8)}"
        wrong = content[:-1] + str(int(content[-1]) - 1)
        title = rng.choice(("Seashore", "Kites", "Mosaic", "Orchard", "Sundial"))
        candidates = [
            (wrong, form, True, True),
            (content, form, False, True),
            (content, form, True, False),
            (content, other_form, True, True),
        ]
        candidates.extend([(content, form, True, True)] * rng.randrange(3))
        rng.shuffle(candidates)
        refs = []
        eligible = []
        for edition, style, complete, endorsed in candidates:
            pack = f"P{next(codes)}"
            refs.append(pack)
            stock = rng.choice(("complete", "complete", "partial", "none"))
            # A separate packing inspection can disagree with the listed metadata.
            actual = rng.choice((edition, edition, edition, wrong))
            packs[pack] = (edition, style, complete, endorsed, stock, actual)
            if (edition, style, complete, endorsed) == (content, form, True, True):
                eligible.append(pack)
        sources[source] = (title, content, form, refs, eligible)
        stocked, matches, _ = _selection(packs, eligible, content)
        if matches:
            outcome = "verified"
        elif stocked:
            outcome = "wrong_editions"
        else:
            outcome = "no_complete" if eligible else "no_approval"
        pools[outcome].append(source)
    return sources, packs, pools


SOURCES, PACKS, POOLS = _fixtures()


def _approved(source, format):
    _, edition, _, refs, _ = SOURCES[source]
    return {
        "edition": edition,
        "packs": ",".join(
            pack for pack in refs if PACKS[pack][:4] == (edition, format, True, True)
        )
        or "none",
    }


def _stock(packs):
    counts = [(pack, PACKS[pack][4]) for pack in packs.split(",")]
    return {
        "complete": ",".join(pack for pack, state in counts if state == "complete")
        or "none",
        "partial": ",".join(pack for pack, state in counts if state == "partial")
        or "none",
    }


def _browse(source, format):
    title, _, _, refs, _ = SOURCES[source]
    return {
        "title": title,
        "listings": ",".join(
            f"{p}:{PACKS[p][0]}" for p in refs if PACKS[p][1] == format
        )
        or "none",
    }


def _inspect(packs):
    return {
        "imprints": ", ".join(f"{pack}: {PACKS[pack][5]}" for pack in packs.split(","))
    }


def _label(pack):
    edition, style, full, endorsed, _, _ = PACKS[pack]
    return {
        "edition": edition,
        "format": style,
        "scope": "full" if full else "subset",
        "approval": "marked" if endorsed else "unmarked",
    }


def _cases(rng, count, *, outcome=None):
    for source in rng.choices(
        tuple(SOURCES) if outcome is None else POOLS[outcome], k=count
    ):
        _, edition, style, refs, approved = SOURCES[source]
        pack = (
            rng.choice(approved)
            if approved and rng.random() < 0.65
            else rng.choice(refs)
        )
        pair = ",".join(rng.sample(refs, 2))
        listed = pack in approved
        agreement = "match" if edition == PACKS[pack][5] else "differ"
        finding = (
            f"Registry lists {pack} as approved; editions {agreement}."
            if listed
            else f"Registry does not approve {pack} for this substitution; editions {agreement}."
        )
        _, matches, wrong = _selection(PACKS, approved, edition)
        yield {
            "source": source,
            "format": style,
            "pack": pack,
            "pair": pair,
            "finding": finding,
            "matches": ", ".join(matches) or "none",
            "wrong": ", ".join(wrong) or "none",
        }


SOURCE = Parameter(("source", "original_pack"))
FORMAT = Parameter(("format", "requested_medium"))
PACK = Parameter(("pack", "printed_pack"))
PACK_IDS = Parameter(("packs", "pack_ids"))
APPROVE = Call("approved", source="{source}", format="{format}", save_as="approval")
SELECT = User(
    (
        "Which complete packs in {format} can replace {source}? Only exact same-content approvals qualify.",
        "Find on-hand full {format} equivalents approved for the exact contents of {source}.",
        "For {source}, list only formally approved same-content {format} packs in complete stock.",
    )
)
STOCK = Call("stock", packs="{approval.packs}", save_as="stock")
INSPECT_STOCK = Call("inspect", packs="{stock.complete}")


def _lookup(tool, prompts, args, reply):
    return Task(
        tool, ((User(prompts), Call(tool, **args), Assistant((reply,))),), _cases
    )


SCHEMA = Schema(
    "puzzle_event_clue_pack_accessible_equivalence",
    (
        Tool(
            "approved",
            ("approved_pack_equivalents", "read_equivalence_register"),
            (
                "Find exact approved full-content substitutes in the requested format.",
                "Read same-edition whole-pack approvals for an original and format.",
            ),
            (SOURCE, FORMAT),
        ),
        Tool(
            "stock",
            ("read_pack_stock", "check_complete_packs"),
            (
                "Read complete or partial physical stock for comma-separated pack IDs.",
                "Find which listed packs have complete or partial copies on hand.",
            ),
            (PACK_IDS,),
        ),
        Tool(
            "browse",
            ("browse_pack_listings", "find_same_title_packs"),
            (
                "Find same-title listings in a format, regardless of approval or edition.",
                "Browse title matches without testing equivalence.",
            ),
            (SOURCE, FORMAT),
        ),
        Tool(
            "inspect",
            ("read_insert_imprint", "inspect_printed_edition"),
            (
                "Read physical insert editions for comma-separated pack IDs.",
                "Get the physically inspected imprints, not catalog labels, for the listed IDs.",
            ),
            (PACK_IDS,),
        ),
        Tool(
            "label",
            ("read_catalog_label", "get_pack_metadata"),
            (
                "Read listed edition, format, scope and approval mark for a pack.",
                "Get a pack's catalog label; not an exact-equivalence check.",
            ),
            (PACK,),
        ),
    ),
    (
        Task(
            "verified_replacements",
            (
                (
                    SELECT,
                    APPROVE,
                    STOCK,
                    INSPECT_STOCK,
                    Assistant(
                        (
                            "Verified replacements: {matches}. Wrong insert edition: {wrong}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="verified"),
        ),
        Task(
            "wrong_insert_editions",
            (
                (
                    SELECT,
                    APPROVE,
                    STOCK,
                    INSPECT_STOCK,
                    Assistant(
                        (
                            "No verified replacement. These complete packs have the wrong insert edition: {wrong}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="wrong_editions"),
        ),
        Task(
            "no_complete_stock",
            (
                (
                    SELECT,
                    APPROVE,
                    STOCK,
                    Assistant(
                        ("None of the approved {format} packs are in complete stock.",)
                    ),
                ),
            ),
            partial(_cases, outcome="no_complete"),
        ),
        Task(
            "no_exact_equivalent",
            (
                (
                    SELECT,
                    APPROVE,
                    Assistant(
                        ("No approved full-content {format} equivalent for {source}.",)
                    ),
                ),
            ),
            partial(_cases, outcome="no_approval"),
        ),
        _lookup(
            "approved",
            (
                "Which {format} packs does the registry approve for {source}, regardless of stock?",
                "Read exact whole-pack {format} approvals for {source}; no inventory check.",
                "List the approved same-content {format} equivalents of {source} even if unavailable.",
            ),
            {"source": "{source}", "format": "{format}"},
            "Registry-approved packs: {result.packs}.",
        ),
        _lookup(
            "stock",
            (
                "Of packs {pair}, which are physically complete and which are partial?",
                "Check stock only for these IDs: {pair}; report complete and partial copies.",
                "Give current complete and partial availability for {pair}, no equivalence check.",
            ),
            {"packs": "{pair}"},
            "Complete: {result.complete}; partial: {result.partial}.",
        ),
        _lookup(
            "browse",
            (
                "Browse same-title {format} listings for {source}; don't filter for approval.",
                "What {format} entries share the title of {source}, even across editions?",
                "Show the title matches and their editions for {source} in {format}.",
            ),
            {"source": "{source}", "format": "{format}"},
            "{result.title} listings: {result.listings}.",
        ),
        _lookup(
            "inspect",
            (
                "Read the physical insert imprint on {pack}.",
                "What edition is actually inside {pack}?",
                "Give the observed printed edition for {pack}, not its catalog label.",
            ),
            {"packs": "{pack}"},
            "Physical imprint: {result.imprints}.",
        ),
        _lookup(
            "label",
            (
                "What edition, format, scope and approval mark does the catalog label show for {pack}?",
                "Read {pack}'s listing metadata without inspecting the physical insert.",
                "Copy the catalog edition, medium, scope and approval mark on record for {pack}.",
            ),
            {"pack": "{pack}"},
            "{result.edition}, {result.format}, {result.scope}, approval {result.approval}.",
        ),
        Task(
            "audit_candidate",
            (
                (
                    User(
                        (
                            "Is {pack} on the exact {format} approval list for {source}, and does its insert edition match?",
                            "For a {format} substitution from {source} to {pack}, compare registry approval and physical imprint.",
                            "Check approval for {pack} as a {format} copy of {source}; independently compare the printed edition.",
                        )
                    ),
                    APPROVE,
                    Call("inspect", packs="{pack}"),
                    Assistant(
                        (
                            "{finding} Source edition {approval.edition}; physical imprint {result.imprints}.",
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
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("approved", _approved),
        ("stock", _stock),
        ("browse", _browse),
        ("inspect", _inspect),
        ("label", _label),
    )
}
