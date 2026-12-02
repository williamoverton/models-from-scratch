"""Count distinct exhibitors and positioned tables without counting link rows."""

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


_EXHIBITORS = (
    "Fig Press",
    "Pond Books",
    "Fin Zines",
    "Moth Folio",
    "Ember Ink",
    "Rook Press",
    "Lark Editions",
    "Quill Books",
    "Oar Zines",
    "Fern Print",
    "Gorse Pages",
    "Kite Comics",
)


def _fixtures():
    rng = Random("many-to-many fair tables")
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * 384))
    listings, plans, walks, rosters, furniture = {}, {}, {}, {}, {}
    for _ in range(384):
        listing, plan, walk, roster, inventory = (f"{next(refs):05X}" for _ in range(5))
        exhibitors = rng.sample(_EXHIBITORS, rng.randint(2, 4))
        active_count = rng.randint(2, 4)
        tables = rng.sample(tuple("ABCDEFGHJKLM"), active_count + rng.randint(0, 3))
        active = tables[:active_count]
        links = {(exhibitor, rng.choice(active)) for exhibitor in exhibitors}
        links.update((rng.choice(exhibitors), table) for table in active)
        links.update(
            (rng.choice(exhibitors), rng.choice(active))
            for _ in range(rng.randint(0, 3))
        )
        link_rows = sorted(links)
        rng.shuffle(link_rows)
        listings[listing] = {"links": link_rows, "plan": plan}
        blanks = {table for table in tables if rng.randrange(3) == 0}
        slots = dict(zip(tables, rng.sample(range(11, 40), len(tables))))
        plans[plan] = {
            "positions": {
                table: None if table in blanks else slot
                for table, slot in slots.items()
            },
            "walk": walk,
        }
        # A layout check may see a table placed, absent, or moved after the plan was drawn.
        seen_blanks = blanks.copy()
        if rng.randrange(3) == 0:
            table = rng.choice(tables)
            if table in seen_blanks or rng.randrange(2):
                seen_blanks.discard(table)
                slots[table] = rng.randint(41, 49)
            else:
                seen_blanks.add(table)
        walks[walk] = {
            "positions": {
                table: None if table in seen_blanks else slot
                for table, slot in slots.items()
            }
        }
        advertised = rng.sample(exhibitors, rng.randint(1, len(exhibitors)))
        rosters[roster] = {"printed": advertised}
        furniture[inventory] = {
            "folding": rng.randint(1, 9),
            "fixed": rng.randint(1, 6),
        }
    return listings, plans, walks, rosters, furniture


_LISTINGS, _PLANS, _WALKS, _ROSTERS, _FURNITURE = _fixtures()


def _links(listing):
    return _LISTINGS[listing]


def _plan(plan):
    return _PLANS[plan]


def _walk(walk):
    return _WALKS[walk]


def _roster(roster):
    return _ROSTERS[roster]


def _inventory(inventory):
    return _FURNITURE[inventory]


def _position(position):
    return "unresolved" if position is None else str(position)


def _cases(rng, count):
    for listing, roster, inventory in rng.sample(
        list(zip(_LISTINGS, _ROSTERS, _FURNITURE)), count
    ):
        entry = _links(listing)
        links, plan = entry["links"], entry["plan"]
        mapped = _plan(plan)
        positions, seen = mapped["positions"], _walk(mapped["walk"])["positions"]
        exhibitors = sorted({exhibitor for exhibitor, _ in links})
        stall = rng.choice(exhibitors)
        linked = {table for _, table in links}
        positioned = {table for table in linked if positions.get(table) is not None}
        missing = sorted(linked - positioned)
        count_text = f"{len(exhibitors)} distinct exhibitors and {len(positioned)} positioned linked tables."
        if missing:
            count_text += f" Unresolved linked tables: {', '.join(missing)}."
        differences = [
            f"{table}: plan {_position(positions[table])}, check {_position(seen[table])}"
            for table in sorted(positions)
            if positions[table] != seen[table]
        ]
        audit = (
            "; ".join(differences) + "."
            if differences
            else "The layout check agrees with the plan on all entries."
        )
        yield {
            "listing": listing,
            "plan": plan,
            "roster": roster,
            "inventory": inventory,
            "stall": stall,
            "tables": ", ".join(
                sorted(table for exhibitor, table in links if exhibitor == stall)
            ),
            "counts": count_text,
            "audit": audit,
            "roster_names": ", ".join(_roster(roster)["printed"]),
            "mapped": "; ".join(
                f"{table}: {_position(pos)}" for table, pos in sorted(positions.items())
            ),
        }


SCHEMA = Schema(
    id="book_fair_listing_multi_table_deduplication",
    offer_all_tools=True,
    tools=(
        Tool(
            "links",
            ("read_exhibitor_table_links", "lookup_listing_pairs"),
            (
                "Read exhibitor-to-table pairs and the plan ref; either side can repeat.",
                "Return listing links as exhibitor/table pairs, with no position claims.",
            ),
            (Parameter(("listing", "listing_ref")),),
        ),
        Tool(
            "plan",
            ("read_table_positions", "lookup_plan_slots"),
            (
                "Read positions keyed by table, including unresolved entries and check ref.",
                "Get the map's table positions; null means no confirmed position.",
            ),
            (Parameter(("plan", "plan_ref")),),
        ),
        Tool(
            "walk",
            ("read_layout_check", "inspect_table_check"),
            (
                "Read separately observed table positions from a layout check.",
                "Retrieve independent position observations, including missing entries.",
            ),
            (Parameter(("walk", "check_ref")),),
        ),
        Tool(
            "roster",
            ("read_printed_roster", "lookup_program_names"),
            (
                "Read the advertised exhibitor names from a program roster.",
                "Get the exhibitor names actually printed in one roster.",
            ),
            (Parameter(("roster", "program_ref")),),
        ),
        Tool(
            "inventory",
            ("read_furniture_count", "lookup_table_stock"),
            (
                "Read folding and fixed table totals from the stock sheet.",
                "Get furniture counts without listing links or mapped positions.",
            ),
            (Parameter(("inventory", "stock_ref")),),
        ),
    ),
    tasks=(
        Task(
            "distinct_counts",
            (
                (
                    User(
                        (
                            "For listing {listing}, count unique exhibitors and unique linked tables with confirmed positions. Flag unresolved linked tables.",
                            "On {listing}, how many different exhibitors are linked and how many distinct linked tables have a map position? Mention any missing positions.",
                            "Use {listing} and its plan: give distinct exhibitor and positioned-table counts for the links, plus unresolved tables.",
                        )
                    ),
                    Call("links", save_as="entry", listing="{listing}"),
                    Call("plan", plan="{entry.plan}"),
                    Assistant(("{counts}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "tables_for_exhibitor",
            (
                (
                    User(
                        (
                            "Which table IDs does listing {listing} link to {stall}, regardless of position?",
                            "Read {listing} for {stall}. I want the linked tables, not the map slots.",
                            "List every table ID on {stall}'s listing links in {listing}, including shared tables.",
                        )
                    ),
                    Call("links", listing="{listing}"),
                    Assistant(("{stall} is linked to: {tables}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "plan_positions",
            (
                (
                    User(
                        (
                            "Transcribe plan {plan}'s table positions, including the blanks, without checking listing links.",
                            "Which slots are recorded on plan {plan}? Include unresolved tables.",
                            "For {plan}, give the position of each table as recorded on the plan.",
                        )
                    ),
                    Call("plan", plan="{plan}"),
                    Assistant(("As mapped: {mapped}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_positions",
            (
                (
                    User(
                        (
                            "Compare plan {plan} with its layout check and flag any position disagreements.",
                            "Do the independent layout observations match the table positions in {plan}?",
                            "Audit the positions on {plan} against its layout check, including unresolved slots.",
                        )
                    ),
                    Call("plan", save_as="map", plan="{plan}"),
                    Call("walk", walk="{map.walk}"),
                    Assistant(("{audit}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "advertised_names",
            (
                (
                    User(
                        (
                            "Which names were advertised on roster {roster}?",
                            "Read only the names printed in roster {roster}.",
                            "For the fair program roster {roster}, give me the exhibitors as printed.",
                        )
                    ),
                    Call("roster", roster="{roster}"),
                    Assistant(("Advertised: {roster_names}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stock_counts",
            (
                (
                    User(
                        (
                            "How many folding and fixed tables does stock sheet {inventory} record?",
                            "Read inventory {inventory}. I want furniture totals by type, not assigned tables.",
                            "Give the folding versus fixed table counts from {inventory}.",
                        )
                    ),
                    Call("inventory", inventory="{inventory}"),
                    Assistant(
                        (
                            "Stock sheet: {result.folding} folding and {result.fixed} fixed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "links": (direct_case, _links),
    "plan": (direct_case, _plan),
    "walk": (direct_case, _walk),
    "roster": (direct_case, _roster),
    "inventory": (direct_case, _inventory),
}
