"""Compute hypothetical breakfast layout capacity from documented join losses."""

from itertools import permutations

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


def _join_rows(joins):
    return {
        code: int(loss) for code, loss in (row.split(":") for row in joins.split("/"))
    }


def _components(layout):
    return {
        "bare": ("A", "B", "C"),
        "AB": ("AB", "C"),
        "BC": ("A", "BC"),
        "ABC": ("ABC",),
    }[layout]


def _capacities(bases, layout, loss):
    standalone = dict(zip("ABC", map(int, bases.split("/")), strict=True))
    return {
        component: sum(standalone[table] for table in component)
        - (loss if len(component) > 1 else 0)
        for component in _components(layout)
    }


def _read_joins(joins):
    return {"options": "/".join(_join_rows(joins)), "losses": joins}


def _capacity(bases, joins, layout):
    losses = {"bare": 0, **_join_rows(joins)}
    if layout not in losses:
        return {"seats": "?", "note": "layout not documented"}
    places = _capacities(bases, layout, losses[layout])
    return {
        "seats": "/".join(f"{c}:{n}" for c, n in places.items()),
        "note": f"{sum(places.values())} seats total",
    }


def _arrange(bases, joins, parties):
    sizes = list(map(int, parties.split("/")))
    fits = {}
    for layout, loss in {"bare": 0, **_join_rows(joins)}.items():
        places = _capacities(bases, layout, loss)
        for first, second in permutations(places, 2):
            if places[first] >= sizes[0] and places[second] >= sizes[1]:
                fits.setdefault(layout, []).append(f"{first}+{second}")
    return {
        "fits": "; ".join(
            f"{code}: {', '.join(options)}" for code, options in fits.items()
        )
        or "none"
    }


def _read_card(card):
    return {"seats": card, "blank": card.count("?")}


def _compare(expected, observed):
    if expected == "?":
        return {"finding": "the join sheet does not establish this layout"}
    planned = dict(row.split(":") for row in expected.split("/"))
    card = dict(row.split(":") for row in observed.split("/"))
    differences = [
        component
        for component in planned
        if card[component] not in ("?", planned[component])
    ]
    if differences:
        return {"finding": "capacity differs at " + ", ".join(differences)}
    if "?" in card.values():
        return {"finding": "observed figures agree, but the card is incomplete"}
    return {"finding": "all component capacities agree"}


def _cases(rng, count):
    configurations = ("AB", "BC", "ABC")
    for _ in range(count):
        place = rng.choice(("Aster", "Beech", "Clover", "Dock", "Elm", "Fern", "Grove"))
        seats = {table: rng.randint(2, 6) for table in "ABC"}
        bases = "/".join(map(str, seats.values()))
        supported = rng.sample(configurations, rng.randint(1, 3))
        losses = {code: rng.randint(1, len(code) + 1) for code in configurations}
        layout = rng.choice(("bare", *configurations))
        joins = "/".join(f"{code}:{losses[code]}" for code in supported)
        parties = f"{rng.randint(2, 8)}/{rng.randint(2, 7)}"
        # The clerk's count is a separate observation and may omit seats or disagree.
        physical = {}
        for component in _components(layout):
            spots = [table for table in component for _ in range(seats[table])]
            blocked = (
                rng.sample(range(len(spots)), losses[layout])
                if len(component) > 1
                else ()
            )
            physical[component] = sum(i not in blocked for i in range(len(spots)))
        mode = rng.randrange(4)
        changed = rng.choice(tuple(physical))
        if mode == 1:
            physical[changed] += rng.choice((-1, 1))
        elif mode == 2:
            physical[changed] = "?"
        card = "/".join(f"{part}:{seats}" for part, seats in physical.items())
        yield dict(
            place=place,
            bases=bases,
            joins=joins,
            layout=layout,
            parties=parties,
            card=card,
        )


def _ask(evidence, *variants):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, alternate, *params):
    return Tool(
        id_, (id_, alias), (desc, alternate), tuple(Parameter(p) for p in params)
    )


JOINS = " {place} lists joined layouts and total loss per layout: {joins}. Bare is always allowed."
BASES = " Standalone seats A/B/C: {bases}."
LAYOUT = " Layout: {layout}. A code joins the named tables only."
CARD = " Independent seat count by resulting component: {card} (? uncounted)."
PARTIES = " Party sizes, first/second: {parties}. Keep parties whole and at different components."
BASE_PARAM = ("bases", "standalone_seats")
JOIN_PARAM = ("joins", "documented_losses")
LAYOUT_PARAM = ("layout", "join_code")
CARD_PARAM = ("card", "counted_places")
CAPACITY = Call(
    "capacity_by_component",
    save_as="computed",
    bases="{bases}",
    joins="{joins}",
    layout="{layout}",
)
COUNT = Call("read_count_card", save_as="observed", card="{card}")

SCHEMA = Schema(
    "breakfast_table_capacity_joined_tables",
    (
        _tool(
            "read_join_sheet",
            "list_approved_joins",
            "Read documented join codes and their total losses.",
            "Transcribe the supported joined layouts; do not infer other joins.",
            JOIN_PARAM,
        ),
        _tool(
            "capacity_by_component",
            "net_layout_seats",
            "Apply the listed loss to one layout and report component capacities.",
            "Calculate usable seats for one documented configuration.",
            BASE_PARAM,
            JOIN_PARAM,
            LAYOUT_PARAM,
        ),
        _tool(
            "compare_party_layouts",
            "find_whole_party_fits",
            "List all placements of two unsplit parties at distinct components.",
            "Compare layouts by whether both parties fit separately.",
            BASE_PARAM,
            JOIN_PARAM,
            ("parties", "group_sizes"),
        ),
        _tool(
            "read_count_card",
            "inspect_measured_seats",
            "Read the independent count and preserve blanks.",
            "Transcribe counted seats without filling in missing counts.",
            CARD_PARAM,
        ),
        _tool(
            "audit_component_counts",
            "reconcile_seat_totals",
            "Compare computed and independently counted capacities by component.",
            "Check each component for count differences or missing observations.",
            ("expected", "calculated_seats"),
            ("observed", "reported_seats"),
        ),
    ),
    (
        Task(
            "reference",
            (
                (
                    _ask(
                        JOINS,
                        "I haven’t approved any layout. Just read the join options and listed losses.",
                        "What joined configurations does the sheet actually document, and how many seats does each lose?",
                        "Read back the join schedule; leave all furniture alone.",
                    ),
                    Call("read_join_sheet", joins="{joins}"),
                    Assistant(
                        (
                            "Bare is allowed. Documented joins and losses: {result.losses}. No tables moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "capacity",
            (
                (
                    _ask(
                        BASES + JOINS + LAYOUT,
                        "What are the net capacities in this one proposed layout?",
                        "Work out the usable seats per component, but only if this layout is documented.",
                        "Calculate the component capacities and total after the specified loss; do not move tables.",
                    ),
                    CAPACITY,
                    Assistant(
                        (
                            "Capacity by component: {computed.seats} (? unknown); {computed.note}. No tables moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "arrangements",
            (
                (
                    _ask(
                        BASES + JOINS + PARTIES,
                        "Compare the available layouts and list every fit for our two parties.",
                        "Find all ways both parties fit, with one whole party per component. Include the bare layout if it works.",
                        "Which documented arrangements can serve both intact parties, and where could each party sit?",
                    ),
                    Call(
                        "compare_party_layouts",
                        bases="{bases}",
                        joins="{joins}",
                        parties="{parties}",
                    ),
                    Assistant(
                        (
                            "Fits (first party component + second party component): {result.fits}. No tables moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observations",
            (
                (
                    _ask(
                        LAYOUT + CARD,
                        "What did the count card actually record? Keep unknowns.",
                        "Read the measured capacities, not what we calculate from the join sheet.",
                        "Transcribe the component seat count and flag how many entries are blank.",
                    ),
                    COUNT,
                    Assistant(
                        (
                            "Recorded seats: {observed.seats}; uncounted components: {observed.blank}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    _ask(
                        BASES + JOINS + LAYOUT + CARD,
                        "Check the count card against the documented capacity for this layout.",
                        "Do the measured and calculated seat counts agree for each component?",
                        "Reconcile the independent seat count with the join-loss schedule without moving tables.",
                    ),
                    CAPACITY,
                    COUNT,
                    Call(
                        "audit_component_counts",
                        save_as="audit",
                        expected="{computed.seats}",
                        observed="{observed.seats}",
                    ),
                    Assistant(
                        (
                            "Computed: {computed.seats}; counted: {observed.seats}. Audit: {audit.finding}.",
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
    "read_join_sheet": (direct_case, _read_joins),
    "capacity_by_component": (direct_case, _capacity),
    "compare_party_layouts": (direct_case, _arrange),
    "read_count_card": (direct_case, _read_card),
    "audit_component_counts": (direct_case, _compare),
}
