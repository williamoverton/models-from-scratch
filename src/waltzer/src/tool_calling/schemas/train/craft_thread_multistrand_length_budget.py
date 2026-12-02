"""Budget whole craft motifs against simultaneous strand use by color."""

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


def _cards():
    rng = Random(755109)
    card_ids = rng.sample(range(1000, 10000), 440)
    tray_ids = rng.sample(range(1000, 10000), 440)
    kinds = [i % 5 for i in range(440)]
    rng.shuffle(kinds)
    for card_id, tray_id, kind in zip(card_ids, tray_ids, kinds):
        colors = rng.sample(
            ("rust", "plum", "moss", "gold", "teal", "cream", "rose", "ink"), 3
        )
        strands = [
            (rng.randint(2, 4), rng.randint(6, 15)),
            (rng.randint(1, 3), rng.randint(6, 15)),
            (rng.randint(1, 3), rng.randint(6, 15)),
        ]
        costs = [n * cm for n, cm in strands]
        cap = rng.randint(2, 8)
        stock = [
            cap * costs[0],
            (cap + rng.randint(1, 3)) * costs[1],
            (cap + 2) * costs[2],
        ]
        if kind == 1:
            stock[1] = cap * costs[1] + rng.randrange(costs[1])
        elif kind == 2:
            stock[rng.randrange(3)] = None
        elif kind == 3:
            stock[0] += rng.randrange(1, costs[0])
        elif kind == 4:
            stock[0] = rng.randrange(costs[0])
        evidence = list(zip(colors, strands, stock))
        rng.shuffle(evidence)
        yield f"F{card_id}", f"T{tray_id}", evidence


CARDS = {card: (tray, rows) for card, tray, rows in _cards()}
TRAYS = {tray: rows for tray, rows in CARDS.values()}


def _recipe(card):
    tray, rows = CARDS[card]
    strands = ", ".join(f"{color} {n}x{cm}" for color, (n, cm), _ in rows)
    return {"strand_cm": strands, "tray": tray}


def _lengths(tray):
    summary = ", ".join(
        f"{color} {'?' if cm is None else cm}" for color, _, cm in TRAYS[tray]
    )
    return {"usable_cm": summary}


def _needs(card, tray):
    assigned, rows = CARDS[card]
    if assigned != tray:
        raise ValueError("Tray does not match motif card")
    return [(color, n * cm, have) for color, (n, cm), have in rows]


def _capacity(card, tray):
    rows = _needs(card, tray)
    limits = [(color, cm // cost) for color, cost, cm in rows if cm is not None]
    bound = min(limit for _, limit in limits)
    missing = [color for color, _, cm in rows if cm is None]
    if missing and bound > 0:
        return {
            "finding": f"Exact count unknown: {', '.join(missing)} unmeasured; known stock permits at most {bound}"
        }
    limiting = ", ".join(color for color, limit in limits if limit == bound)
    exact = ", ".join(
        color for color, cost, cm in rows if cm is not None and cm == cost * bound
    )
    detail = f"; exact use: {exact}" if exact else ""
    return {"finding": f"{bound} complete motifs; limiting colors: {limiting}{detail}"}


def _quota(card, tray, motifs):
    short, unknown = [], []
    for color, cost, cm in _needs(card, tray):
        required = cost * int(motifs)
        if cm is None:
            unknown.append(f"{color} ({required} cm needed)")
        elif cm < required:
            short.append(f"{color} {required - cm} cm short")
    if short or unknown:
        finding = "; ".join(
            (["Short: " + ", ".join(short)] if short else [])
            + (["Unmeasured: " + ", ".join(unknown)] if unknown else [])
        )
        return {"finding": finding}
    return {"finding": f"Known usable stock covers all {motifs} motifs"}


def _compare(tray, color, observed_cm):
    stocked = next(cm for name, _, cm in TRAYS[tray] if name == color)
    if stocked is None:
        return {
            "finding": f"{color}: no recorded length to compare with {observed_cm} cm"
        }
    if stocked != int(observed_cm):
        return {
            "finding": f"{color}: log says {stocked} cm; bench measurement says {observed_cm} cm"
        }
    return {"finding": f"{color}: log and bench measurement both say {stocked} cm"}


def _cases(rng, count):
    for card in rng.sample(list(CARDS), count):
        tray, rows = CARDS[card]
        color, (_, strand_cm), logged = rng.choice(rows)
        observed = logged if logged is not None else strand_cm * rng.randint(2, 10)
        observed += rng.choice((0, 0, 2, 5, 7))
        yield {
            "card": card,
            "tray": tray,
            "color": color,
            "observed": observed,
            "motifs": rng.randint(2, 10),
        }


CARD = Parameter(("card", "motif_ref"))
TRAY = Parameter(("tray", "thread_bin"))
RECIPE = Call("recipe", card="{card}", save_as="spec")

SCHEMA = Schema(
    "craft_thread_multistrand_length_budget",
    (
        Tool(
            "recipe",
            ("motif_strand_card", "thread_recipe"),
            (
                "Read strands × cm per strand by color, plus assigned tray.",
                "Get the card's simultaneous strand needs and tray.",
            ),
            (CARD,),
        ),
        Tool(
            "lengths",
            ("read_usable_thread", "tray_color_lengths"),
            (
                "Read usable cm by tray color; ? is unmeasured.",
                "List measured usable color lengths, leaving gaps unknown.",
            ),
            (TRAY,),
        ),
        Tool(
            "capacity",
            ("count_whole_motifs", "motif_thread_capacity"),
            (
                "Find the whole-motif limit and bottlenecks for a card and its tray.",
                "Compute complete motifs from simultaneous color use; flag missing cm.",
            ),
            (CARD, TRAY),
        ),
        Tool(
            "quota",
            ("check_motif_quota", "thread_shortage_for_run"),
            (
                "Check a requested motif count for shortages or unmeasured colors.",
                "Compare one whole-motif quota with the assigned tray.",
            ),
            (CARD, TRAY, Parameter(("motifs", "whole_count"))),
        ),
        Tool(
            "compare",
            ("compare_thread_measurement", "audit_logged_length"),
            (
                "Compare a bench measurement in cm with the independent tray log.",
                "Check observed usable cm for one color against its recorded length.",
            ),
            (
                TRAY,
                Parameter(("color", "thread_color")),
                Parameter(("observed_cm", "bench_cm")),
            ),
        ),
    ),
    (
        Task(
            "read_recipe",
            (
                (
                    User(
                        (
                            "What's on motif card {card}: strand count and cm per strand for each color, and which tray?",
                            "Read the thread requirements and tray reference on {card}; don't check inventory yet.",
                            "For one motif on {card}, list the simultaneous strand lengths by color and its assigned tray.",
                        )
                    ),
                    RECIPE,
                    Assistant(
                        (
                            "Strands × cm each: {spec.strand_cm}. Assigned tray: {spec.tray}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "tray_without_card",
            (
                (
                    User(
                        (
                            "Read usable thread lengths from {tray}. I don't have the motif card yet, so no planning or holds.",
                            "Just list usable cm by color in {tray}; I haven't chosen a motif.",
                            "What lengths are measured in tray {tray}? Don't estimate a production count without a card.",
                        )
                    ),
                    Call("lengths", tray="{tray}"),
                    Assistant(
                        (
                            "Usable cm: {result.usable_cm} (? = unmeasured). I need a motif card for a count.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "maximum",
            (
                (
                    User(
                        (
                            "How many complete motifs can I make from {card}'s assigned tray? Include limiting colors and exact use; don't guess missing stock.",
                            "For motif card {card}, find the whole-run limit across all colors, using the assigned tray. Flag unknowns and exact fits.",
                            "Use the tray linked from {card}. What's the maximum number of whole motifs, and which colors limit it or run out exactly? Leave unmeasured lengths unknown.",
                        )
                    ),
                    RECIPE,
                    Call("capacity", card="{card}", tray="{spec.tray}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_quota",
            (
                (
                    User(
                        (
                            "Can card {card} and tray {tray} cover {motifs} whole motifs? Give known shortages and unmeasured colors.",
                            "I need {motifs} of the motif on {card}. Check {tray} for that quantity and list anything short or unknown.",
                            "Check {motifs} complete motifs against card {card} and tray {tray}. Don't infer stock where there is no measurement.",
                        )
                    ),
                    Call("quota", card="{card}", tray="{tray}", motifs="{motifs}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_bench_note",
            (
                (
                    User(
                        (
                            "At the bench I measured {observed} usable cm of {color} in {tray}. Does that match the log? Don't update it.",
                            "Compare my {tray} measurement of {observed} cm for {color} with the tray record; check only.",
                            "I wrote down {color}: {observed} cm for tray {tray}. Tell me whether the existing usable-length entry agrees.",
                        )
                    ),
                    Call(
                        "compare",
                        tray="{tray}",
                        color="{color}",
                        observed_cm="{observed}",
                    ),
                    Assistant(("{result.finding}. No record changed.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("recipe", _recipe),
        ("lengths", _lengths),
        ("capacity", _capacity),
        ("quota", _quota),
        ("compare", _compare),
    )
}
