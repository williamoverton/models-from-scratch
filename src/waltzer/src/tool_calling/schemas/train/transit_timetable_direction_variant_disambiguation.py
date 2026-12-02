"""Identify published direction variants from terminal and stop sequence evidence."""

from itertools import permutations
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


def _catalog():
    rng = Random(58139)
    names = (
        "Beech",
        "Foundry",
        "Pearl",
        "Quay",
        "Hilltop",
        "Library",
        "Arena",
        "Garden",
        "College",
        "Juniper",
        "Elm",
        "Civic",
        "Calder",
        "Old Mill",
    )
    routes, packets, patterns, signs = {}, {}, {}, {}
    refs = rng.sample(range(10000, 99999), 768 * 4)
    route_refs, packet_refs, sign_refs = (
        rng.sample(range(1000, 9999), 768) for _ in range(3)
    )
    corridors = rng.sample(list(permutations(names, 3)), 768)
    for i, (route, packet, sign, corridor) in enumerate(
        zip(route_refs, packet_refs, sign_refs, corridors, strict=True)
    ):
        route, packet, sign = f"R{route}", f"P{packet}", f"S{sign}"
        origin, dest, other = corridor
        stop, *branches = rng.sample(
            [name for name in names if name not in corridor], 5
        )
        serves = set(rng.sample(range(3), rng.randrange(4)))
        rows = []
        for j, ref in enumerate(refs[4 * i : 4 * i + 4]):
            terminal = dest if j < 3 else other
            middle = [branches[j]]
            if j in serves or j == 3:
                middle.insert(rng.randrange(2), stop)
            rows.append((f"D{ref}", (origin, *middle, terminal)))
        rng.shuffle(rows)
        routes[route] = (packet, dest, stop)
        packets[packet] = tuple(rows)
        patterns.update(rows)
        ref, sequence = rng.choice(rows)
        observed = rng.choice(
            (sequence[-1], sequence[-1], sequence[-1], sequence[0], "unreadable")
        )
        signs[sign] = (route, ref, observed)
    return routes, packets, patterns, signs


ROUTES, PACKETS, PATTERNS, SIGNS = _catalog()


def _index(route):
    packet, _, _ = ROUTES[route]
    return {"packet": packet}


def _sequences(packet):
    rows = PACKETS[packet]
    return {
        "origin": rows[0][1][0],
        "rows": "; ".join(f"{ref}: {' > '.join(seq[1:])}" for ref, seq in rows),
    }


def _preview(direction):
    sequence = PATTERNS[direction]
    return {"terminal": sequence[-1], "sequence": " > ".join(sequence)}


def _sign(sign):
    _, direction, observed = SIGNS[sign]
    return {"direction": direction, "observed": observed}


def _terminals(packet):
    rows = PACKETS[packet]
    return {
        "origin": rows[0][1][0],
        "terminals": "; ".join(f"{ref} → {seq[-1]}" for ref, seq in rows),
    }


def _cases(rng, count):
    for sign in rng.sample(tuple(SIGNS), count):
        route, direction, observed = SIGNS[sign]
        packet, dest, stop = ROUTES[route]
        to_destination = [ref for ref, seq in PACKETS[packet] if seq[-1] == dest]
        matching = [ref for ref in to_destination if stop in PATTERNS[ref][1:-1]]
        if len(matching) == 1:
            answer = f"Use {matching[0]}: it ends at {dest} and calls at {stop}."
        elif matching:
            labels = ", ".join(matching)
            answer = f"{labels} all reach {dest} via {stop}. Which of those direction references or intervening stops do you need?"
        else:
            labels = ", ".join(to_destination)
            answer = f"{labels} reach {dest}, but none calls at {stop}. Is the requested stop or destination different?"
        if observed == "unreadable":
            check = (
                "The independent sign is unreadable, so it cannot confirm the preview."
            )
        elif observed == PATTERNS[direction][-1]:
            check = "The independent sign agrees with the preview."
        else:
            check = (
                "The independent sign disagrees; don't use it to select a direction."
            )
        yield {
            "route": route,
            "packet": packet,
            "direction": direction,
            "sign": sign,
            "dest": dest,
            "stop": stop,
            "answer": answer,
            "check": check,
        }


ROUTE = Parameter(("route", "line_ref"))
PACKET = Parameter(("packet", "sequence_ref"))
DIRECTION = Parameter(("direction", "pattern_ref"))
SIGN = Parameter(("sign", "sign_ref"))
SCHEMA = Schema(
    "transit_timetable_direction_variant_disambiguation",
    (
        Tool(
            "index",
            ("read_route_index", "get_pattern_packet"),
            (
                "Find the published sequence packet for a route.",
                "Read the route-to-pattern packet index.",
            ),
            (ROUTE,),
        ),
        Tool(
            "sequences",
            ("read_branch_sequences", "get_ordered_stops"),
            (
                "Read full ordered stop lists and exact direction refs.",
                "Show each branch's published path from origin to terminal.",
            ),
            (PACKET,),
        ),
        Tool(
            "preview",
            ("preview_direction", "render_direction_card"),
            (
                "Preview the rider card for one exact direction ref; no selection is saved.",
                "Show the path and expected terminal for a known direction.",
            ),
            (DIRECTION,),
        ),
        Tool(
            "sign",
            ("read_observed_headsign", "get_sign_archive"),
            (
                "Read an independently recorded vehicle sign and its direction ref.",
                "Look up the observed terminal from a sign archive entry.",
            ),
            (SIGN,),
        ),
        Tool(
            "terminals",
            ("read_terminal_index", "list_branch_ends"),
            (
                "List direction refs by their published terminals, without intermediate stops.",
                "Show which terminal each branch reaches.",
            ),
            (PACKET,),
        ),
    ),
    (
        Task(
            "find_direction",
            (
                (
                    User(
                        (
                            "On {route}, which direction gets to {dest} and calls at {stop}?",
                            "I'm riding {route} toward {dest} and need it to stop at {stop}. Which pattern?",
                            "Find the direction reference on {route} for a trip ending at {dest} that serves {stop}.",
                        )
                    ),
                    Call("index", route="{route}", save_as="index"),
                    Call("sequences", packet="{index.packet}"),
                    Assistant(("{answer}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_sequence",
            (
                (
                    User(
                        (
                            "Show the ordered stops for all directions in {packet}.",
                            "Read every branch path in {packet}, with its exact direction reference.",
                            "List the full stop sequences in {packet}; include the direction labels.",
                        )
                    ),
                    Call("sequences", packet="{packet}"),
                    Assistant(("All start at {result.origin}. Then {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_card",
            (
                (
                    User(
                        (
                            "Preview the rider card for direction {direction}; don't set a direction.",
                            "What does the unsaved card for the exact direction {direction} show?",
                            "Show me a read-only direction preview for {direction}.",
                        )
                    ),
                    Call("preview", direction="{direction}"),
                    Assistant(("Preview only, {direction}: {result.sequence}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_sign",
            (
                (
                    User(
                        (
                            "Does sign observation {sign} agree with the preview for its direction?",
                            "Compare archived headsign {sign} with the expected terminal for that exact pattern.",
                            "Verify the direction's terminal against the independently recorded sign {sign}.",
                        )
                    ),
                    Call("sign", sign="{sign}", save_as="sign_read"),
                    Call("preview", direction="{sign_read.direction}"),
                    Assistant(
                        (
                            "{sign_read.direction}: observed {sign_read.observed}; preview terminal {result.terminal}. {check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "list_terminals",
            (
                (
                    User(
                        (
                            "Which terminal does each direction in {packet} end at? No intermediate stops.",
                            "Give just the direction refs and terminals for {packet}.",
                            "Read the terminal index for {packet}; I don't need the full paths.",
                        )
                    ),
                    Call("terminals", packet="{packet}"),
                    Assistant(("{result.terminals}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "sequences": (direct_case, _sequences),
    "preview": (direct_case, _preview),
    "sign": (direct_case, _sign),
    "terminals": (direct_case, _terminals),
}
