"""Interpret Mosaic Circuit overrides without changing the turn."""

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


_PIECES = (
    "arc",
    "bead",
    "bud",
    "disk",
    "fan",
    "fern",
    "kite",
    "leaf",
    "moon",
    "ring",
    "star",
    "wave",
)
_ZONES = (
    "arch",
    "bay",
    "bridge",
    "court",
    "dock",
    "dune",
    "field",
    "gate",
    "grove",
    "hall",
    "hill",
    "isle",
    "lawn",
    "path",
    "pond",
    "quay",
    "ridge",
    "yard",
)
_SOURCES = (
    "Alder",
    "Birch",
    "Chalk",
    "Dawn",
    "Elm",
    "Flint",
    "Gale",
    "Hazel",
    "Iris",
    "Jade",
    "Kelp",
    "Lime",
    "Moss",
    "Nacre",
    "Oak",
    "Pearl",
    "Quartz",
    "Reed",
    "Sedge",
    "Thyme",
    "Umber",
    "Vine",
    "Willow",
    "Yew",
)
_OUTCOMES = ("both", "one_wrong_piece", "one_wrong_zone", "neither")


def _fixture():
    rng = Random("mosaic circuit rule packets")
    specs = tuple(product(_PIECES, _ZONES, range(1, 9)))
    ids = iter(rng.sample(range(0x100000, 0xFFFFFF), 4 * 280 * 3))
    rows = {}
    for outcome in _OUTCOMES:
        for piece, zone, base in rng.sample(specs, 280):
            sources = rng.sample(_SOURCES, 2)
            costs = rng.sample([cost for cost in range(1, 10) if cost != base], 2)
            other_piece = rng.choice([p for p in _PIECES if p != piece])
            other_zone = rng.choice([z for z in _ZONES if z != zone])
            scope = f"{piece}@{zone}"
            scopes = {
                "both": (scope, scope),
                "one_wrong_piece": (scope, f"{other_piece}@{zone}"),
                "one_wrong_zone": (scope, f"{piece}@{other_zone}"),
                "neither": (f"{other_piece}@{zone}", f"{piece}@{other_zone}"),
            }[outcome]
            if rng.randrange(2):
                scopes = scopes[::-1]
            rules = [
                f"{source}:{applies}:{cost}"
                for source, applies, cost in zip(sources, scopes, costs)
            ]
            rng.shuffle(rules)
            # On single-override cases make the inapplicable override outrank the valid one.
            if outcome.startswith("one_"):
                order = list(reversed(sources)) if scopes[0] == scope else sources
            else:
                order = rng.sample(sources, 2)
            table, book, charter = (f"{prefix}{next(ids):06X}" for prefix in "MBC")
            rows[table] = {
                "outcome": outcome,
                "scope": scope,
                "book": book,
                "charter": charter,
                "rules": f"{base};{';'.join(rules)}",
                "priority": ">".join(order),
                "posted": str(rng.randrange(1, 10)),
            }
    return rows


_ROWS = _fixture()
_BOOKS = {row["book"]: row["rules"] for row in _ROWS.values()}
_CHARTERS = {row["charter"]: row["priority"] for row in _ROWS.values()}


def _scenario(table):
    row = _ROWS[table]
    return {key: row[key] for key in ("scope", "book", "charter")}


def _book(book):
    return {"rules": _BOOKS[book]}


def _charter(charter):
    return {"priority": _CHARTERS[charter]}


def _notice(table):
    return {"cost": _ROWS[table]["posted"]}


def _decide(scope, rules, priority):
    base, *overrides = rules.split(";")
    matching = {}
    for rule in overrides:
        source, applies, cost = rule.split(":")
        if applies == scope:
            matching[source] = cost
    for source in priority.split(">"):
        if source in matching:
            return {"cost": matching[source], "source": source}
    return {"cost": base, "source": "base rule"}


def _cases(outcome=None, distinct=None):
    def cases(rng, count):
        pool = [
            table
            for table, row in _ROWS.items()
            if outcome is None or row["outcome"] == outcome
        ]
        if distinct is not None:
            rng.shuffle(pool)
            pool = list({_ROWS[table][distinct]: table for table in pool}.values())
        for table in rng.sample(pool, count):
            row = _ROWS[table]
            cost = _decide(row["scope"], row["rules"], row["priority"])["cost"]
            yield {
                "table": table,
                "book": row["book"],
                "charter": row["charter"],
                "finding": "matches" if cost == row["posted"] else "does not match",
            }

    return cases


_TABLE = Parameter(("table", "table_ref"))
_BOOK = Parameter(("book", "packet_ref"))
_CHARTER = Parameter(("charter", "precedence_ref"))
_SCENARIO = Call("scenario", save_as="scenario", table="{table}")
_RULES = Call("book", save_as="packet", book="{scenario.book}")
_RANK = Call("charter", save_as="order", charter="{scenario.charter}")
_APPLY = Call(
    "interpret",
    save_as="ruling",
    scope="{scenario.scope}",
    rules="{packet.rules}",
    priority="{order.priority}",
)
_PREVIEW = User(
    (
        "What would the pending placement cost at {table} under the applicable overrides? Don't play it.",
        "Give me the rule and cost for the move pending at {table}. Apply the precedence on paper only.",
        "At {table}, resolve any variant conflict for the placement cost and leave the turn untouched.",
    )
)


def _preview(outcome):
    return Task(
        f"preview_{outcome}",
        (
            (
                _PREVIEW,
                _SCENARIO,
                _RULES,
                _RANK,
                _APPLY,
                Assistant(
                    (
                        "The placement would cost {ruling.cost} under {ruling.source}. The turn has not advanced.",
                    )
                ),
            ),
        ),
        _cases(outcome),
    )


SCHEMA = Schema(
    id="board_game_variant_rule_precedence",
    offer_all_tools=True,
    tools=(
        Tool(
            "scenario",
            ("read_mosaic_scenario", "inspect_pending_placement"),
            (
                "Read the pending piece@zone and its rule packet and precedence charter refs.",
                "Inspect the scoped move and rule references without making the move.",
            ),
            (_TABLE,),
        ),
        Tool(
            "book",
            ("read_variant_packet", "list_mosaic_cost_rules"),
            (
                "Get base cost and source:piece@zone:cost clauses; each scope is exact.",
                "Read base cost followed by semicolon-separated exact-scope override clauses.",
            ),
            (_BOOK,),
        ),
        Tool(
            "charter",
            ("read_override_rank", "lookup_precedence_charter"),
            (
                "Read overlay precedence, strongest first.",
                "Get the source precedence chain from a charter.",
            ),
            (_CHARTER,),
        ),
        Tool(
            "interpret",
            ("evaluate_placement_cost", "resolve_variant_cost"),
            (
                "Apply exact scope and supplied source priority to rule clauses, without moving.",
                "Choose the highest-priority applicable cost, else the base cost. Read-only calculation.",
            ),
            (
                Parameter(("scope", "piece_zone")),
                Parameter(("rules", "cost_clauses")),
                Parameter(("priority", "source_order")),
            ),
        ),
        Tool(
            "notice",
            ("read_posted_placement_cost", "inspect_cost_display"),
            (
                "Read the cost shown by the independent table display; it may lag.",
                "Get the posted cost, not a live interpretation.",
            ),
            (_TABLE,),
        ),
    ),
    tasks=(
        Task(
            "inspect_scope",
            (
                (
                    User(
                        (
                            "Which piece and zone are pending at {table}, and which rule refs are loaded?",
                            "Read {table}'s current placement scope and book/charter refs; no adjudication.",
                            "What move is being considered at {table}, and where should I look up its rules?",
                        )
                    ),
                    _SCENARIO,
                    Assistant(
                        (
                            "Pending: {scenario.scope}. Packet {scenario.book}; charter {scenario.charter}.",
                        )
                    ),
                ),
            ),
            _cases(distinct="scope"),
        ),
        Task(
            "inspect_clauses",
            (
                (
                    User(
                        (
                            "Read the base and override clauses in packet {book}, not the active ruling.",
                            "What's written in Mosaic packet {book}? I need its placement costs as printed.",
                            "Look up packet {book} and show the base cost and the scoped clauses.",
                        )
                    ),
                    Call("book", book="{book}"),
                    Assistant(
                        ("Base first, then source:piece@zone:cost: {result.rules}.",)
                    ),
                ),
            ),
            _cases(distinct="rules"),
        ),
        Task(
            "inspect_authority",
            (
                (
                    User(
                        (
                            "Which overlay outranks which in charter {charter}?",
                            "Read Mosaic charter {charter}; give me the order from strongest to weakest.",
                            "I only need the precedence chain for {charter}, not a placement ruling.",
                        )
                    ),
                    Call("charter", charter="{charter}"),
                    Assistant(("From strongest to weakest: {result.priority}.",)),
                ),
            ),
            _cases(distinct="priority"),
        ),
        *(_preview(outcome) for outcome in _OUTCOMES),
        Task(
            "audit_cost_notice",
            (
                (
                    User(
                        (
                            "Is {table}'s displayed cost correct under the scoped overrides? Don't make the move.",
                            "Audit {table}'s cost notice against the live placement and precedence; leave play paused.",
                            "Compare the cost posted at {table} with the actual rule for its pending move.",
                        )
                    ),
                    Call("notice", save_as="posted", table="{table}"),
                    _SCENARIO,
                    _RULES,
                    _RANK,
                    _APPLY,
                    Assistant(
                        (
                            "The display shows {posted.cost}. The ruling is {ruling.cost} ({ruling.source}), so it {finding}. Nothing moved.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "scenario": (direct_case, _scenario),
    "book": (direct_case, _book),
    "charter": (direct_case, _charter),
    "interpret": (direct_case, _decide),
    "notice": (direct_case, _notice),
}
