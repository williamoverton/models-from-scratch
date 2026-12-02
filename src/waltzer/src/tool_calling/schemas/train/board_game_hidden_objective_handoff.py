"""Deliver a private mosaic objective without reading its contents into chat."""

from itertools import islice, product, zip_longest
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


_PLAYERS = (
    "Ada",
    "Ben",
    "Cy",
    "Di",
    "Eve",
    "Finn",
    "Gail",
    "Hugo",
    "Ira",
    "Jo",
    "Kit",
    "Luz",
)
_SEATS = (
    "Ash",
    "Blue",
    "Clay",
    "Dove",
    "Elm",
    "Fern",
    "Gold",
    "Haze",
    "Ink",
    "Jade",
    "Kite",
    "Lime",
    "Moss",
    "Navy",
    "Oat",
    "Pine",
    "Quartz",
    "Reed",
    "Salt",
    "Teal",
)
_OUTCOMES = (
    "ready",
    "wrong_player",
    "unverified",
    "wrong_phase",
    "withdrawn",
    "wrong_table",
)
_FIXTURE_SIZE = 1_120
_VERIFIED_OUTCOMES = tuple(outcome for outcome in _OUTCOMES if outcome != "unverified")


def _different(rng, options, excluded):
    return rng.choice(tuple(option for option in options if option != excluded))


def _fixture():
    rng = Random("mosaic objective allocations")
    journal_rng = Random("mosaic delivery journal")
    specs = tuple(product(range(2, 26), _PLAYERS, _SEATS))
    ids = iter(rng.sample(range(0x100000, 0xFFFFFF), 5 * _FIXTURE_SIZE))
    tables, slips, ready_tables = {}, {}, {}
    rows_per_outcome, remainder = divmod(_FIXTURE_SIZE, len(_OUTCOMES))
    for index, outcome in enumerate(_OUTCOMES):
        # Cross-table cases reuse the seat, player and position of a valid source table.
        cohort = tuple(ready_tables) if outcome == "wrong_table" else specs
        for spec in rng.sample(cohort, rows_per_outcome + (index < remainder)):
            leg, player, target = spec
            table, slip, window, receipt, archived = (
                f"{prefix}{next(ids):06X}" for prefix in "TSWRR"
            )
            phase = "handoff"
            live_leg = leg
            if outcome == "wrong_phase":
                if rng.randrange(2):
                    live_leg += rng.choice((-1, 1))
                else:
                    phase = rng.choice(("draft", "assemble", "score"))
            position = f"{phase}/{live_leg}"
            allocated = f"handoff/{leg}"
            seat = (
                _different(rng, _SEATS, target) if outcome == "wrong_player" else target
            )
            eligibility = "withdrawn" if outcome == "withdrawn" else "available"
            tables[table] = {
                "player": player,
                "seat": seat,
                "position": position,
                "window": window,
            }
            if outcome == "ready":
                ready_tables[spec] = table
            slips[slip] = {
                "table": ready_tables[spec] if outcome == "wrong_table" else table,
                "target": target,
                "allocated": allocated,
                "entitlement": eligibility,
                "request_table": table,
                "request_player": _different(rng, _PLAYERS, player)
                if outcome == "unverified"
                else player,
                "outcome": outcome,
                "receipt": receipt,
                "archived": archived,
                "journal_seat": journal_rng.choice(
                    (target, target, journal_rng.choice(_SEATS))
                ),
                "journal_phase": journal_rng.choice(
                    (allocated, allocated, f"handoff/{leg - 1}")
                ),
            }
    return tables, slips


_TABLES, _SLIPS = _fixture()


def _identity(table, player):
    session = _TABLES[table]
    return {"seat": session["seat"] if player == session["player"] else "unverified"}


def _phase(table):
    row = _TABLES[table]
    return {"position": row["position"], "window": row["window"]}


def _entitlement(slip):
    row = _SLIPS[slip]
    return {key: row[key] for key in ("table", "target", "allocated", "entitlement")}


def _handoff(table, slip, player, window):
    seat = _identity(table, player)["seat"]
    phase, grant = _phase(table), _SLIPS[slip]
    if (
        grant["table"] != table
        or grant["target"] != seat
        or grant["entitlement"] != "available"
        or phase["position"] != grant["allocated"]
        or phase["window"] != window
    ):
        return {"status": "not delivered"}
    return {"receipt": grant["receipt"]}


def _journal(slip):
    row = _SLIPS[slip]
    return {
        "receipt": row["archived"],
        "seat": row["journal_seat"],
        "position": row["journal_phase"],
    }


def _cases(*outcomes, distinct=None):
    def cases(rng, count):
        pool = [
            slip
            for slip, row in _SLIPS.items()
            if not outcomes or row["outcome"] in outcomes
        ]
        if distinct is not None:
            rng.shuffle(pool)

            def visible(slip):
                grant = _SLIPS[slip]
                row = _TABLES[grant["request_table"]]
                if distinct == "identity":
                    return grant["request_player"], row["seat"]
                if distinct == "phase":
                    return row["position"], grant["request_player"]
                allocation = grant["target"], grant["allocated"], grant["entitlement"]
                if distinct == "audit":
                    return (*allocation, grant["journal_seat"], grant["journal_phase"])
                return allocation

            pool = list({visible(slip): slip for slip in pool}.values())
        if distinct is None and len(outcomes) > 1:
            cohorts = {outcome: [] for outcome in outcomes}
            for slip in pool:
                cohorts[_SLIPS[slip]["outcome"]].append(slip)
            for cohort in cohorts.values():
                rng.shuffle(cohort)
            # Give each refusal evidence pattern representation before shuffling the cases.
            ordered = (
                slip
                for row in zip_longest(*cohorts.values())
                for slip in row
                if slip is not None
            )
            selected = list(islice(ordered, count))
            rng.shuffle(selected)
        else:
            selected = rng.sample(pool, count)
        for slip in selected:
            grant = _SLIPS[slip]
            row = _TABLES[grant["request_table"]]
            posted = _journal(slip)
            same = (posted["seat"], posted["position"]) == (
                grant["target"],
                grant["allocated"],
            )
            yield {
                "table": grant["request_table"],
                "slip": slip,
                "player": grant["request_player"],
                "finding": "matches" if same else "does not match",
                "reason": {
                    "ready": "The signed-in seat, allocation and exact phase agree.",
                    "wrong_player": f"The signed-in seat {row['seat']} does not own this allocation.",
                    "unverified": "The table session did not verify the requested player.",
                    "wrong_phase": f"The current position {row['position']} is not the allocated handoff position.",
                    "withdrawn": "The entitlement was withdrawn.",
                    "wrong_table": "The slip is allocated to another table.",
                }[grant["outcome"]],
            }

    return cases


_TABLE = Parameter(("table", "puzzle_table"))
_PLAYER = Parameter(("player", "signed_in_name"))
_SLIP = Parameter(("slip", "objective_ref"))
_IDENTITY = Call("identity", save_as="identity", table="{table}", player="{player}")
_PHASE = Call("phase", save_as="phase", table="{table}")
_GRANT = Call("entitlement", save_as="grant", slip="{slip}")
_SEND = User(
    (
        "I'm {player} at {table}. Deliver objective {slip} privately if it's mine, available, and at its exact handoff phase. Receipt only.",
        "If {slip} is eligible for me now, send it to my private tray. I'm {player} at {table}; return just the receipt.",
        "{player} signed in at {table}. Hand me {slip} if the allocation and exact handoff window allow it. No objective text here.",
    )
)
_PREVIEW = User(
    (
        "I'm {player} at {table}. Is {slip} eligible for my tray right now? Check only; don't deliver.",
        "Preview a private handoff of {slip} to me, {player} at {table}. Don't send anything.",
        "Would {slip} go to my tray now? I'm {player} at {table}; leave it where it is.",
    )
)
_EVIDENCE = (_GRANT, _IDENTITY, _PHASE)


def _task(task_id, prompt, steps, answer, cases):
    return Task(task_id, ((prompt, *steps, Assistant((answer,))),), cases)


SCHEMA = Schema(
    id="board_game_hidden_objective_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "identity",
            ("read_signed_in_seat", "verify_puzzle_player"),
            (
                "Check the named player against the signed-in table session and return its seat.",
                "Read the session-bound seat for the named player, or unverified.",
            ),
            (_TABLE, _PLAYER),
        ),
        Tool(
            "phase",
            ("read_puzzle_position", "inspect_handoff_window"),
            (
                "Read the exact live phase/leg and its window ref.",
                "Get the current puzzle phase, leg, and window token.",
            ),
            (_TABLE,),
        ),
        Tool(
            "entitlement",
            ("read_objective_allocation", "inspect_slip_grant"),
            (
                "Read table, target seat, allocated phase/leg and availability, never the objective text.",
                "Look up private-objective entitlement metadata only.",
            ),
            (_SLIP,),
        ),
        Tool(
            "handoff",
            ("deliver_objective_privately", "send_to_private_tray"),
            (
                "Send an entitled slip to the signed-in seat in the verified window; return only a receipt.",
                "Transfer the sealed objective after identity, exact phase and availability checks. No contents returned.",
            ),
            (_TABLE, _SLIP, _PLAYER, Parameter(("window", "phase_token"))),
        ),
        Tool(
            "journal",
            ("read_delivery_receipt", "inspect_handoff_journal"),
            (
                "Read the archived receipt metadata for a slip; it may differ from the current allocation.",
                "Look up recorded receipt, seat and phase without reading any objective.",
            ),
            (_SLIP,),
        ),
    ),
    tasks=(
        _task(
            "inspect_signed_in_seat",
            User(
                (
                    "Which seat am I signed into as {player} at {table}?",
                    "I'm {player} at {table}; check my session seat, not any objective.",
                    "Verify the seated identity for {player} at {table}.",
                )
            ),
            (_IDENTITY,),
            "{player} is signed in as {identity.seat}.",
            _cases(*_VERIFIED_OUTCOMES, distinct="identity"),
        ),
        _task(
            "inspect_exact_phase",
            User(
                (
                    "I'm {player} at {table}. Read the current phase/leg only.",
                    "What's the exact live puzzle position at {table}? This is {player}; don't move anything.",
                    "As {player}, I need the phase and leg for {table}, not whether a slip is eligible.",
                )
            ),
            (_PHASE,),
            "The current position is {phase.position}.",
            _cases(distinct="phase"),
        ),
        _task(
            "inspect_entitlement",
            User(
                (
                    "Which seat and phase are allocated to {slip}, and is it available?",
                    "Read {slip}'s entitlement metadata only, not the objective.",
                    "For {slip}, show allocation, exact position and availability. Don't deliver.",
                )
            ),
            (_GRANT,),
            "Table {grant.table}; seat {grant.target}; position {grant.allocated}; {grant.entitlement}.",
            _cases(distinct="entitlement"),
        ),
        _task(
            "handoff_eligible",
            _SEND,
            (
                *_EVIDENCE,
                Call(
                    "handoff",
                    table="{table}",
                    slip="{slip}",
                    player="{player}",
                    window="{phase.window}",
                ),
            ),
            "Receipt: {result.receipt}.",
            _cases("ready"),
        ),
        _task(
            "handoff_identity_or_table_mismatch",
            _SEND,
            _EVIDENCE,
            "Not delivered. {reason}",
            _cases("wrong_player", "unverified", "wrong_table"),
        ),
        _task(
            "handoff_wrong_phase",
            _SEND,
            _EVIDENCE,
            "Not delivered. {reason}",
            _cases("wrong_phase"),
        ),
        _task(
            "handoff_withdrawn",
            _SEND,
            _EVIDENCE,
            "Not delivered. {reason}",
            _cases("withdrawn"),
        ),
        _task(
            "preview_eligible",
            _PREVIEW,
            _EVIDENCE,
            "Eligible. {reason} Nothing was delivered.",
            _cases("ready"),
        ),
        _task(
            "preview_ineligible",
            _PREVIEW,
            _EVIDENCE,
            "Ineligible. {reason} Nothing was delivered.",
            _cases(
                "wrong_player", "unverified", "wrong_phase", "withdrawn", "wrong_table"
            ),
        ),
        _task(
            "audit_receipt",
            User(
                (
                    "Does the receipt for {slip} match its allocated seat and phase? Don't touch the objective.",
                    "Audit {slip}'s archived delivery against its allocation, without opening or resending it.",
                    "Check the seat and exact phase on {slip}'s receipt against the entitlement metadata.",
                )
            ),
            (Call("journal", save_as="record", slip="{slip}"), _GRANT),
            "Receipt {record.receipt} records {record.seat} at {record.position}. It {finding} the allocation to {grant.target} at {grant.allocated}.",
            _cases(distinct="audit"),
        ),
    ),
)

SIMULATIONS = {
    "identity": (direct_case, _identity),
    "phase": (direct_case, _phase),
    "entitlement": (direct_case, _entitlement),
    "handoff": (direct_case, _handoff),
    "journal": (direct_case, _journal),
}
