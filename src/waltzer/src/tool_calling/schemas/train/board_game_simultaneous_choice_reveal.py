"""Open a puzzle round's sealed choices only for its host and required seats."""

from itertools import combinations, product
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


_PLAYERS = ("Ari", "Bea", "Cai", "Dee", "Eli", "Fay", "Gia", "Hal")
_OUTCOMES = ("ready", "prior_round", "unsealed", "not_host")


def _fixture():
    rng = Random("simultaneous choice tables")
    specs = tuple(product(range(3, 12), combinations(_PLAYERS, 4), range(4)))
    references = iter(rng.sample(range(0x100000, 0xFFFFFF), 4 * 280))
    rows = {}
    for outcome in _OUTCOMES:
        for round_number, players, host_index in rng.sample(specs, 280):
            host = players[host_index]
            required = tuple(player for player in players if player != host)
            focus = rng.choice(required)
            guest = rng.choice(tuple(p for p in _PLAYERS if p not in players))
            missing = outcome in ("prior_round", "unsealed")
            current = [p for p in required if not missing or p != focus]
            current.extend(rng.sample((host, guest), rng.randrange(2) + int(missing)))
            prior_count, draft_count = rng.randrange(1, 3), rng.randrange(1, 3)
            prior = [focus] if outcome == "prior_round" else []
            prior.extend(
                rng.sample(
                    tuple(p for p in _PLAYERS if p != focus), prior_count - len(prior)
                )
            )
            draft = [focus] if outcome == "unsealed" else []
            draft.extend(
                rng.sample(
                    tuple(
                        p for p in _PLAYERS if p not in current and p not in required
                    ),
                    draft_count - len(draft),
                )
            )
            rng.shuffle(current)
            rng.shuffle(prior)
            rng.shuffle(draft)
            signed_in = focus if outcome == "not_host" else host
            rows[f"C{next(references):06X}"] = {
                "outcome": outcome,
                "round": str(round_number),
                "host": host,
                "signed_in": signed_in,
                "requester": rng.choice((host, signed_in)),
                "required": required,
                "current": tuple(current),
                "prior": tuple(prior),
                "unsealed": tuple(draft),
                "batch": f"S{rng.randrange(0x100000, 0xFFFFFF):06X}",
                "panel": rng.choice(("ready", "waiting")),
                "checkpoint": str(rng.randrange(1, 25)),
                "choices": dict(
                    zip(
                        required,
                        rng.sample(("curve", "fork", "loop", "spiral", "zigzag"), 3),
                    )
                ),
            }
    return rows


_ROWS = _fixture()
_REASONS = {
    "prior_round": "A required seat sealed in the previous round only.",
    "unsealed": "A required seat's current entry is still unsealed.",
    "not_host": "The signed-in seat is not the round host.",
}


def _cases(*outcomes, distinct=None):
    candidates = [
        table
        for table, row in _ROWS.items()
        if not outcomes or row["outcome"] in outcomes
    ]

    def visible(table):
        row = _ROWS[table]
        if distinct == "roster":
            return row["host"], row["required"]
        if distinct == "seals":
            return (
                row["round"],
                frozenset(row["current"]),
                frozenset(row["prior"]),
                frozenset(row["unsealed"]),
            )
        return row["round"], row["checkpoint"], row["panel"]

    def cases(rng, count):
        pool = candidates
        if distinct is not None:
            pool = rng.sample(candidates, len(candidates))
            pool = list({visible(table): table for table in pool}.values())
        for table in rng.sample(pool, count):
            row = _ROWS[table]
            yield {
                "table": table,
                "round": row["round"],
                "requester": row["requester"],
                "reason": _REASONS.get(row["outcome"], ""),
            }

    return cases


def _roster(table):
    row = _ROWS[table]
    return {
        "host": row["host"],
        "signed_in": row["signed_in"],
        "required": ",".join(row["required"]),
    }


def _seals(table, round):
    row = _ROWS[table]
    if round != row["round"]:
        return {"status": "round not tracked"}
    return {
        "sealed": ",".join(row["current"]),
        "previous_round": ",".join(row["prior"]),
        "draft": ",".join(row["unsealed"]) or "none",
        "batch": row["batch"],
    }


def _panel(table, round):
    row = _ROWS[table]
    if round != row["round"]:
        return {"status": "round not tracked"}
    return {"badge": row["panel"], "checkpoint": row["checkpoint"]}


def _open(table, round, requester, batch):
    row = _ROWS[table]
    if (
        round != row["round"]
        or requester != row["host"]
        or requester != row["signed_in"]
        or batch != row["batch"]
        or not set(row["required"]).issubset(row["current"])
    ):
        return {"status": "kept sealed"}
    return {
        "choices": ", ".join(f"{p}: {choice}" for p, choice in row["choices"].items())
    }


def _compare(required, sealed, badge):
    expected = (
        "ready" if set(required.split(",")).issubset(sealed.split(",")) else "waiting"
    )
    return {
        "expected": expected,
        "finding": "agrees" if expected == badge else "disagrees",
    }


_TABLE = Parameter(("table", "table_ref"))
_ROUND = Parameter(("round", "round_no"))
_REQUIRED = Parameter(("required", "required_seats"))
_SEALED = Parameter(("sealed", "sealed_this_round"))
_BADGE = Parameter(("badge", "posted_readiness"))
_ROSTER = Call("roster", save_as="roster", table="{table}")
_SEALS = Call("seals", save_as="seals", table="{table}", round="{round}")
_PANEL = Call("panel", save_as="panel", table="{table}", round="{round}")
_OPEN = User(
    (
        "I'm {requester} at {table}. Reveal round {round} if I'm the host and every required player sealed for that round.",
        "For {table} round {round}, open the choices as {requester} only if I'm host and all required seats have sealed.",
        "{requester} here at {table}: go ahead and reveal round {round} if my host permission and the seal check both pass.",
    )
)
_PREVIEW = User(
    (
        "I'm {requester} at {table}. Would I be allowed to reveal round {round}? Leave the choices sealed.",
        "Readiness only for {table} round {round}: could I open it as {requester}? Do not reveal anything.",
        "As {requester}, I want a dry run of opening round {round} at {table}. Check permission and seals; no reveal.",
    )
)


def _task(task_id, prompt, steps, answer, *outcomes, distinct=None):
    return Task(
        task_id,
        ((prompt, *steps, Assistant((answer,))),),
        _cases(*outcomes, distinct=distinct),
    )


SCHEMA = Schema(
    id="board_game_simultaneous_choice_reveal",
    offer_all_tools=True,
    tools=(
        Tool(
            "roster",
            ("read_reveal_roster", "look_up_round_seats"),
            (
                "Read the round host, signed-in seat and required seats.",
                "Get seat eligibility and verified host/session identities.",
            ),
            (_TABLE,),
        ),
        Tool(
            "seals",
            ("inspect_commitment_log", "read_sealed_checkins"),
            (
                "List current seals, drafts, earlier seals and the batch reference without choices.",
                "Read seal status by round, never choice contents.",
            ),
            (_TABLE, _ROUND),
        ),
        Tool(
            "panel",
            ("read_ready_badge", "inspect_readiness_display"),
            (
                "Read the board's cached readiness badge and posting checkpoint.",
                "Get the posted ready/waiting badge; it may be stale.",
            ),
            (_TABLE, _ROUND),
        ),
        Tool(
            "open",
            ("reveal_sealed_batch", "open_round_choices"),
            (
                "Publish only the authorized round's sealed choices after checking host, threshold and batch.",
                "Open a verified commitment batch as the round host once every required seal is present.",
            ),
            (
                _TABLE,
                _ROUND,
                Parameter(("requester", "host_seat")),
                Parameter(("batch", "seal_batch")),
            ),
        ),
        Tool(
            "compare",
            ("audit_ready_badge", "compare_seals_to_display"),
            (
                "Compare the posted badge with readiness derived from required and currently sealed seats.",
                "Check the board's readiness claim against the roster threshold; do not reveal choices.",
            ),
            (_REQUIRED, _SEALED, _BADGE),
        ),
    ),
    tasks=(
        _task(
            "inspect_eligibility",
            User(
                (
                    "Who hosts {table} and whose seals count toward the threshold?",
                    "Get the host and required seats at {table}, not their commitments.",
                    "At {table}, which seats must seal and who can authorize a reveal?",
                )
            ),
            (_ROSTER,),
            "Host: {roster.host}. Required: {roster.required}.",
            distinct="roster",
        ),
        _task(
            "inspect_seals",
            User(
                (
                    "At {table} round {round}, who sealed, and who has only a draft or earlier seal?",
                    "Read round {round}'s commitment log for {table}; don't show choices.",
                    "List round {round} seals and earlier seals separately at {table}. Include any current draft.",
                )
            ),
            (_SEALS,),
            "Current seals: {seals.sealed}. Draft: {seals.draft}. Previous seals: {seals.previous_round}.",
            distinct="seals",
        ),
        _task(
            "inspect_badge",
            User(
                (
                    "What's the posted readiness badge for {table} round {round}?",
                    "Read the display only for {table} round {round}; don't audit it.",
                    "Is the badge at {table} round {round} showing ready or waiting?",
                )
            ),
            (_PANEL,),
            "The badge posted at checkpoint {panel.checkpoint} says {panel.badge}.",
            distinct="panel",
        ),
        _task(
            "reveal_ready",
            _OPEN,
            (
                _ROSTER,
                _SEALS,
                Call(
                    "open",
                    table="{table}",
                    round="{round}",
                    requester="{requester}",
                    batch="{seals.batch}",
                ),
            ),
            "Round {round} is now revealed: {result.choices}.",
            "ready",
        ),
        _task(
            "reveal_wrong_round",
            _OPEN,
            (_ROSTER, _SEALS),
            "{reason} Choices are still sealed.",
            "prior_round",
        ),
        _task(
            "reveal_draft",
            _OPEN,
            (_ROSTER, _SEALS),
            "{reason} Choices are still sealed.",
            "unsealed",
        ),
        _task(
            "reveal_wrong_host",
            _OPEN,
            (_ROSTER, _SEALS),
            "{reason} Choices are still sealed.",
            "not_host",
        ),
        _task(
            "preview_ready",
            _PREVIEW,
            (_ROSTER, _SEALS),
            "Yes. You're signed in as host and all required seats sealed for round {round}. Nothing was revealed.",
            "ready",
        ),
        _task(
            "preview_ineligible",
            _PREVIEW,
            (_ROSTER, _SEALS),
            "No. {reason} Nothing was revealed.",
            "prior_round",
            "unsealed",
            "not_host",
        ),
        _task(
            "audit_badge",
            User(
                (
                    "Does {table}'s posted round {round} readiness agree with the actual seal threshold?",
                    "Audit the round {round} badge at {table} against required and currently sealed seats.",
                    "Compare round {round}'s cached badge to the roster and seal log at {table}. Don't reveal.",
                )
            ),
            (
                _PANEL,
                _ROSTER,
                _SEALS,
                Call(
                    "compare",
                    required="{roster.required}",
                    sealed="{seals.sealed}",
                    badge="{panel.badge}",
                ),
            ),
            "The threshold says {result.expected}. The badge says {panel.badge}; it {result.finding} with the log.",
        ),
    ),
)

SIMULATIONS = {
    "roster": (direct_case, _roster),
    "seals": (direct_case, _seals),
    "panel": (direct_case, _panel),
    "open": (direct_case, _open),
    "compare": (direct_case, _compare),
}
