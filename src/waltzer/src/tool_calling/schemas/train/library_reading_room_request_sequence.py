"""Stage supervised retrieval in order; never create a loan."""

from functools import partial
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


def _fixtures():
    rng = Random(28713)
    grid = list(product(range(3), range(24), range(12)))
    rng.shuffle(grid)
    ids = iter(rng.sample(range(2**32), 4 * len(grid)))
    visits, candidates, receipts = {}, {}, {}
    for mode, day, slot in grid:
        visit, room, candidate, receipt = (f"{next(ids):08x}" for _ in range(4))
        requests = tuple(rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", rng.choice((4, 5, 6))))
        pairs = list(combinations(range(len(requests)), 2))
        required = rng.choice(pairs)
        width = required[1] - required[0] + 1
        fault = rng.choice(("room", "hold", "capacity")) if mode == 0 else None
        if fault == "capacity" and width == 2:
            required = (0, 2)
            width = 3
        preferred = rng.choice([pair for pair in pairs if pair != required])
        cap = (
            rng.randint(2, width - 1)
            if fault == "capacity"
            else rng.randint(width, len(requests))
        )
        held = rng.choice(requests) if fault == "hold" else None
        row = {
            "room": room,
            "when": f"Oct {day + 1}, {9 + slot // 2}:{30 * (slot % 2):02d}",
            "requests": requests,
            "required": required,
            "preferred": preferred,
            "held": held,
            "cap": None if fault == "room" else cap,
        }
        visits[visit] = row
        if fault is None:
            row["candidate"] = candidate
            planned = _plan(row)
            observed = planned
            if mode == 2:
                if len(planned) > 1 and rng.choice((False, True)):
                    observed = (planned[0] + planned[1], *planned[2:])
                else:
                    idx = next(i for i, batch in enumerate(planned) if len(batch) > 1)
                    observed = (*planned[:idx], planned[idx][::-1], *planned[idx + 1 :])
            candidates[candidate] = receipt
            receipts[receipt] = {"room": room, "batches": " / ".join(observed)}
    return visits, candidates, receipts


def _plan(row):
    order = row["requests"]
    a, b = row["required"]
    c, d = row["preferred"]
    cuts = [idx for idx in range(1, len(order)) if not a < idx <= b]
    for num in range(len(cuts) + 1):
        feasible = []
        for breaks in combinations(cuts, num):
            edges = (0, *breaks, len(order))
            if all(right - left <= row["cap"] for left, right in zip(edges, edges[1:])):
                feasible.append(breaks)
        if feasible:
            breaks = min(
                feasible,
                key=lambda points: (any(c < idx <= d for idx in points), points),
            )
            edges = (0, *breaks, len(order))
            return tuple(
                "".join(order[left:right]) for left, right in zip(edges, edges[1:])
            )
    return ()


_VISITS, _CANDIDATES, _RECEIPTS = _fixtures()


def _requests(visit):
    row = _VISITS[visit]
    order = row["requests"]
    return {
        "order": "".join(order),
        "must": "".join(order[i] for i in row["required"]),
        "prefer": "".join(order[i] for i in row["preferred"]),
        "hold": row["held"] or "none",
    }


def _capacity(visit):
    row = _VISITS[visit]
    cap = row["cap"]
    return {
        "room": row["room"],
        "slot": row["when"],
        "limit": f"{cap} requests per batch"
        if cap is not None
        else "no published limit",
    }


def _preview(visit):
    row = _VISITS[visit]
    preview = _requests(visit)
    preview["batches"] = "none"
    preview.update(room=row["room"], slot=row["when"], cap=row["cap"])
    if row["cap"] is None:
        preview["finding"] = "No supervised capacity is published for this slot."
    elif row["held"] is not None:
        preview["finding"] = (
            f"Request {row['held']} is on hold; the full roster cannot be staged."
        )
    elif not (plan := _plan(row)):
        preview["finding"] = (
            "The required pair and intervening requests do not fit one batch."
        )
    else:
        together = any(
            all(row["requests"][i] in batch for i in row["preferred"]) for batch in plan
        )
        preview.update(
            candidate=row["candidate"],
            batches=" / ".join(plan),
            finding="Preference met."
            if together
            else "Preferred pair split; it is not required.",
        )
    return preview


def _stage(candidate):
    return {"receipt": _CANDIDATES[candidate]}


def _read_staging(receipt):
    return _RECEIPTS[receipt]


def _cases(rng, count, intent):
    pool = []
    for visit in _VISITS:
        if intent in ("requests", "capacity", "preview"):
            pool.append({"visit": visit})
            continue
        preview = _preview(visit)
        if "candidate" not in preview:
            if intent == "blocked":
                pool.append({"visit": visit})
            continue
        receipt = _CANDIDATES[preview["candidate"]]
        if intent == "receipt":
            pool.append({"receipt": receipt})
        else:
            observed = _read_staging(receipt)
            state = (
                "verified"
                if all(observed[key] == preview[key] for key in observed)
                else "mismatch"
            )
            if intent == state:
                pool.append({"visit": visit})
    yield from rng.sample(pool, count)


_VISIT = Parameter(("visit", "reading_slot"))
_CANDIDATE = Parameter(("candidate", "plan_token"))
_RECEIPT = Parameter(("receipt", "staging_ticket"))
_PREVIEW = Call("preview", visit="{visit}", save_as="plan")
_STAGE = Call("stage", candidate="{plan.candidate}", save_as="write")
_PROOF = Call("receipt", receipt="{write.receipt}", save_as="stored")
_REQUEST = User(
    (
        "Stage the whole ordered roster for {visit} only if it fits the supervised plan. Verify the staging; no loans.",
        "For {visit}, stage supervised retrieval if every request can go in order under the room limit and required grouping. Read it back. Don't check anything out.",
        "If a valid supervised plan covers all requests in order for {visit}, stage and verify it. A preference isn't a requirement. No checkout.",
    )
)

SCHEMA = Schema(
    "library_reading_room_request_sequence",
    (
        Tool(
            "requests",
            ("read_retrieval_roster", "get_ordered_requests"),
            (
                "Read ordered requests, holds and grouping notes.",
                "List the roster and its hard and preferred pairs.",
            ),
            (_VISIT,),
        ),
        Tool(
            "capacity",
            ("read_supervised_capacity", "get_reading_room_limit"),
            (
                "Look up the visit's room and supervised batch limit.",
                "Read published retrieval capacity for a reading slot.",
            ),
            (_VISIT,),
        ),
        Tool(
            "preview",
            ("preview_retrieval_batches", "plan_supervised_pulls"),
            (
                "Check holds and capacity; minimize ordered batches, favoring preferred pairs after hard rules.",
                "Preview order, capacity and required grouping; preferences break ties.",
            ),
            (_VISIT,),
        ),
        Tool(
            "stage",
            ("stage_supervised_retrieval", "queue_reading_room_pulls"),
            (
                "Stage an eligible retrieval plan without loans.",
                "Queue supervisor batches from a valid plan token.",
            ),
            (_CANDIDATE,),
        ),
        Tool(
            "receipt",
            ("read_retrieval_staging", "inspect_pull_ticket"),
            (
                "Read the recorded room and batch order by receipt.",
                "Check independently recorded staging details.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "request-order",
            (
                (
                    User(
                        (
                            "Show the request order and grouping notes for {visit}. Don't stage anything.",
                            "For {visit}, what must stay together, what is merely preferred, and which requests are held? Include the recorded order.",
                            "Read the ordered roster for {visit} with its required pair, preference and holds. No changes.",
                        )
                    ),
                    Call("requests", visit="{visit}"),
                    Assistant(
                        (
                            "Order: {result.order}. Together: {result.must}. Preferred: {result.prefer}. Held: {result.hold}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="requests"),
        ),
        Task(
            "capacity",
            (
                (
                    User(
                        (
                            "What room, time and supervised batch limit are published for {visit}?",
                            "Look up the capacity for reading visit {visit}; give the room and slot too.",
                            "Report the room and time for {visit} and how many requests staff can supervise per batch. Don't plan or stage it.",
                        )
                    ),
                    Call("capacity", visit="{visit}"),
                    Assistant(("Room {result.room}, {result.slot}: {result.limit}.",)),
                ),
            ),
            partial(_cases, intent="capacity"),
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Preview ordered supervised batches for {visit}, but leave them unstaged.",
                            "Can the full roster for {visit} be retrieved in order? Show any batch plan without staging it.",
                            "Give me the proposed batches or the blocker for {visit}. Planning only.",
                        )
                    ),
                    _PREVIEW,
                    Assistant(
                        ("{plan.finding} Batches: {plan.batches}. Nothing staged.",)
                    ),
                ),
            ),
            partial(_cases, intent="preview"),
        ),
        Task(
            "staging-receipt",
            (
                (
                    User(
                        (
                            "Which batches and room does retrieval receipt {receipt} show?",
                            "Read back the staged order and room on {receipt}. Don't queue another plan.",
                            "Check {receipt} in the staging register and report the recorded room and batches.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        ("Room {result.room}: {result.batches} (in recorded order).",)
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "staging-blocked",
            ((_REQUEST, _PREVIEW, Assistant(("{plan.finding} Nothing staged.",))),),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "staging-verified",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    _STAGE,
                    _PROOF,
                    Assistant(
                        (
                            "Verified {write.receipt} in room {stored.room}: {stored.batches}. {plan.finding} No loans.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "staging-mismatch",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    _STAGE,
                    _PROOF,
                    Assistant(
                        (
                            "I couldn't verify {write.receipt}: room {stored.room} shows {stored.batches}, not {plan.batches}. No loans.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "requests": (direct_case, _requests),
    "capacity": (direct_case, _capacity),
    "preview": (direct_case, _preview),
    "stage": (direct_case, _stage),
    "receipt": (direct_case, _read_staging),
}
