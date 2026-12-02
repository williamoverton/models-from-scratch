"""Rank exact-tag and flexible-family requests without changing the waitlist."""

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


_FAMILIES = (
    "violin",
    "viola",
    "cello",
    "flute",
    "clarinet",
    "alto saxophone",
    "trumpet",
    "trombone",
)
_STATES = (
    "exact_wins",
    "family_wins",
    "exact_only",
    "family_only",
    "none",
    "checkout_hold",
)


def _matches(entry, tag, family):
    return entry["active"] and (
        entry.get("exact") == tag or entry.get("family") == family
    )


def _rank(entry):
    return (-entry["priority"], entry["since"], entry["draw"])


def _winner(entries, tag, family):
    return min(
        (entry for entry in entries if _matches(entry, tag, family)),
        key=_rank,
        default=None,
    )


def _fixtures():
    rng = Random(41706)
    ids = iter(rng.sample(range(0x10000, 0x100000), 7 * 205 * len(_STATES)))
    for state in _STATES:
        for _ in range(205):
            tag, view, other_tag, exact_ref, family_ref, wrong_ref, inactive_ref = (
                f"{next(ids):05X}" for _ in range(7)
            )
            family, other_family = rng.sample(_FAMILIES, 2)
            time = rng.randrange(1, 50)
            priority = rng.randrange(1, 4)
            exact_draw, family_draw, wrong_draw, inactive_draw = rng.sample(
                range(1, 100), 4
            )
            exact = {
                "request": exact_ref,
                "exact": tag,
                "active": True,
                "priority": priority,
                "since": f"09:{time:02}",
                "draw": exact_draw,
            }
            flexible = {
                "request": family_ref,
                "family": family,
                "active": True,
                "priority": priority,
                "since": f"09:{time:02}",
                "draw": family_draw,
            }
            if state in ("exact_wins", "family_wins"):
                better, worse = (
                    (exact, flexible) if state == "exact_wins" else (flexible, exact)
                )
                basis = rng.randrange(3)
                if basis == 0:
                    better["draw"], worse["draw"] = sorted((exact_draw, family_draw))
                elif basis == 2:
                    better["priority"] += 1
                    better["since"] = f"09:{time + 1:02}"
                else:
                    worse["since"] = f"09:{time + 1:02}"
            if state in ("family_only", "none"):
                if rng.choice((False, True)):
                    exact["exact"] = other_tag
                else:
                    exact["active"] = False
            if state in ("exact_only", "none"):
                if rng.choice((False, True)):
                    flexible["family"] = other_family
                else:
                    flexible["active"] = False
            wrong = {
                "request": wrong_ref,
                "active": True,
                "priority": 5,
                "since": "08:30",
                "draw": wrong_draw,
                **rng.choice(({"exact": other_tag}, {"family": other_family})),
            }
            inactive = {
                "request": inactive_ref,
                "active": False,
                "priority": 5,
                "since": "08:22",
                "draw": inactive_draw,
                **rng.choice(({"exact": tag}, {"family": family})),
            }
            entries = [exact, flexible, wrong, inactive]
            rng.shuffle(entries)
            winner = _winner(entries, tag, family)
            ready = state != "checkout_hold"
            request = (
                winner["request"]
                if winner and ready
                else rng.choice(entries)["request"]
            )
            case = {
                "tag": tag,
                "view": view,
                "request": request,
                "best_exact": exact_ref if _matches(exact, tag, family) else "none",
                "best_family": family_ref
                if _matches(flexible, tag, family)
                else "none",
                "winner_ref": winner["request"] if winner else "none",
            }
            yield state, case, {"family": family, "queue_ref": view}, entries, ready


_FIXTURES = tuple(_fixtures())
_ASSETS = {case["tag"]: asset for _, case, asset, _, _ in _FIXTURES}
_QUEUES = {case["view"]: entries for _, case, _, entries, _ in _FIXTURES}
_CHECKOUT = {case["tag"]: ready for _, case, _, _, ready in _FIXTURES}


def _instrument(tag):
    return _ASSETS[tag]


def _queue(queue_ref):
    entries = _QUEUES[queue_ref]
    return {
        "entries": entries,
        "total": len(entries),
        "active": sum(row["active"] for row in entries),
    }


def _preview(tag, request):
    asset = _instrument(tag)
    entries = _QUEUES[asset["queue_ref"]]
    entry = next((row for row in entries if row["request"] == request), None)
    if entry is None or not _matches(entry, tag, asset["family"]):
        return {"eligible": False, "reason": "inactive or outside instrument scope"}
    if entry != _winner(entries, tag, asset["family"]):
        return {"eligible": False, "reason": "another matching request ranks ahead"}
    if not _CHECKOUT[tag]:
        return {"eligible": False, "reason": "checkout desk hold on this instrument"}
    return {"eligible": True, "request": request}


def _cases(rng, count, *, state=None, eligible=None):
    pool = []
    for branch, case, _, entries, _ in _FIXTURES:
        if state is not None and branch != state:
            continue
        if eligible is None:
            pool.append(case)
        elif eligible:
            if _preview(case["tag"], case["request"])["eligible"]:
                pool.append(case)
        else:
            blocked = [
                entry["request"]
                for entry in entries
                if not _preview(case["tag"], entry["request"])["eligible"]
            ]
            pool.append({**case, "request": rng.choice(blocked)})
    return rng.sample(pool, count)


_INSTRUMENT = Call("asset", tag="{tag}", save_as="asset")
_REVIEW = User(
    (
        "For tag {tag}, compare active exact-tag and flexible family requests. Rank higher priority first, then earlier entry time, then lower draw number. Name the best in each group and preview the overall leader only if one qualifies; don't change the queue.",
        "Who is first in each scope for instrument {tag}? Consider active rows only: higher priority wins, then older timestamp, then lowest lottery draw. Preview the top match across both scopes if there is one. No reservations or moves.",
        "Check the active waitlist for {tag}. Give the top exact request and top flexible family request, highest priority then earliest entry then smallest draw number. If there's a winner overall, preview offering it without altering the waitlist.",
    )
)
_PREVIEW_REQUEST = User(
    (
        "Preview offering instrument {tag} to request {request}. Check eligibility without changing the queue.",
        "Does {request} qualify right now for {tag} under the queue's ranking? Preview only.",
        "Run the offer preview for request {request} on {tag}, including any blocker. Do not reserve or reorder anything.",
    )
)


def _review(state):
    steps = (
        _REVIEW,
        _INSTRUMENT,
        Call("queue", queue_ref="{asset.queue_ref}", save_as="queue"),
    )
    if state == "none":
        return (
            *steps,
            Assistant(
                (
                    "Neither exact-tag nor flexible-family requests qualify for {tag}. No offer preview or queue change.",
                )
            ),
        )
    steps += (Call("preview", tag="{tag}", request="{winner_ref}"),)
    rank = (
        "Best exact: {best_exact}; best flexible: {best_family}. Overall: {winner_ref}."
    )
    if state == "checkout_hold":
        return (
            *steps,
            Assistant(
                (rank + " Offer preview blocked: {result.reason}. Queue unchanged.",)
            ),
        )
    return (*steps, Assistant((rank + " Eligible in preview; queue unchanged.",)))


_TAG = Parameter(("tag", "instrument_label"))
_VIEW = Parameter(("queue_ref", "snapshot_ref"))
_REQUEST = Parameter(("request", "request_id"))
_PREVIEW = Call("preview", tag="{tag}", request="{request}")
SIMULATIONS = {
    "asset": (direct_case, _instrument),
    "queue": (direct_case, _queue),
    "preview": (direct_case, _preview),
}

SCHEMA = Schema(
    id="orchestra_loan_waiting_list_instrument_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "asset",
            ("read_instrument_queue_link", "get_waitlist_instrument"),
            (
                "Read the tagged instrument family and queue pointer.",
                "Find the waitlist snapshot link for this instrument.",
            ),
            (_TAG,),
        ),
        Tool(
            "queue",
            ("read_waitlist_snapshot", "list_scoped_loan_requests"),
            (
                "Read requests, scopes and raw ranking fields.",
                "Open the queue snapshot; rows aren't ranked.",
            ),
            (_VIEW,),
        ),
        Tool(
            "preview",
            ("preview_waitlist_offer", "dry_run_instrument_offer"),
            (
                "Check rank and checkout eligibility without an offer.",
                "Preview an offer for an exact tag and queue request.",
            ),
            (_TAG, _REQUEST),
        ),
        Tool(
            "reserve",
            ("reserve_for_waitlist", "hold_instrument_for_request"),
            (
                "Reserve the tag for a request; changes allocations.",
                "Set a live hold on the instrument for the applicant.",
            ),
            (_TAG, _REQUEST),
        ),
        Tool(
            "withdraw",
            ("withdraw_waitlist_request", "remove_loan_request"),
            (
                "Deactivate a request in the waiting list.",
                "Remove one request from active ranking.",
            ),
            (_REQUEST,),
        ),
    ),
    tasks=(
        *(
            Task(state, (_review(state),), partial(_cases, state=state))
            for state in _STATES
        ),
        Task(
            "preview_eligible",
            (
                (
                    _PREVIEW_REQUEST,
                    _PREVIEW,
                    Assistant(
                        (
                            "Request {result.request} can be offered {tag} in preview. The queue is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "preview_ineligible",
            (
                (
                    _PREVIEW_REQUEST,
                    _PREVIEW,
                    Assistant(
                        ("No eligible offer: {result.reason}. The queue is unchanged.",)
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        Task(
            "instrument_record",
            (
                (
                    User(
                        (
                            "Which family and snapshot link are on instrument tag {tag} in the waitlist register?",
                            "Read the waitlist catalog record for {tag}, not the requests themselves.",
                            "Get the catalog family and waitlist snapshot reference for exact tag {tag}.",
                        )
                    ),
                    _INSTRUMENT,
                    Assistant(
                        (
                            "Tag {tag}: {asset.family}; waitlist snapshot {asset.queue_ref}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "queue_record",
            (
                (
                    User(
                        (
                            "How many requests in waitlist snapshot {view} are active? Don't evaluate a specific instrument.",
                            "Count active versus total entries in snapshot {view}; no offer preview.",
                            "Read the entry counts for queue snapshot {view}. No ranking or changes.",
                        )
                    ),
                    Call("queue", queue_ref="{view}"),
                    Assistant(
                        (
                            "Snapshot {view}: {result.active} active of {result.total} total requests.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
