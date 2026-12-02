"""Move a draft club shift only when coverage and handoffs survive the move."""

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


def _span(start, end):
    return f"{start}–{end}"


def _files():
    rng = Random(62411)
    ids = rng.sample(range(0x100000, 0x1000000), 1200 * 6)
    for i in range(1200):
        event, roster, request, check, desk, receipt = (
            f"{n:06x}" for n in ids[i * 6 : (i + 1) * 6]
        )
        mode = i % 4
        start = rng.randrange(5, 60, 5)
        left_end = start + rng.randint(12, 20)
        right_start = left_end + rng.randint(5, 15)
        end = right_start + rng.randint(10, 19)
        move_start = left_end - rng.randint(1, 4)
        move_end = right_start + rng.randint(1, 4)
        if mode == 1:
            move_end = right_start - rng.randint(0, 4)
        if mode == 2:
            donor_end = rng.choice((start, rng.randint(move_start, move_end - 1)))
        else:
            donor_end = rng.randint(move_end, end)
        person = rng.choice(("Nora", "Jules", "Amir", "Inez", "Tess", "Dev"))
        target, donor = rng.sample(
            ("sky desk", "scope queue", "welcome table", "chart station"), 2
        )
        yield (
            event,
            (
                (start, end, left_end, right_start, donor_end),
                {
                    "ref": roster,
                    "watch": _span(start, end),
                    "target": target,
                    "target_staff": f"Lin {_span(start, left_end)}; Mo {_span(right_start, end)}",
                    "donor": donor,
                    "donor_staff": (
                        f"{person} {_span(start, end)}; Bea {_span(start, donor_end)}"
                        if donor_end > start
                        else f"{person} {_span(start, end)}"
                    ),
                },
                (move_start, move_end),
                {
                    "ref": request,
                    "volunteer": person,
                    "target": target,
                    "donor": donor,
                    "move": _span(move_start, move_end),
                },
                {
                    "ref": desk,
                    "volunteer": person,
                    "accepted": _span(
                        move_start,
                        move_end - rng.randint(1, 3) if mode == 3 else move_end,
                    ),
                },
                check,
                receipt,
            ),
        )


FILES = dict(_files())


def _roster(event):
    return FILES[event][1]


def _request(event):
    return FILES[event][3]


def _desk(event):
    return FILES[event][4]


def _preview(event, roster, request):
    times, baseline, move, proposal, _, preview, _ = FILES[event]
    if (roster, request) != (baseline["ref"], proposal["ref"]):
        return {"status": "stale inputs"}
    _, end, left_end, right_start, donor_end = times
    move_start, move_end = move
    overlap = min(left_end - move_start, move_end - right_start)
    covered = min(end, donor_end)
    # The mover is deleted for just the proposed interval, not their entire watch.
    donor_gap = (
        _span(max(covered, move_start), move_end) if covered < move_end else "none"
    )
    return {
        "ref": preview,
        "overlap_min": max(0, overlap),
        "target_gap": _span(move_end, right_start)
        if move_end < right_start
        else "none",
        "donor_gap": donor_gap,
    }


def _outcome(event):
    request, desk = _request(event), _desk(event)
    check = _preview(event, _roster(event)["ref"], request["ref"])
    if check["overlap_min"] < 1:
        return "handoff_break"
    if check["donor_gap"] != "none":
        return "gap_moves"
    if (desk["volunteer"], desk["accepted"]) != (request["volunteer"], request["move"]):
        return "different_acceptance"
    return "move"


def _move(event, preview, desk):
    _, _, _, _, acceptance, check, receipt = FILES[event]
    if (preview, desk) != (check, acceptance["ref"]) or _outcome(event) != "move":
        return {"status": "not moved"}
    return {"receipt": receipt, "status": "draft updated"}


def _cases(rng, count, *, outcome=None):
    pool = [event for event in FILES if outcome is None or _outcome(event) == outcome]
    for event in rng.sample(pool, count):
        yield {"event": event}


EVENT = Parameter(("event", "watch_id"))
ROSTER = Call("roster", event="{event}", save_as="roster")
REQUEST = Call("request", event="{event}", save_as="request")
DESK = Call("desk", event="{event}", save_as="desk")
MOVE = User(
    (
        "Apply the draft shift move for {event} only if both posts stay covered, the target handoffs overlap, and the desk logged acceptance of that exact move window.",
        "Can we use the filed move on {event}? Change the draft only with continuous coverage on both posts, overlap at each new handoff, and acceptance for the same interval.",
        "Move the volunteer in draft {event} only if it fixes coverage without shifting the gap, gives overlapping target handoffs, and matches the desk's acceptance interval.",
    )
)


def _conditional(outcome):
    trace = (
        MOVE,
        ROSTER,
        REQUEST,
        Call(
            "preview",
            event="{event}",
            roster="{roster.ref}",
            request="{request.ref}",
            save_as="check",
        ),
    )
    if outcome == "handoff_break":
        trace += (
            Assistant(
                (
                    "The target handoff has zero overlap (coverage gap: {check.target_gap}). No move made.",
                )
            ),
        )
    elif outcome == "gap_moves":
        trace += (
            Assistant(
                (
                    "The move would leave {request.donor} uncovered at {check.donor_gap}. No move made.",
                )
            ),
        )
    else:
        trace += (DESK,)
        if outcome == "different_acceptance":
            trace += (
                Assistant(
                    (
                        "Coverage works, but {desk.volunteer} accepted {desk.accepted}, not {request.move}. No move made.",
                    )
                ),
            )
        else:
            trace += (
                Call("move", event="{event}", preview="{check.ref}", desk="{desk.ref}"),
                Assistant(
                    (
                        "Draft {result.receipt}: {request.volunteer} covers {request.target} at {request.move}, with overlap at both handoffs and no gap at {request.donor}.",
                    )
                ),
            )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="astronomy_club_volunteer_shift_continuity",
    offer_all_tools=True,
    tools=(
        Tool(
            "roster",
            ("read_watch_roster", "get_post_intervals"),
            (
                "Read both posts' current coverage in event minutes.",
                "Get scheduled intervals before any reassignment.",
            ),
            (EVENT,),
        ),
        Tool(
            "request",
            ("read_shift_move_request", "get_reassignment_card"),
            (
                "Read the proposed volunteer, posts, and move interval.",
                "Get proposed move details without checking cover.",
            ),
            (EVENT,),
        ),
        Tool(
            "desk",
            ("read_volunteer_acceptance", "get_desk_acknowledgment"),
            (
                "Read the independently logged accepted volunteer and interval.",
                "Get the desk's acceptance window, not the proposed window.",
            ),
            (EVENT,),
        ),
        Tool(
            "preview",
            ("preview_coverage_after_move", "compute_handoff_impact"),
            (
                "Using roster and request refs, preview both posts' gaps and minimum target overlap.",
                "Check gaps and handoffs after the proposed move; takes roster and request refs.",
            ),
            (
                EVENT,
                Parameter(("roster", "baseline_ref")),
                Parameter(("request", "move_ref")),
            ),
        ),
        Tool(
            "move",
            ("apply_draft_roster_move", "update_practice_roster"),
            (
                "Record only a covered draft move using preview and acceptance refs.",
                "Update the draft roster with a passing coverage preview and desk acceptance ref.",
            ),
            (
                EVENT,
                Parameter(("preview", "coverage_ref")),
                Parameter(("desk", "acceptance_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            _conditional(outcome)
            for outcome in (
                "move",
                "handoff_break",
                "gap_moves",
                "different_acceptance",
            )
        ),
        Task(
            "baseline_intervals",
            (
                (
                    User(
                        (
                            "What coverage is on the original roster for {event}? Don't move anyone.",
                            "Read both posts' scheduled intervals for {event}, before reassignment.",
                            "Who currently covers each post on {event}, and when?",
                        )
                    ),
                    ROSTER,
                    Assistant(
                        (
                            "{roster.target}: {roster.target_staff}. {roster.donor}: {roster.donor_staff}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "request_only",
            (
                (
                    User(
                        (
                            "What move was proposed on {event}? Don't check coverage or apply it.",
                            "Read the filed reassignment request for {event}; no draft changes.",
                            "For {event}, who was proposed to move where and when?",
                        )
                    ),
                    REQUEST,
                    Assistant(
                        (
                            "The request moves {request.volunteer} from {request.donor} to {request.target} at {request.move}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "acceptance_only",
            (
                (
                    User(
                        (
                            "What interval did the volunteer actually accept for {event}? I only need the desk log.",
                            "Read {event}'s accepted move window, not the proposed one.",
                            "For {event}, check who acknowledged which interval. Don't apply anything.",
                        )
                    ),
                    DESK,
                    Assistant(
                        ("The desk logged {desk.volunteer} accepting {desk.accepted}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("roster", _roster),
        ("request", _request),
        ("desk", _desk),
        ("preview", _preview),
        ("move", _move),
    )
}
