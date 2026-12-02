"""Check item-scoped declarations, room movements and attributed participation without inferring ballots."""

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
    rng = Random(921326)
    refs = iter(rng.sample(range(1000, 10000), 5 * 360))
    for _ in range(360):
        item, session, other, review, draft = (str(next(refs)) for _ in range(5))
        member = rng.choice(("Ames", "Bedi", "Chao", "Diaz", "Ives", "Kato"))
        start = rng.randrange(9 * 60, 17 * 60, 3)
        end = start + rng.randrange(7, 17)
        declaration = rng.choice((item, item, other, "scope unstated", "none filed"))
        movement = rng.choice(
            (
                (),
                None,
                (("out", start - 2), ("in", end + 1)),
                (("in", start + 3), ("out", start - 2)),  # entered out of time order
                (("out", start + 2), ("in", end - 2)),
                (("out", end), ("in", end + 3)),
                (("out", start - 5), ("in", start - 1), ("out", start + 3)),
            )
        )
        action = rng.choice(
            ("spoke", "moved amendment", "asked question", "submitted ballot")
        )
        activity = rng.choice(
            (
                None,
                (),
                (),
                ((other, end, action),),
                ((item, start + 1, action),),
                ((item, end - 1, action),),
                ((item, end, action),),
            )
        )
        filed = rng.choice(("activity logged", "none logged", "blank"))
        yield (
            item,
            session,
            review,
            draft,
            member,
            start,
            end,
            declaration,
            movement,
            activity,
            filed,
        )


AGENDA = {}
DECLARATIONS = {}
MOVEMENTS = {}
REVIEWS = {}
DRAFTS = {}
for (
    item,
    session,
    review,
    draft,
    member,
    start,
    end,
    declaration,
    movement,
    activity,
    filed,
) in _fixtures():
    AGENDA[item] = (session, review, member, start, end)
    DECLARATIONS[item, member] = declaration
    MOVEMENTS[session, member] = movement
    REVIEWS[review] = (item, session, activity, draft)
    DRAFTS[draft] = filed


def _time(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _agenda(item):
    _, review, _, start, end = AGENDA[item]
    return {
        "window": f"{_time(start)} till {_time(end)} (close excluded)",
        "review": review,
    }


def _declaration(item, member):
    scope = DECLARATIONS[item, member]
    if scope == "none filed":
        return "No declaration filed."
    if scope == "scope unstated":
        return "A declaration is filed, but no item scope is stated."
    if scope != item:
        return f"Declaration names item {scope}, not the requested item."
    return "Declaration names this item."


def _movements(session, member):
    events = MOVEMENTS[session, member]
    if events is None:
        return "Room log missing."
    suffix = (
        "; ".join(f"{direction} {_time(at)}" for direction, at in events)
        or "no transitions"
    )
    return f"Present at roll call; entries as filed: {suffix}."


def _attendance(events, start, end):
    if events is None:
        return "Room log missing.", ()
    outside = []
    departed = None
    for direction, at in sorted(events, key=lambda event: event[1]):
        if direction == "out":
            departed = at
        elif departed is not None:
            outside.append((departed, at))
            departed = None
    if departed is not None:
        outside.append((departed, end))
    overlapping = tuple(
        (max(start, out), min(end, back))
        for out, back in outside
        if max(start, out) < min(end, back)
    )
    if not overlapping:
        return "No logged absence during the item.", overlapping
    if overlapping == ((start, end),):
        return "Logged out for the entire item.", overlapping
    gaps = ", ".join(f"{_time(out)}–{_time(back)}" for out, back in overlapping)
    return f"Logged out during {gaps}.", overlapping


def _review(review, member):
    item, session, activity, draft = REVIEWS[review]
    _, _, _, start, end = AGENDA[item]
    attendance, outside = _attendance(MOVEMENTS[session, member], start, end)
    observed = tuple(
        (at, action)
        for key, at, action in activity or ()
        if key == item and start <= at < end
    )
    if observed:
        at, action = observed[0]
        status, note = "activity logged", f"Item activity: {action} at {_time(at)}."
        if any(out <= at < back for out, back in outside):
            status = "unverified"
            note += " That time conflicts with the room log."
    elif activity is None:
        status, note = "unverified", "Participation log missing."
    elif any(key == item for key, _, _ in activity):
        status, note = (
            "unverified",
            "An activity entry names the item but falls outside its window.",
        )
    else:
        status, note = "none logged", "No attributed activity logged for this item."
    return {
        "finding": f"{_declaration(item, member)} {attendance} {note}",
        "status": status,
        "draft": draft,
    }


def _check(draft, status):
    filed = DRAFTS[draft]
    if status == "unverified":
        return f"Draft: {filed}; source records do not verify that label. Leave it unchanged."
    if filed == status:
        return f"Draft agrees with the source logs ({status})."
    if filed == "blank":
        return f"Draft blank; source logs show {status}."
    return f"Mismatch: draft says {filed}; source logs show {status}."


def _cases(rng, count):
    for item in rng.sample(tuple(AGENDA), count):
        session, _, member, _, _ = AGENDA[item]
        yield {"item": item, "member": member, "session": session}


AGENDA_ENTRY = Call("agenda", item="{item}", save_as="item_entry")
REVIEW = Call(
    "review", review="{item_entry.review}", member="{member}", save_as="evidence"
)
SCHEMA = Schema(
    id="board_minutes_conflicted_member_vote_participation",
    tools=(
        Tool(
            "agenda",
            ("get_item_window", "read_agenda_slot"),
            (
                "Read the item's actual open and close times and participation review reference.",
                "Look up the agenda interval and its linked evidence bundle.",
            ),
            (Parameter(("item", "item_ref")),),
        ),
        Tool(
            "declaration",
            ("read_conflict_scope", "get_declared_interest"),
            (
                "Read a member's declared scope for the requested item.",
                "Check whether a declaration names this item, another item, or no scope.",
            ),
            (Parameter(("item", "item_ref")), Parameter(("member", "member_name"))),
        ),
        Tool(
            "movements",
            ("read_room_movements", "get_attendance_entries"),
            (
                "Read departures and returns as filed for a member and session.",
                "Get the room register and roll call, not activity or ballots.",
            ),
            (
                Parameter(("session", "meeting_ref")),
                Parameter(("member", "member_name")),
            ),
        ),
        Tool(
            "review",
            ("reconcile_item_activity", "check_item_participation"),
            (
                "Align a member's declared scope, room times and attributed activity by item.",
                "Review conflicts and logged participation for one item; never infer a ballot.",
            ),
            (
                Parameter(("review", "evidence_ref")),
                Parameter(("member", "member_name")),
            ),
        ),
        Tool(
            "check",
            ("audit_participation_draft", "compare_activity_label"),
            (
                "Compare a draft activity label with reviewed source evidence; no edits.",
                "Check independently filed minutes against the participation review.",
            ),
            (
                Parameter(("draft", "draft_ref")),
                Parameter(("status", "reviewed_activity")),
            ),
        ),
    ),
    tasks=(
        Task(
            "review_activity",
            (
                (
                    User(
                        (
                            "For {member} on item {item}, check declared scope, time out of the room and documented activity. No vote inference.",
                            "Was anything recorded about {member}'s conflict and participation on item {item}? Cross-check the room log.",
                            "Review {member} on item {item}: scope, departures or returns during it, and attributed participation only.",
                        )
                    ),
                    AGENDA_ENTRY,
                    REVIEW,
                    Assistant(
                        (
                            "{evidence.finding} These records don't show how the member voted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_minutes",
            (
                (
                    User(
                        (
                            "Audit the draft participation label for {member} on item {item} against the logs; no edits.",
                            "Can the draft's activity label for {member}, item {item}, be verified? Only report.",
                            "Before any change to item {item}, compare {member}'s draft activity entry with the source records.",
                        )
                    ),
                    AGENDA_ENTRY,
                    REVIEW,
                    Call("check", draft="{evidence.draft}", status="{evidence.status}"),
                    Assistant(("{evidence.finding} {result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_scope",
            (
                (
                    User(
                        (
                            "Did {member}'s declaration actually name item {item}? Just read the declared scope.",
                            "Look up the conflict statement for {member} in relation to item {item}; leave attendance aside.",
                            "Which item, if any, did {member} put on the declaration associated with item {item}?",
                        )
                    ),
                    Call("declaration", item="{item}", member="{member}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_movements",
            (
                (
                    User(
                        (
                            "Read {member}'s room register for meeting {session}, as filed. Don't tie it to a vote.",
                            "Just give the departures and returns for {member} at session {session}.",
                            "What did the room clerk record about {member}'s movements during meeting {session}?",
                        )
                    ),
                    Call("movements", session="{session}", member="{member}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_window",
            (
                (
                    User(
                        (
                            "When did debate on item {item} open and close? Just the agenda record.",
                            "Read the actual time window for item {item}, not the scheduled slot.",
                            "I need the logged opening and closing times for item {item} only.",
                        )
                    ),
                    AGENDA_ENTRY,
                    Assistant(("Item {item}: {item_entry.window}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "agenda": (direct_case, _agenda),
    "declaration": (direct_case, _declaration),
    "movements": (direct_case, _movements),
    "review": (direct_case, _review),
    "check": (direct_case, _check),
}
