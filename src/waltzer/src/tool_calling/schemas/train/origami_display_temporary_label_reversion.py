"""Replay dated display titles without modifying the registered title."""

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


def _day(day):
    return f"2031-01-{day:02}"


def _fixtures():
    rng = Random(6681)
    titles = (
        "Paper Tern",
        "Fox in Rain",
        "Dawn Petrel",
        "Station Hare",
        "The Reed Moth",
    )
    banners = (
        "Winter Flock",
        "Night Watch",
        "Folds at Dusk",
        "January Flight",
        "White Paper Week",
    )
    rows = {}
    for display, docket in zip(
        rng.sample(range(100, 900), 30), rng.sample(range(1000, 9900), 30)
    ):
        collection = rng.choice(titles)
        banners_here = rng.sample(banners, 2)
        first, second = rng.sample(range(3, 17), 2)
        p = rng.randint(1, 3)
        events = [
            (banners_here[0], _day(first), _day(first + rng.randint(2, 8)), p),
            (
                banners_here[1],
                _day(second),
                _day(second + rng.randint(2, 8)),
                rng.randint(1, 3),
            ),
        ]
        observed = {
            _day(d): rng.choice((None, collection, collection, *banners_here))
            for d in range(1, 27)
        }
        proof_refs = dict(
            zip(
                observed,
                (f"P{n}" for n in rng.sample(range(10000, 99999), len(observed))),
            )
        )
        rows[f"D{display}"] = (f"E{docket}", collection, events, observed, proof_refs)
    return rows


DISPLAYS = _fixtures()
DOCKETS = {row[0]: row for row in DISPLAYS.values()}


def _proof_index():
    # A receipt is an opaque handle for one display and day, not a coded verdict.
    rng = Random(3645)
    entries = [
        (docket, day) for docket, _, _, _, refs in DISPLAYS.values() for day in refs
    ]
    return dict(
        zip(entries, (f"R{n}" for n in rng.sample(range(10000, 99999), len(entries))))
    )


RECEIPTS = _proof_index()
RECEIPT_DAYS = {ref: entry for entry, ref in RECEIPTS.items()}


def _cases(rng, count):
    for display in rng.choices(tuple(DISPLAYS), k=count):
        yield {"display": display}


def _dated_cases(rng, count):
    for case in _cases(rng, count):
        events = DISPLAYS[case["display"]][2]
        boundaries = [day for _, start, end, _ in events for day in (start, end)]
        case["day"] = rng.choice(
            [*boundaries, _day(rng.randint(1, 26)), _day(rng.randint(1, 26))]
        )
        yield case


def _register(display):
    return {"registered": DISPLAYS[display][1]}


def _schedule(display):
    docket, collection, events, *_ = DISPLAYS[display]
    intervals = "; ".join(
        f"{title}: [{start}, {end}), priority {p}" for title, start, end, p in events
    )
    return {"intervals": intervals, "collection": collection, "docket": docket}


def _winners(row, day):
    active = [(title, p) for title, start, end, p in row[2] if start <= day < end]
    if not active:
        return [row[1]], "collection title; no event active"
    highest = max(p for _, p in active)
    top = [title for title, p in active if p == highest]
    return top, "equal top priority; unresolved" if len(
        top
    ) > 1 else f"active event, priority {highest}"


def _replay(docket, day):
    top, reason = _winners(DOCKETS[docket], day)
    return {
        "title": " or ".join(top),
        "basis": reason,
        "receipt": RECEIPTS[docket, day],
    }


def _dated_proof(display, day):
    _, _, _, observed, refs = DISPLAYS[display]
    actual = observed[day]
    return {
        "observation": f"{refs[day]} reads ‘{actual}’"
        if actual
        else "no dated photograph"
    }


def _verify(receipt):
    docket, day = RECEIPT_DAYS[receipt]
    row = DOCKETS[docket]
    top, _ = _winners(row, day)
    actual = row[3][day]
    photo = row[4][day]
    if actual is None:
        finding = "No dated proof; schedule only."
    elif actual not in top:
        finding = f"Photo {photo} reads ‘{actual}’, contradicting the schedule."
    elif len(top) > 1:
        finding = f"Photo {photo} reads ‘{actual}’, but the schedule is tied."
    else:
        finding = f"Dated photo confirms ‘{actual}’."
    return {"finding": finding}


DISPLAY = Parameter(("display", "display_record"))
DAY = Parameter(("day", "local_date"))
SCHEMA = Schema(
    id="origami_display_temporary_label_reversion",
    tools=(
        Tool(
            "register",
            ("read_registered_title", "lookup_collection_title"),
            (
                "Read the permanent collection title without changes.",
                "Look up registration independently of event labels.",
            ),
            (DISPLAY,),
        ),
        Tool(
            "schedule",
            ("read_event_intervals", "get_label_schedule"),
            (
                "Read exact event windows, priorities and replay docket.",
                "Fetch title intervals: start inclusive, end exclusive; higher priority wins.",
            ),
            (DISPLAY,),
        ),
        Tool(
            "replay",
            ("replay_display_title", "resolve_dated_label"),
            (
                "Replay the effective title by docket and date, retaining top-priority ties.",
                "Resolve an event label as of a day or revert to collection title.",
            ),
            (Parameter(("docket", "schedule_ref")), DAY),
        ),
        Tool(
            "photo",
            ("read_dated_label_photo", "lookup_title_witness"),
            (
                "Read an independent wall-label photo for a display and date.",
                "Find what the wall card showed that day, if photographed.",
            ),
            (DISPLAY, DAY),
        ),
        Tool(
            "verify",
            ("audit_replayed_title", "compare_replay_to_photo"),
            (
                "Compare the schedule replay with independent same-day proof by receipt.",
                "Check whether the dated photo substantiates the replay.",
            ),
            (Parameter(("receipt", "replay_receipt")),),
        ),
    ),
    tasks=(
        Task(
            "permanent_title",
            (
                (
                    User(
                        (
                            "What's the registered collection title for {display}, not its event title?",
                            "Give me {display}'s permanent title from the register.",
                            "Look up the collection entry for {display}; don't change its title.",
                        )
                    ),
                    Call("register"),
                    Assistant(("The registered title is ‘{result.registered}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "intervals",
            (
                (
                    User(
                        (
                            "List {display}'s exact display-title intervals and priorities.",
                            "Show when each temporary title starts and stops for {display}.",
                            "Give me the event label windows and their priority values for {display}.",
                        )
                    ),
                    Call("schedule"),
                    Assistant(
                        (
                            "Start inclusive, end exclusive: {result.intervals}. Outside the windows: ‘{result.collection}’.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "as_of",
            (
                (
                    User(
                        (
                            "Replay {display}'s scheduled title on {day}, reverting to collection title if needed.",
                            "On {day}, what title was due on the label for {display}? Report any tie.",
                            "Which title does {display}'s event schedule select on {day}? Don't edit the register.",
                        )
                    ),
                    Call("schedule", save_as="schedule", display="{display}"),
                    Call("replay", docket="{schedule.docket}", day="{day}"),
                    Assistant(
                        ("Scheduled on {day}: {result.title} ({result.basis}).",)
                    ),
                ),
            ),
            _dated_cases,
        ),
        Task(
            "just_photo",
            (
                (
                    User(
                        (
                            "What does the dated wall-label photo show for {display} on {day}?",
                            "For {display} on {day}, read the photo, not the planned title.",
                            "Is there photographic evidence of the title at {display} on {day}?",
                        )
                    ),
                    Call("photo"),
                    Assistant(("Evidence for {day}: {result.observation}.",)),
                ),
            ),
            _dated_cases,
        ),
        Task(
            "verify_replay",
            (
                (
                    User(
                        (
                            "Check the scheduled title for {display} on {day} against dated photographic proof.",
                            "Did the wall label at {display} on {day} actually match the schedule?",
                            "Audit {display}'s title on {day}, distinguishing planned from observed.",
                        )
                    ),
                    Call("schedule", save_as="schedule", display="{display}"),
                    Call(
                        "replay",
                        save_as="replay",
                        docket="{schedule.docket}",
                        day="{day}",
                    ),
                    Call("verify", receipt="{replay.receipt}"),
                    Assistant(
                        (
                            "Scheduled: {replay.title} ({replay.basis}). {result.finding}",
                        )
                    ),
                ),
            ),
            _dated_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "register": (direct_case, _register),
    "schedule": (direct_case, _schedule),
    "replay": (direct_case, _replay),
    "photo": (direct_case, _dated_proof),
    "verify": (direct_case, _verify),
}
