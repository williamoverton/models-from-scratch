"""Bound one temporary fountain installation using dated absence and presence records."""

from datetime import date, timedelta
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


_STATES = ("bounded", "conflicting_photo", "same_day_unordered", "wrong_site")
_SITES = (
    "Pump Court",
    "Rill Yard",
    "Cherry Walk",
    "Weavers Green",
    "Boathouse Steps",
    "North Quad",
)


def _fixtures():
    rng = Random(131744)
    states = list(_STATES) * 256
    rng.shuffle(states)
    start_days = rng.sample(range(15000), len(states))
    for state, offset in zip(states, start_days):
        run, frame, receipt = (
            f"{value:011x}" for value in rng.sample(range(1 << 44), 3)
        )
        site, other = rng.sample(_SITES, 2)
        start = date(1976, 1, 1) + timedelta(days=offset)
        duration = rng.randrange(8, 52)
        observed_day = rng.randrange(2, duration - 1)
        photo_day = rng.randrange(1, duration)
        if state == "conflicting_photo" or (state == "wrong_site" and rng.randrange(2)):
            photo_day = rng.choice(
                (-rng.randrange(1, 5), duration + rng.randrange(1, 5))
            )
        elif state == "same_day_unordered":
            photo_day = rng.choice((0, duration))

        def day(offset):
            return (start + timedelta(days=offset)).isoformat()

        yield (
            run,
            (
                state,
                {"site": site, "runs": 1, "frame": frame, "approved": day(-28)},
                {
                    "empty_before": day(0),
                    "present": day(observed_day),
                    "empty_after": day(duration),
                },
                {
                    "site": other if state == "wrong_site" else site,
                    "taken": day(photo_day),
                    "condition": "fountain present",
                },
                receipt,
            ),
        )


_RUNS = dict(_fixtures())
_FRAMES = {card["frame"]: photo for _, card, _, photo, _ in _RUNS.values()}


def _card(run):
    return _RUNS[run][1]


def _checks(run):
    return _RUNS[run][2]


def _frame(frame):
    return _FRAMES[frame]


def _bounds(checks, photo):
    return {
        "first_seen": min(checks["present"], photo["taken"]),
        "last_seen": max(checks["present"], photo["taken"]),
    }


def _compare(run, frame):
    _, card, checks, _, _ = _RUNS[run]
    photo = _FRAMES[frame]
    if frame != card["frame"]:
        return {"status": "unlinked frame"}
    if photo["site"] != card["site"]:
        return {"status": "different site"}
    if photo["taken"] in (checks["empty_before"], checks["empty_after"]):
        return {"status": "same day, order unknown"}
    if not checks["empty_before"] < photo["taken"] < checks["empty_after"]:
        return {"status": "outside empty-check bounds"}
    return {"status": "agrees", **_bounds(checks, photo)}


def _file(run, frame):
    evidence = _compare(run, frame)
    if evidence["status"] != "agrees":
        return {"status": "not filed"}
    return {"receipt": _RUNS[run][4]}


def _cases(rng, count, *, state=None, unique_photo=False):
    pool = {}
    for key, (outcome, _, _, photo, _) in _RUNS.items():
        if state is None or outcome == state:
            signature = (photo["site"], photo["taken"]) if unique_photo else key
            pool.setdefault(signature, key)
    for key in rng.sample(list(pool.values()), count):
        yield {"run": key, "frame": _RUNS[key][1]["frame"]}


_AUDIT = User(
    (
        "Bound the setup and takedown for run {run} from the site checks and linked photograph. File the bounds only if those sources agree on the site and presence window; don't turn sightings into event dates.",
        "For {run}, use the empty and occupied checks plus the linked frame. Record the tightest date bounds only if the frame is from the run site and fits between the empty checks.",
        "Check {run}'s single temporary run against both sources. Save setup and removal intervals if the linked photo confirms the same site and fits the dates; otherwise explain and don't file.",
    )
)
_CARD = Call("card", run="{run}", save_as="card")
_CHECKS = Call("checks", run="{run}", save_as="checks")


def _audit(state):
    steps = (
        _CARD,
        _CHECKS,
        Call("frame", frame="{card.frame}", save_as="photo"),
        Call("compare", run="{run}", frame="{card.frame}", save_as="compared"),
    )
    if state == "bounded":
        steps += (Call("file", run="{run}", frame="{card.frame}", save_as="filed"),)
        reply = (
            "Setup: after the {checks.empty_before} check and by the {compared.first_seen} sighting. "
            "Removal: after the {compared.last_seen} sighting and by the {checks.empty_after} check. "
            "These are bounds, not event dates. Filed: {filed.receipt}."
        )
    elif state == "wrong_site":
        reply = (
            "The frame shows {photo.site}, not {card.site}. Checks alone bound setup after {checks.empty_before} "
            "and by {checks.present}, and removal after {checks.present} and by {checks.empty_after}. Nothing filed."
        )
    elif state == "same_day_unordered":
        reply = (
            "The {photo.taken} photo and an empty check share a date at {card.site}. With no recorded times, "
            "their order is unknown. The photo can't tighten the bounds. Site checks alone bound setup after "
            "the {checks.empty_before} empty check and by the {checks.present} sighting, and removal after "
            "that sighting and by the {checks.empty_after} empty check. Nothing filed."
        )
    else:
        reply = (
            "At {card.site}, the {photo.taken} sighting falls outside the empty checks on {checks.empty_before} "
            "and {checks.empty_after}. The records don't reconcile for a single run. Nothing filed."
        )
    return Task(
        state, ((_AUDIT, *steps, Assistant((reply,))),), partial(_cases, state=state)
    )


def _read(task_id, prompts, call, reply, cases=_cases):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), cases)


_RUN = Parameter(("run", "exhibit_run"))
_FRAME = Parameter(("frame", "photo_ref"))
SCHEMA = Schema(
    "fountain_exhibit_temporary_installation_chronology",
    (
        Tool(
            "card",
            ("read_temporary_run", "open_exhibit_card"),
            (
                "Read the site, run count, approval day and frame reference.",
                "Open the exhibit's dated scope card and photo cross-reference.",
            ),
            (_RUN,),
        ),
        Tool(
            "checks",
            ("read_site_checks", "open_attendant_log"),
            (
                "Read dated on-site present and empty checks for a run.",
                "Find the attendant's sightings and absence records.",
            ),
            (_RUN,),
        ),
        Tool(
            "frame",
            ("read_photo_docket", "open_frame_record"),
            (
                "Read where and when a frame shows the fountain.",
                "Look up a photograph's independently logged site and capture date.",
            ),
            (_FRAME,),
        ),
        Tool(
            "compare",
            ("compare_chronology_sources", "reconcile_frame_checks"),
            (
                "Compare the linked photo against site and dated checks; return corroborated sighting bounds.",
                "Check whether a run's photo and attendant log agree and find first and last sightings.",
            ),
            (_RUN, _FRAME),
        ),
        Tool(
            "file",
            ("file_installation_bounds", "record_temporary_window"),
            (
                "Save setup and removal bounds supported by a run and its photo.",
                "Record corroborated date intervals in the local run ledger.",
            ),
            (_RUN, _FRAME),
        ),
    ),
    (
        *(_audit(state) for state in _STATES),
        _read(
            "run_scope",
            (
                "Where and when was run {run} approved, and what frame is linked?",
                "Read the scope card for {run}, not the site log.",
                "Give me {run}'s site, approval date and linked photo reference.",
            ),
            _CARD,
            "One run at {card.site}, approved {card.approved}. Linked frame: {card.frame}.",
        ),
        _read(
            "attendant_dates",
            (
                "Give me the onsite check dates for {run}.",
                "When did the attendant see {run} present and absent?",
                "Read the empty and occupied dates in the log for {run}.",
            ),
            _CHECKS,
            "Empty on {checks.empty_before} and {checks.empty_after}; present on {checks.present}.",
        ),
        _read(
            "photo_date",
            (
                "Where and when was frame {frame} taken?",
                "Read capture details for photo {frame}.",
                "For {frame}, report its recorded capture day and site, not the setup date.",
            ),
            Call("frame", frame="{frame}"),
            "Captured at {result.site} on {result.taken}; {result.condition}.",
            partial(_cases, unique_photo=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("card", _card),
        ("checks", _checks),
        ("frame", _frame),
        ("compare", _compare),
        ("file", _file),
    )
}
