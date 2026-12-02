"""Replay exact carry exceptions for a fictional library coupon reset."""

from dataclasses import dataclass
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


TERM_LENGTH = 14


@dataclass(frozen=True)
class Reset:
    previous: str
    current: str
    events: tuple[tuple[str, int | None], ...]
    permits: tuple[tuple[str, str, str], ...]


def _classify(reset):
    dates = {}
    for event, day in reset.events:
        dates.setdefault(event, set()).add(day)
    permitted = {
        event
        for origin, target, event in reset.permits
        if (origin, target) == (reset.previous, reset.current)
    }
    current, carried, unresolved = [], [], []
    for event, recorded_days in sorted(dates.items()):
        if None in recorded_days or len(recorded_days) != 1:
            unresolved.append(event)
            continue
        day = next(iter(recorded_days))
        if 0 <= day < TERM_LENGTH:
            current.append(event)
        elif -TERM_LENGTH <= day < 0 and event in permitted:
            carried.append(event)
    return current, carried, unresolved


def _records():
    rng = Random(89412)
    for number in rng.sample(range(10000, 99000), 416):
        previous, current, other = (f"T{n}" for n in rng.sample(range(100, 999), 3))
        a, b, c, d, e, f = rng.sample("ABCDEFGHJKLMNP", 6)
        now = rng.choice((0, 1, TERM_LENGTH - 1))
        before = rng.randint(-TERM_LENGTH, -1)
        events = [
            (a, now),
            (a, now),
            (b, before),
            (c, -1),
            (d, -TERM_LENGTH - 1),
            (e, rng.choice((None, None, 5, TERM_LENGTH))),
            (f, 2),
        ]
        if rng.randrange(3) == 0:
            events.append((f, rng.choice((None, -1, 2))))
        allowed = rng.choice((b, c))
        other_activity = c if allowed == b else b
        scope = rng.choice(("none", "one", "one", "both"))
        permits = [
            (other, current, other_activity),
            (previous, other, other_activity),
            (previous, current, rng.choice((d, e, a))),
        ]
        if scope != "none":
            permits.extend(((previous, current, allowed), (previous, current, allowed)))
        if scope == "both":
            permits.append((previous, current, other_activity))
        rng.shuffle(events)
        rng.shuffle(permits)
        reset = Reset(previous, current, tuple(events), tuple(permits))
        native, carried, unresolved = _classify(reset)
        capture = rng.choice(
            ("exact", "exact", "duplicate", "wrong term", "lost holds")
        )
        if capture == "duplicate":
            native.append(a)
        elif capture == "wrong term":
            carried.append(other_activity)
        elif capture == "lost holds":
            unresolved.clear()
        yield str(number), (reset, _render_groups(native, carried, unresolved))


def _render_groups(*groups):
    return "/".join("".join(sorted(group)) or "-" for group in groups)


RECORDS = dict(_records())


def window(reset):
    schedule, _ = RECORDS[reset]
    return {
        "prior": schedule.previous,
        "target": schedule.current,
        "days": f"prior: {-TERM_LENGTH}..-1; target: 0..{TERM_LENGTH - 1}",
    }


def register(reset):
    schedule, _ = RECORDS[reset]
    events = " ".join(
        f"{event}:{day if day is not None else '?'}" for event, day in schedule.events
    )
    permits = " ".join(
        f"{origin}>{target}:{event}" for origin, target, event in schedule.permits
    )
    return {"days": events, "permits": permits}


def replay(reset, term):
    schedule, _ = RECORDS[reset]
    if term != schedule.current:
        return {"status": "wrong target for this reset"}
    current, carried, unresolved = _classify(schedule)
    return {
        "groups": _render_groups(current, carried, unresolved),
        "held": len(unresolved),
    }


def stage(reset, term, groups):
    outcome = replay(reset, term)
    if outcome.get("held") != 0 or outcome["groups"] != groups:
        return {"status": "refused: unresolved or mismatched replay"}
    return {"draft": f"R{reset}"}


def audit(reset):
    schedule, rendered_export = RECORDS[reset]
    expected = _render_groups(*_classify(schedule))
    return {
        "expected": expected,
        "export": rendered_export,
        "finding": "agree" if expected == rendered_export else "differ",
    }


def cases(rng, count, *, clear=None):
    refs = [
        ref
        for ref, (schedule, _) in RECORDS.items()
        if clear is None or (not _classify(schedule)[2]) == clear
    ]
    for ref in rng.choices(refs, k=count):
        yield {"reset": ref, "term": RECORDS[ref][0].current}


RESET = Parameter(("reset", "reset_file"))
TERM = Parameter(("term", "destination_term"))
WINDOW = Call("window", reset="{reset}")
REPLAY = Call("replay", reset="{reset}", term="{term}")
DRAFT = User(
    (
        "Draft the replay of reset {reset} into {term} only if no activity timestamp is unresolved.",
        "For {term} on reset {reset}, prepare a replay draft only if every activity has a clear date.",
        "On {reset}, stage the {term} reset replay if there are no date holds. Otherwise show the holds without staging.",
    )
)
GROUPS = "Current/carried/unresolved IDs: {result.groups} (- means none)."

SCHEMA = Schema(
    id="library_coupon_promotion_cycle_reset_exceptions",
    tools=(
        Tool(
            "window",
            ("reset_term_window", "read_coupon_cycle"),
            (
                "Look up the source and destination term windows.",
                "Read term IDs and reset-relative day ranges.",
            ),
            (RESET,),
        ),
        Tool(
            "register",
            ("reset_source_register", "list_reset_inputs"),
            (
                "List raw activity days and scoped carry permits.",
                "Read activity rows and exact from/to/ID authorizations.",
            ),
            (RESET,),
        ),
        Tool(
            "replay",
            ("replay_coupon_reset", "project_cycle_credits"),
            (
                "Compute current/carried/unresolved IDs for an exact target term.",
                "Replay a reset without writing; deduplicate credits and keep date holds.",
            ),
            (RESET, TERM),
        ),
        Tool(
            "stage",
            ("stage_reset_replay", "draft_cycle_credits"),
            (
                "Draft only a matching current/carried/unresolved replay with no holds.",
                "Stage a fully resolved result using its three replay groups; make no live change.",
            ),
            (RESET, TERM, Parameter(("groups", "replay_groups"))),
        ),
        Tool(
            "audit",
            ("audit_reset_export", "compare_cycle_delivery"),
            (
                "Compare replay decisions with the captured export.",
                "Reconcile exported credits and holds against reset inputs.",
            ),
            (RESET,),
        ),
    ),
    tasks=(
        Task(
            "window",
            (
                (
                    User(
                        (
                            "What's the source and target term for reset {reset}, with day ranges?",
                            "Show the coupon reset windows on {reset}; no replay.",
                            "Which terms does {reset} bridge, and which days belong to each?",
                        )
                    ),
                    WINDOW,
                    Assistant(("{result.prior} to {result.target}. {result.days}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "inputs",
            (
                (
                    User(
                        (
                            "Read the activity days and exact carry authorizations on reset {reset}, without replaying.",
                            "Show me the source activity timestamps and exception ledger for {reset}.",
                            "Open {reset}'s raw activity and permit rows. Keep duplicates and missing dates visible.",
                        )
                    ),
                    Call("register", reset="{reset}"),
                    Assistant(
                        (
                            "Activity:day rows: {result.days}. From>to:ID permits: {result.permits}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "replay",
            (
                (
                    User(
                        (
                            "Replay {reset} into {term}; keep unresolved dates separate from earned credit.",
                            "Show new, authorized carry and unresolved activity IDs for {term} on {reset}. Don't stage.",
                            "What counts once in the {term} replay for {reset}, and what needs a date check?",
                        )
                    ),
                    REPLAY,
                    Assistant((GROUPS,)),
                ),
            ),
            cases,
        ),
        Task(
            "lookup_then_replay",
            (
                (
                    User(
                        (
                            "For reset {reset}, look up its destination term and replay into it. Don't stage anything.",
                            "Run a preview for the destination term listed on {reset}. I don't have the term ID.",
                            "Use the term window on {reset} to find the target and project its credits and holds.",
                        )
                    ),
                    Call("window", reset="{reset}", save_as="cycle"),
                    Call("replay", reset="{reset}", term="{cycle.target}"),
                    Assistant(("Term {cycle.target}. " + GROUPS,)),
                ),
            ),
            cases,
        ),
        Task(
            "stage_clear",
            (
                (
                    DRAFT,
                    REPLAY,
                    Call(
                        "stage",
                        reset="{reset}",
                        term="{term}",
                        groups="{result.groups}",
                        save_as="staged",
                    ),
                    Assistant(("Draft {staged.draft} staged. " + GROUPS,)),
                ),
            ),
            partial(cases, clear=True),
        ),
        Task(
            "stage_held",
            (
                (
                    DRAFT,
                    REPLAY,
                    Assistant(("No draft; {result.held} date hold(s). " + GROUPS,)),
                ),
            ),
            partial(cases, clear=False),
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Did reset {reset}'s export preserve both the replay credits and date holds?",
                            "Compare the captured coupon export with the reset replay for {reset}.",
                            "Audit the export on {reset} for lost holds or wrong credits, including duplicates.",
                        )
                    ),
                    Call("audit", reset="{reset}"),
                    Assistant(
                        (
                            "Replay and export {result.finding}: expected {result.expected}, exported {result.export} (current/carried/unresolved).",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "window": (direct_case, window),
    "register": (direct_case, register),
    "replay": (direct_case, replay),
    "stage": (direct_case, stage),
    "audit": (direct_case, audit),
}
