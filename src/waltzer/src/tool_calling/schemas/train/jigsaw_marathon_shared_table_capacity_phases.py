"""Audit phased seat limits without treating missing group counts as zero."""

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


def _fixtures():
    rng = Random(35818)
    profiles, rosters, surveys = {}, {}, {}
    for t, r, s in zip(
        *(rng.sample(range(10000, 99999), 2000) for _ in range(3)), strict=True
    ):
        table, roster, survey = f"TB{t}", f"GR{r}", f"FS{s}"
        start = rng.randrange(540, 960, 5)
        pivot, end = start + rng.randint(4, 7), start + 13
        low = rng.randint(5, 7)
        high = low + rng.randint(2, 3)
        leading = rng.randint(2, 4)
        trailing = low - leading + 1
        boundary = rng.choice(("inclusive", "exclusive"))
        mode = rng.choice(
            (
                "handoff",
                "overlap",
                "missing",
                "partial",
                "floor_missing",
                "diverge",
                "stagger",
            )
        )
        departure = pivot
        if mode in ("overlap", "partial", "floor_missing", "diverge"):
            departure += rng.randint(1, 3)
        arrival = pivot + 2 if mode == "stagger" else pivot
        first = (start, departure, leading, leading + 1)
        second = (arrival, end, None if mode == "missing" else trailing, trailing + 1)
        background = (start + 1, pivot - 1, 1, 2)
        if mode == "partial":
            background = (pivot, departure + 1, None, rng.randint(2, 5))
        elif mode == "floor_missing":
            background = (pivot, departure, 1, 2)
        phases = [(start, pivot, high), (pivot, end, low)]
        groups = [first, second, background]
        observed_phases = phases.copy()
        observed_groups = groups.copy()
        if mode == "diverge":
            observed_phases[-1] = (pivot, end, high)
        elif mode == "floor_missing":
            observed_groups[-1] = (pivot, departure, None, 2)
        elif mode in ("missing", "partial") and rng.randrange(2):
            missing = 1 if mode == "missing" else 2
            lo, hi, _, upper = groups[missing]
            observed_groups[missing] = (lo, hi, rng.randint(1, upper), upper)
        elif mode == "stagger":
            observed_groups[-1] = (start + 1, pivot - 1, 2, 2)
        profiles[table] = (phases, roster, survey, boundary)
        rosters[roster] = groups
        surveys[survey] = (observed_phases, observed_groups)
    return profiles, rosters, surveys


_PROFILES, _ROSTERS, _SURVEYS = _fixtures()


def _profile(table):
    phases, roster, survey, boundary = _PROFILES[table]
    return {
        "phases": ", ".join(f"{lo}–{hi}: {cap}" for lo, hi, cap in phases),
        "roster": roster,
        "survey": survey,
        "boundary": boundary,
    }


def _roster(roster):
    def describe(arrival, departure, count, upper):
        attendees = f"unknown (0–{upper})" if count is None else str(count)
        return f"{arrival}–{departure}: {attendees}"

    return {"groups": "; ".join(describe(*group) for group in _ROSTERS[roster])}


def _spans(minutes):
    spans = []
    for minute in minutes:
        if spans and spans[-1][1] + 1 == minute:
            spans[-1][1] = minute
        else:
            spans.append([minute, minute])
    return (
        ", ".join(str(lo) if lo == hi else f"{lo}–{hi}" for lo, hi in spans) or "none"
    )


def _check(phases, groups, boundary):
    over, possible = [], []
    for start, end, cap in phases:
        for minute in range(start, end):
            known = uncertainty = 0
            for arrival, departure, count, upper in groups:
                if arrival <= minute < departure + (boundary == "inclusive"):
                    if count is None:
                        uncertainty += upper
                    else:
                        known += count
            if known > cap:
                over.append(minute)
            elif known + uncertainty > cap:
                possible.append(minute)
    return {
        "over": _spans(over),
        "possible": _spans(possible),
        "evidence": "incomplete"
        if any(count is None for _, _, count, _ in groups)
        else "complete",
    }


def _audit(table, roster, boundary):
    return _check(_PROFILES[table][0], _ROSTERS[roster], boundary)


def _floor(survey, boundary):
    phases, counts = _SURVEYS[survey]
    return _check(phases, counts, boundary)


def _comparison(table):
    _, roster, survey, boundary = _PROFILES[table]
    return _audit(table, roster, boundary), _floor(survey, boundary)


def _flag(table, minutes):
    primary, floor = _comparison(table)
    if (
        primary["evidence"] == floor["evidence"] == "complete"
        and primary["over"] == floor["over"] == minutes != "none"
    ):
        return {"flagged": minutes}
    return {"flagged": "none"}


def _cases(rng, count, *, branch=None):
    pool = []
    for table, (_, roster, survey, boundary) in _PROFILES.items():
        if branch is not None:
            primary, floor = _comparison(table)
            if primary["evidence"] == "incomplete":
                status = "uncertain"
            elif floor["evidence"] == "incomplete":
                status = "floor_uncertain"
            elif primary["over"] != floor["over"]:
                status = "disagree"
            elif primary["over"] == "none":
                status = "clear"
            else:
                status = "over"
            if status != branch:
                continue
        pool.append(
            {"table": table, "roster": roster, "survey": survey, "boundary": boundary}
        )
    return rng.sample(pool, count)


TABLE = Parameter(("table", "table_ref"))
ROSTER = Parameter(("roster", "group_log"))
SURVEY = Parameter(("survey", "floor_survey"))
BOUNDARY = Parameter(("boundary", "departure_rule"))
PROFILE = Call("profile", table="{table}", save_as="profile")
AUDIT = Call(
    "audit",
    table="{table}",
    roster="{profile.roster}",
    boundary="{profile.boundary}",
    save_as="audit",
)
FLOOR = Call(
    "floor", survey="{profile.survey}", boundary="{profile.boundary}", save_as="floor"
)
FLAG = User(
    (
        "Flag the overloaded minutes on {table} only if the group audit and floor survey are both complete and agree exactly.",
        "For {table}, record a capacity problem only if the complete group audit and floor survey show identical overload.",
        "Use the recorded departure rule on {table}. Flag overload only when the complete group and floor records identify the same minutes.",
    )
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("profile", _profile),
        ("roster", _roster),
        ("audit", _audit),
        ("floor", _floor),
        ("flag", _flag),
    )
}

SCHEMA = Schema(
    id="jigsaw_marathon_shared_table_capacity_phases",
    offer_all_tools=True,
    tools=(
        Tool(
            "profile",
            ("read_seat_phases", "get_shared_table_limits"),
            (
                "Read table limits by phase, attendance references, and departure rule.",
                "Look up seat limits and the applicable presence boundary.",
            ),
            (TABLE,),
        ),
        Tool(
            "roster",
            ("read_group_presence", "list_table_attendance"),
            (
                "Read minute spans and group counts, retaining missing counts.",
                "Show the raw group log with bounds on unknown attendance.",
            ),
            (ROSTER,),
        ),
        Tool(
            "audit",
            ("audit_phased_capacity", "compare_seats_and_groups"),
            (
                "Use half-open seat phases; inclusive group departure counts its minute, exclusive does not.",
                "Find confirmed and possible overload minutes from table limits and group counts, honoring the departure rule.",
            ),
            (TABLE, ROSTER, BOUNDARY),
        ),
        Tool(
            "floor",
            ("check_floor_capacity", "audit_observed_seats"),
            (
                "Compute overload and evidence coverage from independent floor observations.",
                "Audit survey seat counts and group presence, not the roster.",
            ),
            (SURVEY, BOUNDARY),
        ),
        Tool(
            "flag",
            ("flag_capacity_overload", "record_seating_issue"),
            (
                "Record overload for verified minutes only (ranges include both ends).",
                "Log the agreed overloaded minute spans on the table.",
            ),
            (TABLE, Parameter(("minutes", "overload_minutes"))),
        ),
    ),
    tasks=(
        Task(
            "phases",
            (
                (
                    User(
                        (
                            "Show the limits and departure rule for {table}.",
                            "How do seat caps change over time at {table}? Include the departure rule.",
                            "Read the phase schedule and group boundary for {table}, no audit.",
                        )
                    ),
                    PROFILE,
                    Assistant(
                        (
                            "Limits (start included, end excluded): {profile.phases}. Departure: {profile.boundary}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "group_counts",
            (
                (
                    User(
                        (
                            "Read the raw attendance log {roster}. Keep missing counts visible.",
                            "Show group arrival/departure minutes and sizes on {roster}.",
                            "What did groups report on {roster}? I want the raw presence counts.",
                        )
                    ),
                    Call("roster", roster="{roster}"),
                    Assistant(("Groups: {result.groups}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "floor_only",
            (
                (
                    User(
                        (
                            "Audit survey {survey} on its own with {boundary} departures.",
                            "Use only floor survey {survey} and count departure minutes as {boundary}. Where might it be overloaded?",
                            "Check seat pressure on {survey}; use the {boundary} departure rule and no roster.",
                        )
                    ),
                    Call("floor", survey="{survey}", boundary="{boundary}"),
                    Assistant(
                        (
                            "Confirmed: {result.over}; possible only: {result.possible}. Evidence: {result.evidence}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "group_audit",
            (
                (
                    User(
                        (
                            "Audit {table} using the group log and posted seat caps only. Do not flag anything.",
                            "Where do group counts exceed phased limits at {table}? Keep uncertain minutes separate.",
                            "Check seat pressure at {table} from its roster. Report only, including possible overload.",
                        )
                    ),
                    PROFILE,
                    AUDIT,
                    Assistant(
                        (
                            "Confirmed: {audit.over}; possible only: {audit.possible}. Evidence: {audit.evidence}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "flag_verified",
            (
                (
                    FLAG,
                    PROFILE,
                    AUDIT,
                    FLOOR,
                    Call("flag", table="{table}", minutes="{audit.over}"),
                    Assistant(
                        (
                            "Flagged overloaded minutes {result.flagged}, with both ends included.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="over"),
        ),
        *(
            Task(
                f"flag_{branch}",
                ((FLAG, PROFILE, AUDIT, FLOOR, Assistant((reply,))),),
                partial(_cases, branch=branch),
            )
            for branch, reply in (
                ("clear", "Both complete sources report no overload. Nothing flagged."),
                (
                    "uncertain",
                    "Group evidence is {audit.evidence}; floor evidence is {floor.evidence}. The group audit confirms {audit.over} and marks {audit.possible} as possible only. Nothing flagged.",
                ),
                (
                    "floor_uncertain",
                    "Both sources confirm overload at {audit.over}, but the floor survey is incomplete. Nothing flagged.",
                ),
                (
                    "disagree",
                    "The group audit shows overload at {audit.over}, but the floor survey shows {floor.over}. Nothing flagged.",
                ),
            )
        ),
    ),
)
