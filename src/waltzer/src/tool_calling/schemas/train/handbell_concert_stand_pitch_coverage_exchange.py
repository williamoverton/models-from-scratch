"""Audit pitch coverage by bar without treating rehearsal as a stand-plan change."""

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

_PITCHES = ("C4", "D4", "E4", "F#4", "G4", "A4", "Bb4", "C5", "D5", "F5")


def _show(pitches):
    return ", ".join(sorted(pitches)) or "none"


def _bounds(window):
    first, last = map(int, window.split("-"))
    return range(first, last + 1)


def _audit(demands, roster, window):
    findings = []
    for bar in _bounds(window):
        left, right = roster[bar]
        missing = demands[bar] - (left | right)
        overlap = left & right
        if missing or overlap:
            findings.append(
                f"bar {bar}: uncovered {_show(missing)}; assigned at both stands {_show(overlap)}"
            )
    return (
        "; ".join(findings)
        or "every required pitch is covered and no pitch is assigned twice within a bar"
    )


def _records():
    rng = Random(46213)
    refs = iter(rng.sample(range(10000, 99999), 1200))
    rows = []
    for _ in range(300):
        transfer, rehearsal, chart, floor = (str(next(refs)) for _ in range(4))
        first = rng.randint(10, 80)
        offset = rng.choice((-3, -1, 0, 1, 3))
        transfer_window = f"{first}-{first + rng.randint(1, 2)}"
        rehearsal_window = f"{first + offset}-{first + offset + rng.randint(1, 2)}"
        bars = sorted(set(_bounds(transfer_window)) | set(_bounds(rehearsal_window)))
        left_name, right_name = rng.sample(("A", "B", "C", "D", "E", "F"), 2)
        demands, roster = {}, {}
        loss_rate = rng.choice((0, 0.14, 0.32))
        overlap_rate = rng.choice((0, 0.14, 0.30))
        for bar in bars:
            demands[bar] = required = set(rng.sample(_PITCHES, rng.randint(2, 4)))
            left, right = set(), set()
            for pitch in sorted(required):
                if rng.random() < loss_rate:
                    continue
                if rng.random() < overlap_rate:
                    left.add(pitch)
                    right.add(pitch)
                else:
                    rng.choice((left, right)).add(pitch)
            if rng.random() < 0.25:
                rng.choice((left, right)).add(
                    rng.choice(sorted(set(_PITCHES) - required))
                )
            roster[bar] = (left, right)
        # A separate floor log records a spot check at the opening bar, not the full interval.
        observed = {pitch for pitch in sorted(demands[first]) if rng.random() < 0.5}
        if rng.random() < 0.2:
            observed.add(rng.choice(_PITCHES))
        extra = observed - roster[first][1]
        absent = roster[first][1] - observed
        spot_read = (
            f"the floor log differs: absent {_show(absent)}; unlisted {_show(extra)}"
            if extra or absent
            else "the floor log matches that stand's opening assignment"
        )
        rows.append(
            dict(
                transfer=transfer,
                rehearsal=rehearsal,
                chart=chart,
                floor=floor,
                first=first,
                transfer_window=transfer_window,
                rehearsal_window=rehearsal_window,
                left_name=left_name,
                right_name=right_name,
                demands=demands,
                roster=roster,
                observed=observed,
                spot_read=spot_read,
                transfer_read=_audit(demands, roster, transfer_window),
                rehearsal_read=_audit(demands, roster, rehearsal_window),
            )
        )
    return rows


_ROWS = _records()
_TRANSFERS, _REHEARSALS, _CHARTS, _FLOOR = (
    {row[key]: row for row in _ROWS}
    for key in ("transfer", "rehearsal", "chart", "floor")
)


def _cases(rng, count):
    yield from rng.sample(_ROWS, count)


def _transfer(transfer):
    row = _TRANSFERS[transfer]
    return {
        "chart": row["chart"],
        "window": row["transfer_window"],
        "from": row["left_name"],
        "to": row["right_name"],
    }


def _rehearsal(rehearsal):
    row = _REHEARSALS[rehearsal]
    return {"chart": row["chart"], "window": row["rehearsal_window"]}


def _required(chart, window):
    row = _CHARTS[chart]
    return "; ".join(f"{bar}: {_show(row['demands'][bar])}" for bar in _bounds(window))


def _assigned(chart, window):
    row = _CHARTS[chart]
    readings = []
    for bar in _bounds(window):
        left, right = row["roster"][bar]
        readings.append(
            f"{bar}: {row['left_name']} [{_show(left)}], {row['right_name']} [{_show(right)}]"
        )
    return {
        "assignments": "; ".join(readings),
        **({"spot_log": row["floor"]} if window == row["transfer_window"] else {}),
    }


def _floor(log):
    row = _FLOOR[log]
    return f"Bar {row['first']}, stand {row['right_name']}: {_show(row['observed'])}"


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


_TRANSFER = Call("transfer", transfer="{transfer}", save_as="scope")
_REQUIRED = Call(
    "required", chart="{scope.chart}", window="{scope.window}", save_as="needs"
)
_ASSIGNED = Call(
    "assigned", chart="{scope.chart}", window="{scope.window}", save_as="stands"
)
_CHART_ARGS = (
    Parameter(("chart", "chart_ref")),
    Parameter(("window", "inclusive_bars")),
)
SCHEMA = Schema(
    "handbell_concert_stand_pitch_coverage_exchange",
    (
        Tool(
            "transfer",
            ("read_stand_exchange", "lookup_transfer_window"),
            (
                "Read an exchange's chart, stands, and inclusive bars.",
                "Find the exact transfer interval and stand pair.",
            ),
            (Parameter(("transfer", "exchange_ref")),),
        ),
        Tool(
            "rehearsal",
            ("read_rehearsal_card", "lookup_practice_window"),
            (
                "Find the chart and bars on a rehearsal card.",
                "Read the rehearsal scope, independent of transfer scope.",
            ),
            (Parameter(("rehearsal", "card_ref")),),
        ),
        Tool(
            "required",
            ("read_required_pitches", "list_score_demands"),
            (
                "List required sounding pitches per bar in a chart window.",
                "Read score pitch needs, without stand assignments.",
            ),
            _CHART_ARGS,
        ),
        Tool(
            "assigned",
            ("read_stand_roster", "list_assigned_bells"),
            (
                "Read assigned pitches by stand and bar, with any spot-log link.",
                "List planned stand coverage for an inclusive chart interval.",
            ),
            _CHART_ARGS,
        ),
        Tool(
            "floor",
            ("read_floor_spot_log", "inspect_stand_tally"),
            (
                "Read an independently observed stand spot tally.",
                "Look up actual bells seen at one stand and bar.",
            ),
            (Parameter(("log", "tally_ref")),),
        ),
    ),
    (
        _task(
            "audit_exchange",
            (
                "Audit exchange {transfer} within the actual transfer bars. Which bars have missing pitches or double assignments? Don't change the plan.",
                "For transfer {transfer}, compare score needs with stand assignments bar by bar over its exact interval; report gaps and overlap only.",
                "Where is the coverage short or duplicated during {transfer}? Use the exchange window, not rehearsal, and leave the roster alone.",
            ),
            _TRANSFER,
            _REQUIRED,
            _ASSIGNED,
            Assistant(
                (
                    "Across bars {scope.window}, {transfer_read}. No assignments changed.",
                )
            ),
        ),
        _task(
            "audit_rehearsal",
            (
                "Check coverage inside rehearsal card {rehearsal}, not the swap window. Any missing or doubled pitches by bar?",
                "Use the bars in rehearsal {rehearsal} to compare the score with the stand roster. Read only.",
                "For practice card {rehearsal}, report gaps and overlapping stand assignments. Don't assume these are the exchange bars.",
            ),
            Call("rehearsal", rehearsal="{rehearsal}", save_as="scope"),
            _REQUIRED,
            _ASSIGNED,
            Assistant(
                (
                    "In rehearsal bars {scope.window}, {rehearsal_read}. Audit scoped to the rehearsal card.",
                )
            ),
        ),
        _task(
            "score_needs",
            (
                "What pitches are required at each bar of chart {chart}, bars {transfer_window} inclusive? Ignore the stand plan.",
                "Pull just the score's pitch needs for {chart} over {transfer_window} inclusive.",
                "List needed bell pitches by bar in chart {chart}, interval {transfer_window}. Don't report assignments.",
            ),
            Call("required", chart="{chart}", window="{transfer_window}"),
            Assistant(("Required by bar: {result}.",)),
        ),
        _task(
            "roster_only",
            (
                "Show me existing stand assignments in chart {chart}, bars {transfer_window} inclusive. Don't compare to the score yet.",
                "For {chart}, fetch the roster for inclusive bars {transfer_window}. I'm not approving changes.",
                "What does each stand have on the plan for {chart} at bars {transfer_window}? Just read it.",
            ),
            Call("assigned", chart="{chart}", window="{transfer_window}"),
            Assistant(("Current assignments by bar: {result.assignments}.",)),
        ),
        _task(
            "verify_opening_stand",
            (
                "For exchange {transfer}, verify the receiving stand at the opening bar against the linked floor tally. No edits.",
                "Does the independent spot check match the receiving stand's opening assignment for {transfer}? Leave the plan as is.",
                "Compare the planned receiving bells with what was counted on the floor at the start of {transfer}; don't extrapolate to later bars.",
            ),
            _TRANSFER,
            _ASSIGNED,
            Call("floor", log="{stands.spot_log}"),
            Assistant(
                (
                    "For stand {scope.to} at bar {first}, {spot_read}. This checks one stand at one bar.",
                )
            ),
        ),
        _task(
            "exchange_bounds",
            (
                "I haven't picked any bells to move. Read the interval and stand pair on exchange {transfer}.",
                "Where and when does exchange {transfer} apply? Look up the plan header only.",
                "Get the exact bars and stand pair for {transfer}. Don't make a reassignment.",
            ),
            _TRANSFER,
            Assistant(
                (
                    "Exchange {transfer} is from {scope.from} to {scope.to} in bars {scope.window}, inclusive. Nothing changed.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "transfer": (direct_case, _transfer),
    "rehearsal": (direct_case, _rehearsal),
    "required": (direct_case, _required),
    "assigned": (direct_case, _assigned),
    "floor": (direct_case, _floor),
}
