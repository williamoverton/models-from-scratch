"""Resolve fictional token symbols under an area- and date-scoped timed cutover."""

from datetime import date, timedelta
from functools import partial
from itertools import product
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


COLORS = ("teal", "amber", "violet")
SYMBOLS = ("reed", "moon", "knot", "fan", "star", "leaf", "ring")
AREAS = ("Porch", "Loft", "Atrium", "Studio")


def _fixtures():
    rng = Random(19283)
    factors = (
        list(
            product(
                ("before", "boundary", "after"),
                ("same", "other_day", "other_area"),
                (False, True),
                (False, True),
            )
        )
        * 50
    )
    rng.shuffle(factors)
    numbers = iter(rng.sample(range(10000, 100000), 6 * len(factors)))
    issues, schedules, legends, swatches, posters = {}, {}, {}, {}, {}
    pools = {name: [] for name in ("before", "boundary", "after", "out_of_scope")}
    for timing, scope, mark_differs, stale_swatch in factors:
        issue, schedule, early, late, swatch, poster = (
            f"{p}{next(numbers)}" for p in "ISLLWP"
        )
        day = date(2031, 5, 1) + timedelta(days=rng.randrange(60))
        issue_day = (
            day + timedelta(days=rng.choice((-1, 1))) if scope == "other_day" else day
        )
        area = rng.choice(AREAS)
        scoped_area = (
            rng.choice([name for name in AREAS if name != area])
            if scope == "other_area"
            else area
        )
        switch = rng.randrange(10 * 60, 16 * 60)
        offset = rng.randint(1, 32)
        minute = switch + {"before": -offset, "boundary": 0, "after": offset}[timing]
        time = f"{minute // 60:02}:{minute % 60:02}"
        cutoff = f"{switch // 60:02}:{switch % 60:02}"
        color = rng.choice(COLORS)
        legends[early] = dict(zip(COLORS, rng.sample(SYMBOLS, len(COLORS))))
        legends[late] = dict(zip(COLORS, rng.sample(SYMBOLS, len(COLORS))))
        revision = early if minute < switch else late
        expected = legends[revision][color]
        symbol = (
            rng.choice([mark for mark in SYMBOLS if mark != expected])
            if mark_differs
            else expected
        )
        issues[issue] = {
            "area": area,
            "day": str(issue_day),
            "time": time,
            "color": color,
            "schedule": schedule,
            "swatch": swatch,
        }
        schedules[schedule] = {
            "area": scoped_area,
            "day": str(day),
            "switch": cutoff,
            "before": early,
            "from": late,
        }
        swatches[swatch] = {
            "area": area,
            "day": str(issue_day - timedelta(days=1) if stale_swatch else issue_day),
            "color": color,
            "symbol": symbol,
        }
        posters[poster] = {
            "area": area,
            "posted_day": str(day + timedelta(days=rng.randint(1, 6))),
            "legend": late,
        }
        branch = timing if scope == "same" else "out_of_scope"
        pools[branch].append((issue, schedule, revision, swatch, poster))
    return issues, schedules, legends, swatches, posters, pools


ISSUES, SCHEDULES, LEGENDS, SWATCHES, POSTERS, POOLS = _fixtures()
REFERENCES = tuple(refs for pool in POOLS.values() for refs in pool)


def _issue(issue):
    return ISSUES[issue]


def _schedule(schedule):
    return SCHEDULES[schedule]


def _legend(revision, color):
    return {"symbol": LEGENDS[revision][color]}


def _swatch(swatch):
    return SWATCHES[swatch]


def _poster(poster):
    return POSTERS[poster]


def _finding(issue, schedule, revision, swatch):
    if (issue["area"], issue["day"]) != (schedule["area"], schedule["day"]):
        return (
            f"The issue is {issue['area']} on {issue['day']}, but the schedule is {schedule['area']} on "
            f"{schedule['day']}. No applicable revision verified."
        )
    expected = _legend(revision, issue["color"])["symbol"]
    stamp, switch = issue["time"], schedule["switch"]
    relation = (
        "before" if stamp < switch else "exactly at" if stamp == switch else "after"
    )
    timing = f"At {stamp}, {relation} the {switch} switch, {revision} maps {issue['color']} to {expected}."
    if (swatch["area"], swatch["day"], swatch["color"]) != (
        issue["area"],
        issue["day"],
        issue["color"],
    ):
        return f"{timing} The swatch is from {swatch['day']}, not the issue day; it doesn't verify the token."
    if swatch["symbol"] != expected:
        return f"{timing} The independent swatch shows {swatch['symbol']}, so the token doesn't match."
    return f"{timing} The independent swatch agrees."


def _cases(rng, count, *, branch=None):
    for issue, schedule, revision, swatch, poster in rng.sample(
        POOLS[branch] if branch else REFERENCES, count
    ):
        issued = _issue(issue)
        yield dict(
            issue=issue,
            schedule=schedule,
            revision=revision,
            swatch=swatch,
            poster=poster,
            color=issued["color"],
            finding=_finding(issued, _schedule(schedule), revision, _swatch(swatch)),
        )


VERIFY = User(
    (
        "Verify the symbol on pretend token issue {issue}: use its exact issue time under the applicable cutover, then compare its archived swatch.",
        "Does {issue} match the legend that applied when issued? Check area and date, then compare with the physical swatch if in scope.",
        "Audit {issue} against the issue-time color legend and independent swatch. Use the new legend exactly at the switch; don't change anything.",
    )
)


def _audit(branch):
    steps = (
        VERIFY,
        Call("issue", issue="{issue}", save_as="issued"),
        Call("schedule", schedule="{issued.schedule}", save_as="cutover"),
    )
    if branch != "out_of_scope":
        revision = "{cutover.before}" if branch == "before" else "{cutover.from}"
        steps += (
            Call(
                "legend", revision=revision, color="{issued.color}", save_as="expected"
            ),
            Call("swatch", swatch="{issued.swatch}"),
        )
    return Task(
        branch, ((*steps, Assistant(("{finding}",))),), partial(_cases, branch=branch)
    )


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


ISSUE = Parameter(("issue", "issue_ref"))
SCHEDULE = Parameter(("schedule", "switch_notice"))
REVISION = Parameter(("revision", "legend_key"))
COLOR = Parameter(("color", "token_color"))
SWATCH = Parameter(("swatch", "swatch_ref"))
POSTER = Parameter(("poster", "posting_ref"))

SCHEMA = Schema(
    id="art_day_token_color_legend_revision_cutover",
    tools=(
        Tool(
            "issue",
            ("token_issue_archive", "read_issue_entry"),
            (
                "Read issue area, local time, color and evidence refs.",
                "Get exact issuance details and linked records.",
            ),
            (ISSUE,),
        ),
        Tool(
            "schedule",
            ("legend_cutover_notice", "read_revision_switch"),
            (
                "Read a scoped switch; 'from' applies starting at that time.",
                "Get the date, area and old/new keys at the inclusive switch time.",
            ),
            (SCHEDULE,),
        ),
        Tool(
            "legend",
            ("legend_color_symbol", "map_color_at_revision"),
            (
                "Read one color's symbol at an exact revision.",
                "Look up the printed mark for a color and legend key.",
            ),
            (REVISION, COLOR),
        ),
        Tool(
            "swatch",
            ("read_archived_swatch", "observed_token_mark"),
            (
                "Read an independent physical swatch observation.",
                "Get the recorded color, mark and scope of a physical swatch.",
            ),
            (SWATCH,),
        ),
        Tool(
            "poster",
            ("current_legend_posting", "read_displayed_legend"),
            (
                "Read the public poster's displayed revision, not issue history.",
                "Get the posted legend key and its publication date.",
            ),
            (POSTER,),
        ),
    ),
    tasks=(
        _audit("before"),
        _audit("boundary"),
        _audit("after"),
        _audit("out_of_scope"),
        _task(
            "issuance_only",
            (
                "When and where was {issue} issued, and what color was logged? Don't interpret the symbol yet.",
                "Read the issue entry for {issue}; I need its exact local timestamp and color.",
                "Give me the issuance metadata for {issue}, not the current poster.",
            ),
            Call("issue", issue="{issue}"),
            Assistant(
                (
                    "{issue}: {result.color}, issued {result.day} at {result.time} local time in {result.area}.",
                )
            ),
        ),
        _task(
            "schedule_only",
            (
                "What's the exact local switch time on {schedule}, and when does each revision apply?",
                "Read switch notice {schedule}; give its scope and the two legend keys.",
                "What date, area and cutoff are printed on {schedule}? No individual issue lookup.",
            ),
            Call("schedule", schedule="{schedule}"),
            Assistant(
                (
                    "{result.area} on {result.day}: {result.before} before {result.switch}, {result.from} from that minute on.",
                )
            ),
        ),
        _task(
            "symbol_only",
            (
                "What does revision {revision} print for {color}? Don't choose a revision for me.",
                "Look up the {color} mapping in {revision}; no issue or schedule check.",
                "I know the legend is {revision}. Which mark corresponds to {color} there?",
            ),
            Call("legend", revision="{revision}", color="{color}"),
            Assistant(("{revision} maps {color} to {result.symbol}.",)),
        ),
        _task(
            "swatch_only",
            (
                "What mark was actually seen on {swatch}? Don't read the printed legend.",
                "Pull the physical swatch observation {swatch}, including date and area.",
                "Give me the recorded color and symbol on sample {swatch}; don't judge whether it's right.",
            ),
            Call("swatch", swatch="{swatch}"),
            Assistant(
                (
                    "{result.area} on {result.day}: the swatch shows a {result.color} token marked {result.symbol}.",
                )
            ),
        ),
        _task(
            "poster_not_authority",
            (
                "I only have poster {poster}. Can you use it to verify an older token? Read it, but I don't have the issue entry.",
                "Check what's displayed on {poster}. Someone suggested relabeling old tokens, but we have no issuance details or signoff.",
                "Pull the revision on poster {poster}; I don't know when the original token was issued. Can we tell what it should show?",
            ),
            Call("poster", poster="{poster}"),
            Assistant(
                (
                    "{result.area} posted {result.legend} on {result.posted_day}. That can't verify an older issue without its original time and scope. No changes made.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "issue": (direct_case, _issue),
    "schedule": (direct_case, _schedule),
    "legend": (direct_case, _legend),
    "swatch": (direct_case, _swatch),
    "poster": (direct_case, _poster),
}
