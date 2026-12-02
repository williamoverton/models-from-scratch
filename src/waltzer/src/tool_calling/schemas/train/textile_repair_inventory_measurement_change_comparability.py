"""Compare archival textile measurements only across equivalent reading scopes."""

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

PATHS = ("upper edge", "lower edge", "center line", "outer border")
DIMENSIONS = ("straight span", "traced length", "edge-to-edge width")
UNITS = ("cm", "mm", "in")
FIELDS = ("path", "dimension", "unit")


def _fixtures():
    rng = Random(42074)
    ids = iter(rng.sample(range(10000, 99999), 4500))
    objects, baselines, rechecks, comparisons = {}, {}, {}, {}
    pools = {True: [], False: []}
    for matches in pools:
        for _ in range(280):
            item, before, after, check = (
                f"{kind}-{next(ids)}" for kind in ("M", "B", "N", "C")
            )
            choices = (PATHS, DIMENSIONS, UNITS)
            scope = tuple(rng.choice(options) for options in choices)
            later_scope = list(scope)
            if not matches:
                for field in rng.sample(range(3), rng.choice((1, 1, 1, 2, 3))):
                    later_scope[field] = rng.choice(
                        [option for option in choices[field] if option != scope[field]]
                    )
            prior = rng.randint(20, 88)
            later = prior + rng.choice((-7, -4, -2, 0, 1, 3, 6, 9))
            objects[item] = (before, after, check)
            baselines[before] = (item, prior, *scope)
            rechecks[after] = (item, later, *later_scope)
            comparisons[check] = (before, after)
            pools[matches].append(item)
    return objects, baselines, rechecks, comparisons, pools


OBJECTS, BASELINES, RECHECKS, COMPARISONS, POOLS = _fixtures()


def _reading(record, ref):
    _, value, path, dimension, unit = record[ref]
    return {"reading": f"{value} {unit}, {dimension} at {path}"}


def _baseline(before):
    return _reading(BASELINES, before)


def _recheck(after):
    return _reading(RECHECKS, after)


def _find(item):
    before, after, _ = OBJECTS[item]
    return {"before": before, "after": after}


def _compare(before, after):
    earlier_item, earlier_value, *earlier_scope = BASELINES[before]
    later_item, later_value, *later_scope = RECHECKS[after]
    if earlier_item != later_item:
        return {"reason": "different objects"}
    differences = [
        field for field, a, b in zip(FIELDS, earlier_scope, later_scope) if a != b
    ]
    if differences:
        return {
            "reason": " / ".join(differences) + " differ",
            "before": _baseline(before)["reading"],
            "after": _recheck(after)["reading"],
        }
    delta = later_value - earlier_value
    return {
        "change": f"{delta:+d} {earlier_scope[2]}"
        if delta
        else f"0 {earlier_scope[2]}",
        "check": OBJECTS[earlier_item][2],
    }


def _log(check, change):
    allowed = _compare(*COMPARISONS[check]).get("change")
    return {"receipt": "change recorded" if allowed == change else "no change logged"}


def _cases(rng, count, *, matches=None):
    items = POOLS[True] + POOLS[False] if matches is None else POOLS[matches]
    for item in rng.sample(items, count):
        before, after, _ = OBJECTS[item]
        yield {"item": item, "before_ref": before, "after_ref": after}


FILE = User(
    (
        "Compare the archived readings for {item} and log latest minus baseline only if path, dimension and unit match. Otherwise keep both readings separate.",
        "For {item}, file a measurement change only if the old and new records measure the same path and dimension in the same unit. If not, show the readings separately.",
        "Enter a change for {item} only for like-for-like readings. Keep the observations separate if the path, dimension or unit differs.",
    )
)
COMPARE = User(
    (
        "Compare baseline {before_ref} and recheck {after_ref} only if path, dimension and recorded unit match. Otherwise show both readings. Don't file anything.",
        "Give latest {after_ref} minus baseline {before_ref} only for the same path and dimension in the same unit. Show them separately otherwise. Read only.",
        "For baseline {before_ref} and recheck {after_ref}, is a change supported without converting units? The path and dimension must match too. No inventory update.",
    )
)
SEPARATE = (
    "No comparable change: {comparison.reason}. Earlier: {comparison.before}; later: {comparison.after}.",
)


def _file_task(matches):
    if matches:
        end = (
            Call("log", check="{comparison.check}", change="{comparison.change}"),
            Assistant(
                ("{result.receipt}: {comparison.change} (latest minus baseline).",)
            ),
        )
    else:
        end = (
            Assistant(
                (
                    *SEPARATE,
                    "I didn't log a change. The {comparison.reason}. Earlier: {comparison.before}; later: {comparison.after}.",
                )
            ),
        )
    return Task(
        f"file_{'matching' if matches else 'separate'}",
        (
            (
                FILE,
                Call("find", item="{item}", save_as="refs"),
                Call(
                    "compare",
                    before="{refs.before}",
                    after="{refs.after}",
                    save_as="comparison",
                ),
                *end,
            ),
        ),
        partial(_cases, matches=matches),
    )


def _compare_task(matches):
    answer = (
        ("Supported change (latest minus baseline): {comparison.change}.",)
        if matches
        else SEPARATE
    )
    return Task(
        f"compare_{'matching' if matches else 'separate'}",
        (
            (
                COMPARE,
                Call(
                    "compare",
                    before="{before_ref}",
                    after="{after_ref}",
                    save_as="comparison",
                ),
                Assistant(answer),
            ),
        ),
        partial(_cases, matches=matches),
    )


BEFORE = Parameter(("before", "baseline_ref"))
AFTER = Parameter(("after", "recheck_ref"))
SCHEMA = Schema(
    id="textile_repair_inventory_measurement_change_comparability",
    offer_all_tools=True,
    tools=(
        Tool(
            "find",
            ("measurement_links", "find_reading_refs"),
            (
                "Find the baseline and recheck references for an item.",
                "Resolve the two archived measurement IDs.",
            ),
            (Parameter(("item", "accession")),),
        ),
        Tool(
            "baseline",
            ("read_baseline", "original_measurement"),
            (
                "Retrieve the original reading and its measurement scope.",
                "Read a baseline entry without comparing it.",
            ),
            (BEFORE,),
        ),
        Tool(
            "recheck",
            ("read_recheck", "later_measurement"),
            (
                "Retrieve the later reading and its measurement scope.",
                "Read the later entry without calculating change.",
            ),
            (AFTER,),
        ),
        Tool(
            "compare",
            ("compare_reading_scopes", "supported_change"),
            (
                "Subtract like-for-like readings; retain separate values when scopes differ.",
                "Check path, dimension and unit before comparing two readings.",
            ),
            (BEFORE, AFTER),
        ),
        Tool(
            "log",
            ("log_checked_change", "file_measurement_delta"),
            (
                "File a verified change using its comparison reference.",
                "Record a delta only from a matching comparison.",
            ),
            (
                Parameter(("check", "comparison_ref")),
                Parameter(("change", "signed_delta")),
            ),
        ),
    ),
    tasks=(
        _file_task(True),
        _file_task(False),
        _compare_task(True),
        _compare_task(False),
        Task(
            "read_earlier",
            (
                (
                    User(
                        (
                            "Read baseline card {before_ref}; include its original scope and unit but don't compare it.",
                            "What exactly was measured on baseline {before_ref}? I only need the original reading.",
                            "Quote the stored baseline for {before_ref}, with the path and dimension still attached.",
                        )
                    ),
                    Call("baseline", before="{before_ref}"),
                    Assistant(("Baseline: {result.reading}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_later",
            (
                (
                    User(
                        (
                            "Read the later card {after_ref} only, including what and where it measured.",
                            "What did recheck {after_ref} actually record? Don't compare with the baseline.",
                            "Give the recheck reading from {after_ref} with its scope and unit, not a change figure.",
                        )
                    ),
                    Call("recheck", after="{after_ref}"),
                    Assistant(("Recheck: {result.reading}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "find": (direct_case, _find),
    "baseline": (direct_case, _baseline),
    "recheck": (direct_case, _recheck),
    "compare": (direct_case, _compare),
    "log": (direct_case, _log),
}
