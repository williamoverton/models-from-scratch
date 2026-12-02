"""Compare the planned cue IDs with logged starts, accounting for coverage."""

from functools import cache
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


_CUES = (
    "dock",
    "jazz",
    "town",
    "rain",
    "news",
    "river",
    "vote",
    "tram",
    "song",
    "tide",
    "talk",
    "bell",
    "call",
    "arts",
)
_STATES = ("same", "gap", "swap", "prefix")


@cache
def _catalog():
    rng = Random(312982)
    sheets, starts, seals, omissions = {}, {}, {}, {}
    cohorts = {(closed, state): [] for closed in (True, False) for state in _STATES}
    keys = iter(rng.sample(range(10000, 99999), 240 * len(cohorts)))
    log_keys = iter(rng.sample(range(10000, 99999), 240 * len(cohorts)))
    spans = iter(rng.sample(range(180000, 540000), 240 * len(_STATES)))
    used_plans, used_orders = set(), set()
    examples = []
    for state in _STATES:
        while len(cohorts[False, state]) < 240:
            plan = tuple(rng.sample(_CUES, rng.randint(5, 7)))
            order = list(plan)
            if state == "gap":
                del order[rng.randrange(len(order) - 1)]
            elif state == "prefix":
                order.pop()
            elif state == "swap":
                pos = rng.randrange(len(order) - 1)
                order[pos], order[pos + 1] = order[pos + 1], order[pos]
            observed = tuple(order)
            if plan in used_plans or observed in used_orders:
                continue
            used_plans.add(plan)
            used_orders.add(observed)
            # A sealed and an unsealed log can contain exactly the same starts.
            span = next(spans)
            example_sealed = rng.choice((True, False))
            for closed in (True, False):
                sheet, run = f"C{next(keys)}", f"R{next(log_keys)}"
                sheets[sheet] = {"planned": ",".join(plan), "run": run}
                starts[run] = {"starts": ",".join(observed)}
                seals[run] = {"sealed": "yes" if closed else "no", "covered_ms": span}
                omissions[sheet] = ", ".join(cue for cue in plan if cue not in observed)
                branch = "gap" if closed and state == "prefix" else state
                cohorts[closed, branch].append(sheet)
                if closed == example_sealed:
                    examples.append(sheet)
    return sheets, starts, seals, omissions, cohorts, examples


def cue_sheet(sheet):
    return _catalog()[0][sheet]


def start_events(run):
    return _catalog()[1][run]


def log_seal(run):
    return _catalog()[2][run]


def _cases(rng, count, cohort=None):
    sheets, _, _, omissions, cohorts, examples = _catalog()
    pool = examples if cohort is None else cohorts[cohort]
    for sheet in rng.sample(pool, count):
        yield {"sheet": sheet, "run": sheets[sheet]["run"], "missing": omissions[sheet]}


_AUDIT = User(
    (
        "Compare cue sheet {sheet} with what went out. Flag skips, changed order or an uncertain tail.",
        "Did {sheet} air in the written order? Check the actual starts and whether the log is complete.",
        "Audit {sheet} against the on-air log. Separate confirmed differences from anything the log can't establish.",
    )
)
_SHEET = Call("sheet", save_as="plan", sheet="{sheet}")
_STARTS = Call("starts", save_as="events", run="{plan.run}")
_SEAL = Call("seal", save_as="coverage", run="{plan.run}")
_FINDING = {
    (True, "same"): "The sealed log follows the planned order with no skips.",
    (
        True,
        "gap",
    ): "The sealed log confirms a skip: {missing}. The remaining cues kept their planned order.",
    (
        True,
        "swap",
    ): "All planned cues aired, but the sealed log confirms a reorder: {events.starts}.",
    (
        False,
        "same",
    ): "All planned cues appear in order so far. The log isn't sealed, so activity beyond the last recorded start is unknown.",
    (
        False,
        "gap",
    ): "The recorded cues kept their relative order. Not seen yet: {missing}. The unsealed log can't confirm skips or establish the tail.",
    (
        False,
        "swap",
    ): "The captured starts already show a reorder: {events.starts}. The unsealed log leaves the tail unknown.",
    (
        False,
        "prefix",
    ): "The starts follow the planned prefix. {missing} hasn't been seen; the unsealed log leaves that tail unknown.",
}


def _audit(cohort):
    closed, state = cohort
    return Task(
        f"{'sealed' if closed else 'open'}_{state}",
        ((_AUDIT, _SHEET, _STARTS, _SEAL, Assistant((_FINDING[cohort],))),),
        lambda rng, count: _cases(rng, count, cohort),
    )


SCHEMA = Schema(
    id="radio_cue_sheet_actual_order",
    tools=(
        Tool(
            "sheet",
            ("cue_sheet", "planned_cues"),
            (
                "Read planned cue IDs and the linked run.",
                "Look up intended order from a cue sheet.",
            ),
            (Parameter(("sheet", "sheet_id")),),
        ),
        Tool(
            "starts",
            ("start_events", "logged_cue_starts"),
            (
                "Read actual cue starts in recorded sequence.",
                "List on-air starts from a run, earliest first.",
            ),
            (Parameter(("run", "run_id")),),
        ),
        Tool(
            "seal",
            ("log_seal", "run_coverage"),
            (
                "Check whether the run log is complete, with coverage in ms.",
                "Read the run's capture closure and coverage.",
            ),
            (Parameter(("run", "run_id")),),
        ),
        Tool(
            "notes",
            ("cue_annotations", "producer_notes"),
            (
                "Read editorial notes on a cue sheet.",
                "Look up producer annotations for the sheet.",
            ),
            (Parameter(("sheet", "sheet_id")),),
        ),
        Tool(
            "levels",
            ("peak_report", "run_metering"),
            (
                "Read peak meter levels for a run.",
                "Look up level readings from the transmission.",
            ),
            (Parameter(("run", "run_id")),),
        ),
    ),
    tasks=(
        *(_audit(cohort) for cohort in _FINDING),
        Task(
            "planned_only",
            (
                (
                    User(
                        (
                            "Read the planned cues for {sheet}, not what aired.",
                            "What ID order is written on cue sheet {sheet}?",
                            "Give me the schedule as written in {sheet}.",
                        )
                    ),
                    _SHEET,
                    Assistant(("Planned order: {plan.planned}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "observed_only",
            (
                (
                    User(
                        (
                            "Give me the starts actually recorded for run {run}, no comparison.",
                            "Read the observed cue order in {run}.",
                            "Which cues started on air in {run}? Just quote the log order.",
                        )
                    ),
                    Call("starts", save_as="events", run="{run}"),
                    Assistant(("Logged starts: {events.starts}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "coverage_before_edit",
            (
                (
                    User(
                        (
                            "Before I decide whether to amend run {run}, just check if the log is complete.",
                            "Is the run log for {run} sealed? Don't edit or finalize anything.",
                            "Read the coverage status of {run}; leave its records alone.",
                        )
                    ),
                    Call("seal", save_as="coverage", run="{run}"),
                    Assistant(
                        (
                            "Sealed: {coverage.sealed}. Captured coverage: {coverage.covered_ms} ms. No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "sheet": (direct_case, cue_sheet),
    "starts": (direct_case, start_events),
    "seal": (direct_case, log_seal),
}
