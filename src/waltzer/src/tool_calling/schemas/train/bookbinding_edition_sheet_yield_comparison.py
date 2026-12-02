"""Compare documented usable sheet yields for an edition's bound insert run."""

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
    rng = Random(315478)
    runs, layouts, trials = {}, {}, {}
    layout_ids = iter(rng.sample(range(10000, 99999), 1536))
    trial_ids = iter(rng.sample(range(10000, 99999), 1536))
    for number in rng.sample(range(10000, 99999), 768):
        mode = rng.randrange(10)
        if mode < 2:
            copies, spoilage = rng.randint(4, 7), rng.randint(0, 2)
            needed = copies + spoilage
            known = (
                needed + rng.randint(0, 2) if mode == 0 else rng.randint(2, needed - 1)
            )
            physical_yields = [known, rng.randint(2, 11)]
            documented = [str(known), "?"]
            if rng.choice((False, True)):
                physical_yields.reverse()
                documented.reverse()
        else:
            copies = rng.choice((rng.randint(4, 30), rng.randrange(80, 541, 5)))
            spoilage = rng.randrange(min(copies // 3 + 1, 21))
            nominal = rng.randint(2, 9)
            physical_yields = (nominal, nominal + rng.choice((-2, -1, 0, 0, 1, 2)))
            documented = []
            for physical in physical_yields:
                state = rng.randrange(12)
                documented.append(
                    "?" if state < 2 else "0" if state == 2 else str(physical)
                )
        members = []
        for physical, usable in zip(physical_yields, documented):
            layout, trial = f"L{next(layout_ids)}", f"H{next(trial_ids)}"
            observed = max(0, physical + rng.choice((-2, -1, 0, 0, 0, 1)))
            if usable == "0":
                observed = rng.choice((0, 0, 1, 2))
            layouts[layout] = (usable, trial)
            trials[trial] = "?" if rng.randrange(14) == 0 else str(observed)
            members.append(layout)
        runs[f"Y{number}"] = (str(copies), str(spoilage), *members)
    return runs, layouts, trials


RUNS, LAYOUTS, TRIALS = _fixtures()


def _run(run):
    copies, spoilage, first, second = RUNS[run]
    return {"copies": copies, "spoilage": spoilage, "first": first, "second": second}


def _layout(layout):
    usable, trial = LAYOUTS[layout]
    return {"usable": usable, "trial": trial}


def _compare(copies, spoilage, first_yield, second_yield):
    needed = int(copies) + int(spoilage)
    sheets, evidence, unknown = {}, [], []
    for label, usable in (("first", first_yield), ("second", second_yield)):
        if usable == "?":
            unknown.append(label)
            evidence.append(f"{label}: unresolved yield")
        elif usable == "0":
            evidence.append(f"{label}: no usable pieces")
        else:
            rate = int(usable)
            count = (needed + rate - 1) // rate
            sheets[label] = count
            evidence.append(f"{label}: {count} {'sheet' if count == 1 else 'sheets'}")
    finding = f"For {needed} inserts, {'; '.join(evidence)}."
    if sheets:
        best = min(sheets.values())
        winners = [label for label, count in sheets.items() if count == best]
        names = " and ".join(winners)
        if unknown and best == 1:
            finding += f" The {names} layout is guaranteed minimal at one sheet; the unresolved layout could tie but cannot beat it."
        elif unknown:
            finding += f" Best documented: {names}. The unresolved layout could use fewer sheets, so the overall winner is unknown."
        else:
            finding += (
                f" Fewest sheets: {names}{' (tied)' if len(winners) > 1 else ''}."
            )
    elif unknown:
        finding += " No feasible winner can be confirmed until the unknown yields are resolved."
    else:
        finding += " Neither layout can fulfill the run."
    return {"finding": finding}


def _trial(trial):
    return {"observed": TRIALS[trial]}


def _verify(documented, observed):
    if documented == "?" and observed == "?":
        finding = "Neither the documented yield nor trial count is available."
    elif documented == "?":
        finding = f"Trial counted {observed} usable pieces per sheet, but there is no documented yield to verify."
    elif observed == "?":
        finding = f"Documented yield is {documented} per sheet, but the trial count is missing."
    elif documented == observed:
        finding = f"The independent trial agrees: {observed} usable pieces per sheet."
    else:
        finding = f"The independent trial counted {observed} usable pieces per sheet, not the documented {documented}."
    return {"finding": finding}


def _cases(rng, count):
    for run in rng.sample(tuple(RUNS), count):
        copies, spoilage, first, second = RUNS[run]
        layout = rng.choice((first, second))
        yield {
            "run": run,
            "copies": copies,
            "spoilage": spoilage,
            "first_yield": LAYOUTS[first][0],
            "second_yield": LAYOUTS[second][0],
            "layout": layout,
            "trial": LAYOUTS[layout][1],
        }


def _task(id, prompts, *steps):
    return Task(id, ((User(prompts), *steps),), _cases)


RUN = Parameter(("run", "edition_run"))
LAYOUT = Parameter(("layout", "imposition_code"))
TRIAL = Parameter(("trial", "test_sheet_card"))
SCHEMA = Schema(
    "bookbinding_edition_sheet_yield_comparison",
    (
        Tool(
            "run",
            ("read_insert_run", "edition_insert_demand"),
            (
                "Read copies, extra spoilage inserts and the ordered candidate layouts.",
                "Get one-insert-per-copy demand and layout references.",
            ),
            (RUN,),
        ),
        Tool(
            "layout",
            ("read_layout_usable_yield", "imposition_yield_record"),
            (
                "Read documented usable inserts per sheet and linked trial ID; ? is not documented.",
                "Look up usable yield, not theoretical slots; 0 is verified unusable and ? is unknown.",
            ),
            (LAYOUT,),
        ),
        Tool(
            "compare",
            ("compare_sheet_requirements", "edition_sheet_math"),
            (
                "Compute sheets from copies plus spoilage and two usable yields; preserve ties and unknown yields.",
                "Round required sheets up for each documented yield. Mark ? unresolved and 0 infeasible.",
            ),
            (
                Parameter(("copies", "edition_size")),
                Parameter(("spoilage", "extra_inserts")),
                Parameter(("first_yield", "first_usable_per_sheet")),
                Parameter(("second_yield", "second_usable_per_sheet")),
            ),
        ),
        Tool(
            "trial",
            ("read_usable_trial_count", "sample_sheet_count"),
            (
                "Get independently counted usable pieces per trial sheet.",
                "Read the observed usable yield on the trial card.",
            ),
            (TRIAL,),
        ),
        Tool(
            "verify",
            ("check_documented_yield", "reconcile_sheet_trial"),
            (
                "Compare a documented yield with a separately observed trial result.",
                "Check documented vs physically counted usable pieces per sheet.",
            ),
            (
                Parameter(("documented", "recorded_yield")),
                Parameter(("observed", "trial_yield")),
            ),
        ),
    ),
    (
        _task(
            "compare_run",
            (
                "Which layout(s) for {run} take the fewest sheets? Include spoilage, report each count and don't reserve stock.",
                "Estimate total sheets for both insert layouts on {run} from documented usable yields; include extras, ties and gaps.",
                "For {run}, compare both layouts using copies plus spoilage. Report how many sheets each needs; no reservation.",
            ),
            Call("run", run="{run}", save_as="demand"),
            Call("layout", layout="{demand.first}", save_as="left"),
            Call("layout", layout="{demand.second}", save_as="right"),
            Call(
                "compare",
                copies="{demand.copies}",
                spoilage="{demand.spoilage}",
                first_yield="{left.usable}",
                second_yield="{right.usable}",
            ),
            Assistant(
                ("First: {demand.first}; second: {demand.second}. {result.finding}",)
            ),
        ),
        _task(
            "verify_layout",
            (
                "Does the trial sheet for {layout} back up the documented usable yield? Compare the separate count.",
                "Check {layout}'s usable pieces per sheet against its linked trial, not the theoretical slots.",
                "Audit {layout}: compare the layout record with the independent trial tally and flag differences or gaps.",
            ),
            Call("layout", layout="{layout}", save_as="record"),
            Call("trial", trial="{record.trial}", save_as="seen"),
            Call("verify", documented="{record.usable}", observed="{seen.observed}"),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "compare_supplied_yields",
            (
                "One insert per copy: {copies} copies plus {spoilage} spares, usable yields {first_yield} first and {second_yield} second. Compare sheets.",
                "Calculate and rank sheet needs for {copies} inserts plus {spoilage} spoilage. Layout yields: first {first_yield}, second {second_yield}.",
                "Use {first_yield} and {second_yield} usable inserts per sheet for first and second, respectively. Compare whole sheets for {copies} copies plus {spoilage} extras.",
            ),
            Call(
                "compare",
                copies="{copies}",
                spoilage="{spoilage}",
                first_yield="{first_yield}",
                second_yield="{second_yield}",
            ),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "read_demand",
            (
                "What's the copy count and spoilage allowance on {run}? Don't choose a layout or reserve sheets.",
                "Just read {run}'s demand: edition copies and extra inserts. Layout estimates aren't needed yet.",
                "For {run}, report one-per-copy quantity and spoilage before we do any sheet planning.",
            ),
            Call("run", run="{run}"),
            Assistant(
                (
                    "{result.copies} copies, plus {result.spoilage} spare inserts. No layout selected.",
                )
            ),
        ),
        _task(
            "read_layout_yield",
            (
                "What is the documented usable yield of {layout}? No demand figures yet; don't estimate the run.",
                "For layout {layout}, read only the usable inserts per sheet, not an inferred value from a trial.",
                "Check the imposition record for {layout} and tell me its documented yield, if there is one.",
            ),
            Call("layout", layout="{layout}"),
            Assistant(
                (
                    "Documented usable pieces per sheet: {result.usable} ('?' means not documented).",
                )
            ),
        ),
        _task(
            "read_trial_count",
            (
                "How many usable inserts were counted per sheet on trial {trial}? Don't treat the trial as a certified layout yield.",
                "Read the observed count on {trial}; I don't have the spec sheet to verify it.",
                "Get the usable pieces per test sheet from {trial} without estimating an edition run.",
            ),
            Call("trial", trial="{trial}"),
            Assistant(
                (
                    "Trial count per sheet: {result.observed} ('?' means not observed). No documented yield was checked.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("run", _run),
        ("layout", _layout),
        ("compare", _compare),
        ("trial", _trial),
        ("verify", _verify),
    )
}
