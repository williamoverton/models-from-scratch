"""Keep questionnaire reach, item response, and checkbox selections separate."""

from decimal import Decimal, ROUND_HALF_UP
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


def _records():
    rng = Random(7745)
    sheets = rng.sample(range(10000, 99000), 120)
    batches = rng.sample(range(10000, 99000), len(sheets))
    exports = rng.sample(range(10000, 99000), len(sheets))
    for sheet, batch, export in zip(sheets, batches, exports, strict=True):
        options = rng.choice(
            (
                ("Shade", "Seating", "Paths"),
                ("Music", "Crafts", "Games"),
                ("Evenings", "Weekends", "Mornings"),
            )
        )
        eligible = rng.randint(8, 24)
        ballots = [tuple(rng.sample(options, 2))]
        ballots.extend(
            tuple(rng.sample(options, rng.choice((1, 2, 2, 3))))
            for _ in range(eligible - rng.randint(1, 5) - 1)
        )
        counts = {
            option: sum(option in ballot for ballot in ballots) for option in options
        }
        selections = sum(map(len, ballots))
        option = rng.choice(options)
        wrong_hits = counts[option] - 1 if counts[option] else 1
        reported = rng.choice(
            (
                (counts[option], len(ballots)),
                (counts[option], selections),
                (wrong_hits, len(ballots)),
            )
        )
        yield (
            f"S{sheet}",
            (
                eligible,
                len(ballots),
                counts,
                selections,
                option,
                reported,
                f"B{batch}",
                f"E{export}",
            ),
        )


_SHEETS = dict(_records())
_BATCHES = {row[6]: sheet for sheet, row in _SHEETS.items()}


def _coverage(sheet):
    eligible, answered, *_ = _SHEETS[sheet]
    return {"eligible": eligible, "answered": answered, "missing": eligible - answered}


def _percent(number, base):
    return f"{(Decimal(100 * number) / base).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def _tally(sheet, option):
    _, answered, counts, selections, _, _, batch, _ = _SHEETS[sheet]
    return {
        "hits": counts[option],
        "people": answered,
        "picks": selections,
        "batch": batch,
        "people_pct": _percent(counts[option], answered),
        "pick_pct": _percent(counts[option], selections),
    }


def _export(sheet):
    _, _, _, _, option, (hits, base), _, ref = _SHEETS[sheet]
    return {"option": option, "hits": hits, "base": base, "ref": ref}


def _policy(sheet):
    return "No default: choose eligible people, item respondents, or all selections. Missing answers are not selections."


def _stage(batch, export):
    sheet = _BATCHES[batch]
    saved = _export(sheet)
    tally = _tally(sheet, saved["option"])
    if (export, saved["hits"], saved["base"]) != (
        saved["ref"],
        tally["hits"],
        tally["people"],
    ):
        return {"status": "not staged"}
    return {"status": "staged", "note": f"denominator-{export}"}


def _cases(rng, count, *, agrees=None):
    choices = [
        sheet
        for sheet, (_, people, counts, _, option, reported, _, _) in _SHEETS.items()
        if agrees is None or agrees == (reported == (counts[option], people))
    ]
    for _ in range(count):
        sheet = rng.choice(choices)
        yield {"sheet": sheet, "option": _SHEETS[sheet][4]}


SHEET = Parameter(("sheet", "survey_tab"))
COVERAGE = Call("coverage", sheet="{sheet}")
TALLY = Call("tally", sheet="{sheet}", option="{option}", save_as="live")
EXPORT = Call("export", sheet="{sheet}", save_as="saved")
AUDIT = User(
    (
        "Check the saved {option} percentage on {sheet} against the checkbox tally. Stage a note only if numerator and item-respondent base match.",
        "For {sheet}, reconcile the exported {option} numerator and base with the ballots. Use item respondents as the base; stage a note only on agreement.",
        "Audit {sheet}'s saved fraction for {option}. If both counts match the ballots using answered people as denominator, stage a local note; otherwise just explain.",
    )
)


def _audit(agrees):
    steps = (AUDIT, TALLY, EXPORT)
    if agrees:
        return (
            *steps,
            Call("stage", batch="{live.batch}", export="{saved.ref}"),
            Assistant(
                (
                    "Both sources give {live.hits}/{live.people} for {option} ({live.people_pct}). I staged {result.note}.",
                )
            ),
        )
    return (
        *steps,
        Assistant(
            (
                "The export has {saved.hits}/{saved.base}; the ballots give {live.hits}/{live.people} on the item-respondent base. I didn't stage a note.",
            )
        ),
    )


SIMULATIONS = {
    "coverage": (direct_case, _coverage),
    "tally": (direct_case, _tally),
    "export": (direct_case, _export),
    "policy": (direct_case, _policy),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="survey_response_denominator_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "coverage",
            ("survey_item_coverage", "response_scope"),
            (
                "Count eligible, answered, and missing people.",
                "Read item response and blank counts.",
            ),
            (SHEET,),
        ),
        Tool(
            "tally",
            ("checkbox_option_tally", "choice_fraction"),
            (
                "Compute an option's shares by people and picks.",
                "Tally one option from raw ballots.",
            ),
            (SHEET, Parameter(("option", "checkbox_label"))),
        ),
        Tool(
            "export",
            ("read_survey_export", "saved_fraction"),
            (
                "Read the saved worksheet fraction.",
                "Get the exported numerator and base.",
            ),
            (SHEET,),
        ),
        Tool(
            "policy",
            ("survey_base_rules", "denominator_guide"),
            (
                "Read allowed reporting bases and defaults.",
                "Look up denominator policy.",
            ),
            (SHEET,),
        ),
        Tool(
            "stage",
            ("stage_base_note", "draft_denominator_check"),
            (
                "Stage a local respondent-base reconciliation.",
                "Draft a note from matching ballot and export refs.",
            ),
            (
                Parameter(("batch", "ballot_ref")),
                Parameter(("export", "worksheet_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(
                "audit_match" if agrees else "audit_conflict",
                (_audit(agrees),),
                partial(_cases, agrees=agrees),
            )
            for agrees in (True, False)
        ),
        Task(
            "people_and_missing",
            (
                (
                    User(
                        (
                            "On {sheet}, count eligible people, people who answered the item, and blanks. Don't count checkmarks.",
                            "How many people on {sheet} answered or skipped the question, out of how many eligible?",
                            "Give me the item response coverage for {sheet}: eligible, answered, and missing people.",
                        )
                    ),
                    COVERAGE,
                    Assistant(
                        (
                            "{result.answered} of {result.eligible} eligible people answered; {result.missing} left it blank.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "share_of_people",
            (
                (
                    User(
                        (
                            "What percent of people who answered {sheet}'s question picked {option}? Exclude blanks.",
                            "Give me the {option} share on {sheet} with one denominator unit per respondent who answered.",
                            "For {sheet}, express {option} as a percent of item respondents, not checkmarks.",
                        )
                    ),
                    TALLY,
                    Assistant(
                        (
                            "{live.people_pct}: {live.hits} of {live.people} people who answered picked {option}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "share_of_picks",
            (
                (
                    User(
                        (
                            "What share of all checkmarks on {sheet} is {option}?",
                            "For {sheet}, divide {option} checkmarks by all checkmarks, not by people.",
                            "Give me the percent of selections on {sheet} accounted for by {option}.",
                        )
                    ),
                    TALLY,
                    Assistant(
                        (
                            "{option} accounted for {live.hits} of {live.picks} checkmarks ({live.pick_pct}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "saved_counts",
            (
                (
                    User(
                        (
                            "What fraction is already written in the export for {option} on {sheet}? Don't recompute it.",
                            "Read the saved {option} numerator and base on {sheet}; just quote the export.",
                            "Which counts did the export for {sheet} use for {option}? I only need what's in that copy.",
                        )
                    ),
                    EXPORT,
                    Assistant(
                        (
                            "The export records {saved.hits}/{saved.base} for {saved.option}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unspecified_denominator",
            (
                (
                    User(
                        (
                            "Stage a note for the {option} percentage on {sheet}; use the standard base if there is one.",
                            "Can you record the denominator for {option} on {sheet}? Check whether the worksheet has a default first.",
                            "For {sheet}, document the {option} percentage base if policy gives you a default.",
                        )
                    ),
                    Call("policy", sheet="{sheet}"),
                    Assistant(
                        (
                            "There's no default base, so I didn't stage a note. Should {option} use eligible people, item respondents, or all selections?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
