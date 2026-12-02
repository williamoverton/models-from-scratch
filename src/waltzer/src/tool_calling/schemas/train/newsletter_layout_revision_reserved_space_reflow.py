"""Subtract the current allocation and an independent hold from released space."""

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


def _records(layout):
    rng = Random(f"revision bands:{layout}")
    left = rng.randint(2, 10)
    right = left + rng.randint(23, 33)
    revised_left = left + rng.randint(-2, 4)
    design_end = right - rng.randint(6, 12)
    marked_end = design_end + rng.choice((-1, 0, 0, 1))
    proof_error = rng.choice((0, 0, 0, 1, 2, 4))
    survey_end = design_end + rng.choice((-2, -1, 0, 0, 0, 1, 2))
    survey_error = rng.choice((0, 0, 1, 2))
    protected = rng.choice(
        (
            (left - 2, right + 2),
            (right - 8, right + 3),
            (left + 5, left + 9),
            (right + 1, right + 5),
            None,
        )
    )
    return (
        (left, right),
        (revised_left, marked_end - proof_error, marked_end + proof_error),
        protected,
        (revised_left, survey_end - survey_error, survey_end + survey_error),
    )


def _encode(values):
    return ":".join(map(str, values))


def revision(layout):
    old, new, _, _ = _records(layout)
    return {"old": _encode(old), "new": _encode(new)}


def reservation(layout):
    _, _, protected, _ = _records(layout)
    return {"hold": _encode(protected) if protected else "unconfirmed"}


def _range(endpoints):
    lo, hi = sorted(endpoints)
    return str(lo) if lo == hi else f"{lo}–{hi}"


def _areas(old, new, hold):
    prior = set(range(*old))
    start, low, high = new
    protected = set(range(*hold))
    gross = [prior.difference(range(start, end)) for end in (high, low)]
    return tuple(map(len, gross)), tuple(len(cells - protected) for cells in gross)


def eligible(old, new, hold):
    if hold == "unconfirmed":
        return {"status": "hold not established"}
    gross, free = _areas(
        *(tuple(map(int, value.split(":"))) for value in (old, new, hold))
    )
    return {"released": _range(gross), "eligible": _range(free)}


def survey(layout):
    old, _, hold, measured = _records(layout)
    if hold is None:
        return {"observed_new": _encode(measured), "status": "hold not established"}
    _, free = _areas(old, measured, hold)
    return {"observed_new": _encode(measured), "eligible": _range(free)}


def _branch(layout):
    old, new, hold, measured = _records(layout)
    if hold is None:
        return "unknown", "unknown"
    _, free = _areas(old, new, hold)
    if free[0] != free[1]:
        status = "bounded"
    else:
        status = "exact"
    _, observed = _areas(old, measured, hold)
    return status, "agree" if observed == free else "disagree"


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            layout = f"R{rng.randrange(10000, 100000)}"
            outcomes = _branch(layout)
            if (
                branch is None
                or branch in outcomes
                or (branch == "known" and outcomes[0] != "unknown")
            ):
                yield {"layout": layout, **revision(layout), **reservation(layout)}
                break


LAYOUT = Parameter(("layout", "revision_ref"))
OLD = Parameter(("old", "original_band"))
NEW = Parameter(("new", "revised_band"))
HOLD = Parameter(("hold", "protected_band"))
REVISION = Call("revision", layout="{layout}", save_as="bands")
RESERVATION = Call("reservation", layout="{layout}", save_as="reservation")
ELIGIBLE = Call(
    "eligible",
    old="{bands.old}",
    new="{bands.new}",
    hold="{reservation.hold}",
    save_as="calculation",
)
SURVEY = Call("survey", layout="{layout}", save_as="survey")
REVIEW = User(
    (
        "For {layout}, compare the old and revised allocation, exclude any protected space, and report eligible freed area. Don't move anything.",
        "How much space actually opens up in {layout} after the protected block is respected? Report the range without reflowing articles.",
        "Review {layout}'s allocation revision and separate hold. Tell me what area is eligible to reuse; don't relocate articles.",
    )
)
VERIFY = User(
    (
        "For {layout}, estimate reusable space after the hold and check the range against the independent overlay measurement. Leave articles in place.",
        "Compare how much {layout} releases after the hold using the change log and the compositor's measured edge. No reflow.",
        "Cross-check {layout}'s eligible freed area against the measured overlay, excluding the separate hold. Report only.",
    )
)
SUMMARY = "Released: {calculation.released}; eligible after the hold: {calculation.eligible} cells. "


def review(name, state, answer):
    return Task(
        name,
        ((REVIEW, REVISION, RESERVATION, ELIGIBLE, Assistant((SUMMARY + answer,))),),
        partial(cases, branch=state),
    )


def verify(name, state, answer):
    return Task(
        name,
        (
            (
                VERIFY,
                REVISION,
                RESERVATION,
                ELIGIBLE,
                SURVEY,
                Assistant(
                    (SUMMARY + "Overlay: {survey.eligible} eligible cells. " + answer,)
                ),
            ),
        ),
        partial(cases, branch=state),
    )


SCHEMA = Schema(
    "newsletter_layout_revision_reserved_space_reflow",
    (
        Tool(
            "revision",
            ("allocation_revision_bands", "read_revised_strip"),
            (
                "Read old start:end and new start:lowEnd:highEnd, end exclusive.",
                "Get the original allocation and revised edge bounds in strip cells.",
            ),
            (LAYOUT,),
        ),
        Tool(
            "reservation",
            ("protected_space_register", "read_reflow_hold"),
            (
                "Read the separately reserved start:end band, end exclusive.",
                "Get the protected cells; an unconfirmed hold is not empty.",
            ),
            (LAYOUT,),
        ),
        Tool(
            "eligible",
            ("eligible_band_area", "subtract_retained_and_held"),
            (
                "Compute released and reusable cells from old start:end, new start:lowEnd:highEnd, hold start:end.",
                "Subtract revised allocation and protected cells from the old band; use exclusive ends.",
            ),
            (OLD, NEW, HOLD),
        ),
        Tool(
            "survey",
            ("survey_reflow_overlay", "measure_eligible_proof"),
            (
                "Estimate reusable area from independent overlay edge readings and the hold.",
                "Read the compositor's measured revised band and resulting reusable area.",
            ),
            (LAYOUT,),
        ),
        # The proof ledger is a separate read of pre-revision material, not a move operation.
        Tool(
            "before",
            ("original_allocation_area", "read_baseline_space"),
            (
                "Read allocated cell count before any revision.",
                "Get the baseline footprint, without comparing changes.",
            ),
            (LAYOUT,),
        ),
    ),
    (
        Task(
            "revision_only",
            (
                (
                    User(
                        (
                            "Read the old allocation and revised edge range for {layout}.",
                            "Show {layout}'s before and after allocation bands, not the hold.",
                            "What start and end coordinates came with the revision to {layout}?",
                        )
                    ),
                    REVISION,
                    Assistant(
                        (
                            "Old start:end {bands.old}; new start:low end:high end {bands.new}. Ends are exclusive.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "hold_only",
            (
                (
                    User(
                        (
                            "Read the protected band for {layout}, even if still unconfirmed.",
                            "Does {layout}'s reservation register specify a hold?",
                            "Show the separate blocked band in {layout}; don't calculate freed space.",
                        )
                    ),
                    RESERVATION,
                    Assistant(
                        (
                            "The hold register says {reservation.hold} (start:end if confirmed, end exclusive).",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "original_area",
            (
                (
                    User(
                        (
                            "How many cells did {layout} allocate before revision?",
                            "Read the baseline area for {layout}, not the revised footprint.",
                            "Give me the old allocated size of {layout} only.",
                        )
                    ),
                    Call("before", layout="{layout}"),
                    Assistant(
                        ("The original allocation occupied {result.cells} cells.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "supplied_bands",
            (
                (
                    User(
                        (
                            "Compute reusable cells from old {old}, new {new}, hold {hold}; formats start:end, start:lowEnd:highEnd, start:end (ends excluded).",
                            "My strip bands (exclusive ends) are old {old}, new {new}, hold {hold}. Middle and last new entries bound the end. How much is reusable?",
                            "Find the reusable area for old {old}, revised {new}, protected {hold}. The revised triple gives start and both end bounds; all ends are exclusive.",
                        )
                    ),
                    Call("eligible", old="{old}", new="{new}", hold="{hold}"),
                    Assistant(
                        (
                            "Released: {result.released}; eligible after subtracting the hold: {result.eligible} cells.",
                        )
                    ),
                ),
            ),
            partial(cases, branch="known"),
        ),
        review(
            "exact_eligible_area",
            "exact",
            "The eligible total is exact after any hold overlap. No articles moved.",
        ),
        review(
            "uncertain_edge",
            "bounded",
            "The lower bound is guaranteed; the remainder depends on the revised edge. No articles moved.",
        ),
        Task(
            "unconfirmed_hold",
            (
                (
                    REVIEW,
                    REVISION,
                    RESERVATION,
                    Assistant(
                        (
                            "The hold is unconfirmed, so I can't report eligible area. No articles moved.",
                        )
                    ),
                ),
            ),
            partial(cases, branch="unknown"),
        ),
        verify(
            "overlay_disagrees",
            "disagree",
            "The two readings disagree. No articles moved.",
        ),
        verify(
            "overlay_agrees", "agree", "The eligible bounds match. No articles moved."
        ),
        Task(
            "overlay_unconfirmed_hold",
            (
                (
                    VERIFY,
                    REVISION,
                    RESERVATION,
                    SURVEY,
                    Assistant(
                        (
                            "The revision gives {bands.new} and the overlay gives {survey.observed_new} (start:low end:high end). "
                            "The hold is unconfirmed, so neither reading establishes reusable area. No articles moved.",
                        )
                    ),
                ),
            ),
            partial(cases, branch="unknown"),
        ),
    ),
    offer_all_tools=True,
)


def before(layout):
    (start, end), _, _, _ = _records(layout)
    return {"cells": end - start}


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("revision", revision),
        ("reservation", reservation),
        ("eligible", eligible),
        ("survey", survey),
        ("before", before),
    )
}
