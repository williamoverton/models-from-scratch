"""Rank known craft totals under timestamped rubric revisions, without posting scores."""

import random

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


def _clock(minute):
    return "pending" if minute is None else f"{minute // 60:02}:{minute % 60:02}"


def _records():
    rng = random.Random(3617)
    for serial in rng.sample(range(10_000, 100_000), 320):
        docket, rubric = f"d{serial}", f"r{rng.randrange(100000, 999999)}"
        cutover = rng.randrange(540, 1020)
        old, new = rng.choice(((65, 35), (40, 60), (75, 50), (30, 55)))
        basis = rng.choice(("intake", "correction"))
        corrected, other, third = rng.sample(list("ABC"), 3)
        rows = {
            corrected: (
                cutover - rng.randint(1, 9),
                cutover + rng.randint(0, 7) if rng.randrange(5) else None,
            ),
            other: (cutover, None),
            third: (rng.choice((cutover + rng.randint(1, 9), None)), None),
        }
        scores = {entry: (rng.randint(70, 96), rng.randint(70, 96)) for entry in "ABC"}
        # The desk card is a separate transcription, not an export of this computation.
        desk_order = rng.sample(list("ABC"), 3)
        desk_pending = rng.choice(
            ((), (third,), (third,), (corrected,), tuple(sorted((corrected, third))))
        )
        desk_order = [entry for entry in desk_order if entry not in desk_pending]
        yield (
            docket,
            (
                rubric,
                cutover,
                old,
                new,
                basis,
                corrected,
                rows,
                scores,
                " > ".join(desk_order),
                ", ".join(desk_pending) or "none",
            ),
        )


_DOCKETS = dict(_records())


def _index(docket):
    return {"rubric": _DOCKETS[docket][0]}


def _weights(docket):
    rubric, cutover, old, new, basis, *_ = _DOCKETS[docket]
    return {
        "rubric": rubric,
        "from": _clock(cutover),
        "before": f"{old}/{100 - old}",
        "at_or_after": f"{new}/{100 - new}",
        "order": "form/finish %",
        "corrections_use": basis,
    }


def _correction(docket):
    _, _, _, _, basis, corrected, rows, *_ = _DOCKETS[docket]
    intake, correction = rows[corrected]
    return {
        "entry": corrected,
        "intake": _clock(intake),
        "correction": _clock(correction),
        "effective_basis": basis,
        "effective": _clock(intake if basis == "intake" else correction),
    }


def _desk(docket):
    return {"order": _DOCKETS[docket][-2], "pending": _DOCKETS[docket][-1]}


def _totals(docket, rubric):
    expected, cutover, old, new, basis, corrected, rows, scores, *_ = _DOCKETS[docket]
    if rubric != expected:
        return {"error": "rubric is not pinned to this docket"}
    totals, notes, pending = {}, [], []
    for entry in sorted(rows):
        intake, correction = rows[entry]
        effective = (
            correction if entry == corrected and basis == "correction" else intake
        )
        form, finish = scores[entry]
        if effective is None:
            pending.append(entry)
            notes.append(f"{entry} {form}/{finish}, time pending")
            continue
        weight = old if effective < cutover else new
        total = form * weight + finish * (100 - weight)
        totals[entry] = total
        notes.append(
            f"{entry} {form}/{finish} at {_clock(effective)}, {weight}% form = {total // 100}.{total % 100:02}"
        )
    order = " > ".join(
        " = ".join(entry for entry, value in totals.items() if value == total)
        for total in sorted(set(totals.values()), reverse=True)
    )
    return {
        "scores": "; ".join(notes),
        "order": order,
        "pending": ", ".join(pending) or "none",
        "cutover": _clock(cutover),
        "corrections_use": basis,
    }


def _cases(rng, count):
    for docket in rng.sample(sorted(_DOCKETS), count):
        preview = _totals(docket, _DOCKETS[docket][0])
        desk = _desk(docket)
        yield {
            "docket": docket,
            "scope": f"Leave {preview['pending']} unranked until timestamped."
            if preview["pending"] != "none"
            else "All three entries are ranked.",
            "comparison": "matches"
            if (preview["order"], preview["pending"])
            == (desk["order"], desk["pending"])
            else "differs from",
        }


SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("index", _index),
        ("weights", _weights),
        ("correction", _correction),
        ("desk", _desk),
        ("totals", _totals),
    )
}
DOCKET = Parameter(("docket", "score_packet"))
RUBRIC = Parameter(("rubric", "weight_sheet"))
INDEX = Call("index", docket="{docket}", save_as="index")
WEIGHTS = Call("weights", docket="{docket}", save_as="weights")
DESK = Call("desk", docket="{docket}", save_as="desk")

SCHEMA = Schema(
    id="craft_trophy_rubric_weight_revision_cutover",
    tools=(
        Tool(
            "index",
            ("rubric_pin", "score_docket_index"),
            (
                "Find the docket's pinned rubric ID.",
                "Resolve the active weight-sheet reference.",
            ),
            (DOCKET,),
        ),
        Tool(
            "weights",
            ("rubric_schedule", "weight_cutover"),
            (
                "Read weights, cutover and correction basis.",
                "Show the docket's version boundary and weighting terms.",
            ),
            (DOCKET,),
        ),
        Tool(
            "correction",
            ("correction_time_log", "score_amendment_receipt"),
            (
                "Read the scored correction's effective timestamp.",
                "Show intake, correction and governing time basis.",
            ),
            (DOCKET,),
        ),
        Tool(
            "desk",
            ("ranking_desk_card", "transcribed_standings"),
            (
                "Read the desk's independent ranking card.",
                "Fetch copied standings, not a recomputation.",
            ),
            (DOCKET,),
        ),
        Tool(
            "totals",
            ("compute_weighted_standings", "score_revision_preview"),
            (
                "Calculate totals and known ranking under a pinned rubric.",
                "Preview versioned scores from the docket and weight sheet.",
            ),
            (DOCKET, RUBRIC),
        ),
    ),
    tasks=(
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Recompute weighted totals for {docket} under the pinned rubric and rank only entries with known times.",
                            "Which entries in {docket} lead on the versioned weights? Show totals and leave missing timestamps pending.",
                            "Preview the weighted standings for {docket}; use its actual cutover and don't guess any effective time.",
                        )
                    ),
                    INDEX,
                    Call(
                        "totals",
                        docket="{docket}",
                        rubric="{index.rubric}",
                        save_as="totals",
                    ),
                    Assistant(
                        (
                            "Revised weights start at {totals.cutover} inclusive; corrections use {totals.corrections_use} time. Form/finish: {totals.scores}. Order: {totals.order}. {scope}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_desk",
            (
                (
                    User(
                        (
                            "Verify the desk card for {docket} against a fresh weighted calculation, including who is pending.",
                            "Does the copied ranking for {docket} match the pinned rubric calculation? Check both order and pending entries.",
                            "Cross-check the transcribed standings and pending list for {docket}; don't change the card.",
                        )
                    ),
                    DESK,
                    INDEX,
                    Call(
                        "totals",
                        docket="{docket}",
                        rubric="{index.rubric}",
                        save_as="totals",
                    ),
                    Assistant(
                        (
                            "The desk card {comparison} the calculation. Desk: {desk.order}; pending: {desk.pending}. Recomputed: {totals.order}; pending: {totals.pending}. Nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cutover_terms",
            (
                (
                    User(
                        (
                            "Look up the form/finish weight split and exact transition time for {docket}; no totals.",
                            "What rubric schedule governs {docket}, including which weights apply right at the switch?",
                            "For {docket}, show the weight boundary and the time rule on corrected scores, not the standings.",
                        )
                    ),
                    WEIGHTS,
                    Assistant(
                        (
                            "{weights.rubric}: form/finish {weights.before}% before {weights.from}; {weights.at_or_after}% from {weights.from} inclusive. Corrections use {weights.corrections_use} time.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "correction_receipt",
            (
                (
                    User(
                        (
                            "For {docket}, which timestamp actually controls the corrected entry? Show both times.",
                            "Read the amendment receipt for {docket}; I need the original, correction and effective timestamps, not scores.",
                            "Someone quoted the edit time on {docket}. Check the corrected row's recorded effective time before using it.",
                        )
                    ),
                    Call("correction", docket="{docket}", save_as="receipt"),
                    Assistant(
                        (
                            "{receipt.entry}: intake {receipt.intake}, correction {receipt.correction}. The basis is {receipt.effective_basis}, so the effective time is {receipt.effective}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "transcription_only",
            (
                (
                    User(
                        (
                            "What does the desk card currently list for {docket}? Don't treat it as a verified ranking.",
                            "Read back the transcribed order and pending entries on {docket}; no recalculation or posting.",
                            "I don't have the rubric authority yet; just tell me what was copied to the desk card for {docket}.",
                        )
                    ),
                    DESK,
                    Assistant(
                        (
                            "The unverified desk card lists {desk.order}; pending: {desk.pending}. No standings were posted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
