"""Compare determinate coder decisions and preview only genuine disagreements."""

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


KEY = "Y applied; N not applied; B blank; X not applicable. Only Y/N are determinate."
STATUSES = "YYNNBX"


def _matrix(rows):
    pairs = [left + right for _, left, right in rows]
    cells = tuple(pairs.count(key) for key in ("YY", "YN", "NY", "NN"))
    comparable = sum(cells)
    return {
        "cells": "/".join(map(str, cells)),
        "agreement": f"{cells[0] + cells[3]}/{comparable}"
        if comparable
        else "undefined (0 comparable)",
        "blank": sum("B" in pair for pair in pairs),
        "na": sum("X" in pair for pair in pairs),
        "disputes": ",".join(
            ref for ref, left, right in rows if left + right in ("YN", "NY")
        )
        or "none",
    }


def _records():
    rng = Random(924627)
    rounds = {}
    for token in rng.sample(range(10000, 100000), 2000):
        rows = []
        comparable_mode = rng.choice(("mixed", "mixed", "agree", "empty"))
        for item in rng.sample(range(10, 100), rng.randint(4, 7)):
            left = rng.choice(STATUSES)
            if comparable_mode == "empty" and left in "YN":
                right = rng.choice("BX")
            elif comparable_mode == "agree" and left in "YN":
                right = rng.choice(left + "BX")
            else:
                right = rng.choice(STATUSES)
            rows.append((f"C{item}", left, right))
        # The frozen report can predate a different status in the live coder sheets.
        prior = rows.copy()
        if rng.randrange(2) == 0:
            pos = rng.randrange(len(prior))
            ref, left, right = prior[pos]
            prior[pos] = (ref, left, rng.choice(tuple(s for s in "YNBX" if s != right)))
        rounds[f"M{token}"] = (rows, prior)
    return rounds


ROUNDS = _records()
IDS = tuple(ROUNDS)


def _grid(round_id):
    rows, _ = ROUNDS[round_id]
    return {
        "key": KEY,
        "rows_A/B": " ".join(f"{ref}:{left}/{right}" for ref, left, right in rows),
    }


def _live(round_id):
    return _matrix(ROUNDS[round_id][0])


def _saved(round_id):
    return _matrix(ROUNDS[round_id][1])


def _coder(round_id, coder):
    rows, _ = ROUNDS[round_id]
    col = {"A": 1, "B": 2}[coder]
    return {"key": KEY, "statuses": " ".join(f"{row[0]}:{row[col]}" for row in rows)}


def _preview(round_id, items):
    disputes = _live(round_id)["disputes"]
    return (
        "Adjudication preview staged; source sheets unchanged."
        if disputes != "none" and items == disputes
        else "No preview: IDs do not match genuine disagreements."
    )


def _cases(rng, count, *, disputed=None):
    pool = (
        IDS
        if disputed is None
        else tuple(ref for ref in IDS if (_live(ref)["disputes"] != "none") == disputed)
    )
    for round_id in rng.sample(pool, count):
        live, saved = _live(round_id), _saved(round_id)
        yield {
            "round_id": round_id,
            "coder": rng.choice(("A", "B")),
            "audit": "Match" if live == saved else "Mismatch",
        }


ADJUDICATE = User(
    (
        "For {round_id}, show agreement among Y/N pairs. If the coders disagree, stage only those items in a local adjudication preview. Leave both sheets unchanged.",
        "Compute agreement for {round_id}, excluding blanks and not-applicable pairs. Put genuine disagreements in a preview only if there are any.",
        "Build a draft adjudication list for {round_id} from conflicting applied/not-applied calls only. Report the comparable agreement; don't stage an empty list.",
    )
)
LIVE = Call("matrix", round_id="{round_id}", save_as="live")
SAVED = Call("saved", round_id="{round_id}", save_as="frozen")
SUMMARY = "YY/YN/NY/NN: {live.cells}; agreement {live.agreement}. Blank rows {live.blank}; not-applicable rows {live.na} (can overlap)."
ROUND_ID = Parameter(("round_id", "coding_round"))

SCHEMA = Schema(
    "museum_feedback_intercoder_disagreement_matrix",
    (
        Tool(
            "grid",
            ("read_paired_status_grid", "list_two_coder_decisions"),
            (
                "Read raw paired decisions and status definitions.",
                "Show original A/B statuses for every row.",
            ),
            (ROUND_ID,),
        ),
        Tool(
            "matrix",
            ("compute_agreement_matrix", "tally_live_coder_pairs"),
            (
                "Tally YY/YN/NY/NN, exclusions, and ordered dispute IDs.",
                "Compute paired agreement on live Y/N decisions only.",
            ),
            (ROUND_ID,),
        ),
        Tool(
            "saved",
            ("read_frozen_agreement", "fetch_filed_coder_tally"),
            (
                "Read the independently filed round tally.",
                "Fetch archived YY/YN/NY/NN, exclusions and disputes.",
            ),
            (ROUND_ID,),
        ),
        Tool(
            "coder",
            ("read_coder_sheet", "fetch_one_coder_status"),
            (
                "Read the unmodified decisions of coder A or B.",
                "Get a single coder's source sheet.",
            ),
            (ROUND_ID, Parameter(("coder", "reviewer"))),
        ),
        Tool(
            "preview",
            ("stage_adjudication_preview", "draft_disagreement_queue"),
            (
                "Stage ordered, comma-separated dispute IDs in a local preview.",
                "Preview an adjudication list; never overwrite coder statuses.",
            ),
            (ROUND_ID, Parameter(("items", "dispute_ids"))),
        ),
    ),
    (
        Task(
            "preview",
            (
                (
                    ADJUDICATE,
                    LIVE,
                    Call("preview", round_id="{round_id}", items="{live.disputes}"),
                    Assistant((SUMMARY + " Disputes: {live.disputes}. {result}",)),
                ),
            ),
            partial(_cases, disputed=True),
        ),
        Task(
            "empty_queue",
            (
                (
                    ADJUDICATE,
                    LIVE,
                    Assistant(
                        (SUMMARY + " No comparable disagreements; nothing staged.",)
                    ),
                ),
            ),
            partial(_cases, disputed=False),
        ),
        Task(
            "matrix",
            (
                (
                    User(
                        (
                            "Report the live matrix and disagreement IDs for {round_id}, no preview.",
                            "What is paired Y/N agreement for {round_id}? Include the matrix, exclusions and list of disputes.",
                            "Summarize {round_id}: agreement denominator, four comparable cells, excluded statuses and disputes.",
                        )
                    ),
                    LIVE,
                    Assistant((SUMMARY + " Disputes: {live.disputes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Read the filed tally for {round_id}, then check all its fields against the live matrix.",
                            "Does the frozen report for {round_id} still agree with the current coder pairs? Start with the filed result.",
                            "Compare saved then live adjudication statistics for {round_id}. Don't alter either version.",
                        )
                    ),
                    SAVED,
                    LIVE,
                    Assistant(
                        (
                            "{audit}. Filed vs live: cells {frozen.cells} vs {live.cells}; agreement {frozen.agreement} vs {live.agreement}; "
                            "blank {frozen.blank} vs {live.blank}; N/A {frozen.na} vs {live.na}; disputes {frozen.disputes} vs {live.disputes}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "grid",
            (
                (
                    User(
                        (
                            "Show both coders' original statuses in {round_id}.",
                            "Open source pairs for {round_id}, not the agreement summary.",
                            "Display the A/B decisions row by row in {round_id}.",
                        )
                    ),
                    Call("grid", round_id="{round_id}"),
                    Assistant(("{result.rows_A/B}. {result.key}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "coder",
            (
                (
                    User(
                        (
                            "Show only coder {coder}'s source decisions in {round_id}.",
                            "Read reviewer {coder}'s sheet for {round_id}.",
                            "What did coder {coder} record for each item in {round_id}?",
                        )
                    ),
                    Call("coder", round_id="{round_id}", coder="{coder}"),
                    Assistant(("{result.statuses}. {result.key}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "grid": (direct_case, _grid),
    "matrix": (direct_case, _live),
    "saved": (direct_case, _saved),
    "coder": (direct_case, _coder),
    "preview": (direct_case, _preview),
}
