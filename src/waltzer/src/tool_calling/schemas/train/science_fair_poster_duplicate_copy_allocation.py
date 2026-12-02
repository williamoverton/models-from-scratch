"""Preview allocation of identical-title paper copies without reserving stock."""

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


def _allocation(projects, count):
    """Allocate at most one per eligible ID; never split an equal-priority group."""
    tiers = {}
    for project, eligible, rank in projects:
        if eligible:
            tiers.setdefault(rank, []).append(project)
    assigned = []
    blocked = []
    for rank in sorted(tiers):
        tier = tiers[rank]
        if len(tier) > count:
            if count:
                blocked = tier
            break
        assigned.extend(tier)
        count -= len(tier)
    return tuple(sorted(assigned)), count, tuple(sorted(blocked))


def _ledgers():
    rng = Random(10463)
    clerk = Random(79552)
    codes = iter(rng.sample(range(10000, 99999), 2800))
    batches, rosters, counts, sheets = {}, {}, {}, {}
    for _ in range(350):
        batch, roster, stock, sheet, *ids = (str(next(codes)) for _ in range(8))
        title = rng.choice(("Window", "Pattern", "Corner"))
        rows = tuple(
            (code, rng.choice((True, True, False)), rng.randint(1, 4)) for code in ids
        )
        copies = rng.randint(1, 4)
        batches[batch] = {"title": title, "roster": roster, "stock": stock}
        rosters[roster] = (batch, rows)
        counts[stock] = (batch, copies)
        # Separate clerical tally; model omissions, extras, and unassigned count errors.
        expected, left, _ = _allocation(rows, copies)
        written = tuple(
            code
            for code in ids
            if clerk.random() < (0.88 if code in expected else 0.08)
        )
        sheets[sheet] = (batch, written, max(0, left + clerk.choice((0, 0, 0, 1, -1))))
    return batches, rosters, counts, sheets


_BATCHES, _ROSTERS, _COUNTS, _SHEETS = _ledgers()


def _batch(batch):
    return _BATCHES[batch]


def _roster(roster):
    batch, rows = _ROSTERS[roster]
    return {
        "batch": batch,
        "projects": "; ".join(
            f"{code}: {'eligible' if eligible else 'ineligible'}, rank {rank}"
            for code, eligible, rank in rows
        ),
    }


def _stock(stock):
    batch, copies = _COUNTS[stock]
    return {"batch": batch, "copies": copies}


def _preview(roster, stock):
    batch, rows = _ROSTERS[roster]
    stock_batch, copies = _COUNTS[stock]
    if batch != stock_batch:
        return {
            "finding": "The roster and stock count belong to different batches; all copies stay unassigned."
        }
    assigned, left, blocked = _allocation(rows, copies)
    tie = f" Cutoff tie: {', '.join(blocked)}." if blocked else ""
    return {
        "finding": f"Would assign: {', '.join(assigned) or 'none'}; unassigned: {left}.{tie}"
    }


def _verify(sheet, roster, stock):
    sheet_batch, written, written_left = _SHEETS[sheet]
    batch, rows = _ROSTERS[roster]
    stock_batch, copies = _COUNTS[stock]
    if sheet_batch != batch or batch != stock_batch:
        return {
            "finding": "The sheet, roster and count are not all for the same batch. I can't verify this allocation."
        }
    expected, left, _ = _allocation(rows, copies)
    result = (
        "matches"
        if set(written) == set(expected) and written_left == left
        else "does not match"
    )
    return {
        "finding": f"Sheet {result}: recorded {', '.join(written) or 'none'} / {written_left} unassigned; "
        f"rule gives {', '.join(expected) or 'none'} / {left} unassigned."
    }


def _cases(rng, count):
    sheet_for = {batch: ref for ref, (batch, _, _) in _SHEETS.items()}
    for batch in rng.sample(tuple(_BATCHES), count):
        yield {"batch": batch, **_BATCHES[batch], "sheet": sheet_for[batch]}


_ROSTER = Parameter(("roster", "eligibility_ref"))
_STOCK = Parameter(("stock", "count_ref"))

SIMULATIONS = {
    "batch": (direct_case, _batch),
    "roster": (direct_case, _roster),
    "stock": (direct_case, _stock),
    "preview": (direct_case, _preview),
    "verify": (direct_case, _verify),
}

SCHEMA = Schema(
    id="science_fair_poster_duplicate_copy_allocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "batch",
            ("find_poster_batch", "lookup_copy_lot"),
            (
                "Find a batch's title, roster and count refs.",
                "Get linked inventory refs by batch ID.",
            ),
            (Parameter(("batch", "lot_id")),),
        ),
        Tool(
            "roster",
            ("read_copy_roster", "list_project_eligibility"),
            (
                "Read eligible flags and priority ranks by project ID.",
                "Show the batch's project eligibility and ranks.",
            ),
            (_ROSTER,),
        ),
        Tool(
            "stock",
            ("read_copy_count", "view_print_stock"),
            (
                "Read the physical count for a copy lot.",
                "Show copies counted under a stock reference.",
            ),
            (_STOCK,),
        ),
        Tool(
            "preview",
            ("preview_copy_allocation", "model_poster_distribution"),
            (
                "Preview one copy per eligible project, lowest rank first. Do not split cutoff ties.",
                "Preview eligible IDs in ascending rank; leave unresolved copies unassigned.",
            ),
            (_ROSTER, _STOCK),
        ),
        Tool(
            "verify",
            ("verify_copy_sheet", "audit_copy_distribution"),
            (
                "Compare a clerk's sheet to the rule using roster and count.",
                "Audit recorded IDs and leftover copies against the ranking rule.",
            ),
            (Parameter(("sheet", "tally_ref")), _ROSTER, _STOCK),
        ),
    ),
    tasks=(
        Task(
            "preview_batch",
            (
                (
                    User(
                        (
                            "Preview the allocation of the identical '{title}' posters in batch {batch} using the eligibility and priority rule.",
                            "For batch {batch} ('{title}'), see which project IDs get a copy under the rule. Leave cutoff ties unresolved; preview only.",
                            "How would the copies in batch {batch} be distributed by eligibility and priority? Don't reserve anything.",
                        )
                    ),
                    Call("batch", batch="{batch}", save_as="refs"),
                    Call("preview", roster="{refs.roster}", stock="{refs.stock}"),
                    Assistant(("Preview only. {result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_roster",
            (
                (
                    User(
                        (
                            "Show project IDs, eligibility and priority on roster {roster}. Don't allocate any copies.",
                            "Which projects and ranks are on roster {roster}? Include ineligible entries.",
                            "Read roster {roster} as listed. I'm not requesting a distribution.",
                        )
                    ),
                    Call("roster", roster="{roster}"),
                    Assistant(("{result.projects}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_stock",
            (
                (
                    User(
                        (
                            "How many posters were counted under stock reference {stock}? No allocation needed.",
                            "Read the physical copy count on {stock}.",
                            "Show the inventory count for stock record {stock}, not how you'd distribute it.",
                        )
                    ),
                    Call("stock", stock="{stock}"),
                    Assistant(
                        ("{result.copies} copies counted for batch {result.batch}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_clerk_sheet",
            (
                (
                    User(
                        (
                            "Audit clerk sheet {sheet} against eligibility roster {roster} and stock count {stock}.",
                            "Check whether tally {sheet} uses the correct project IDs and leftover count under roster {roster} and count {stock}.",
                            "Compare the recorded allocation on {sheet} with the ranking rule using {roster} for eligibility and {stock} for inventory.",
                        )
                    ),
                    Call("verify", sheet="{sheet}", roster="{roster}", stock="{stock}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "title_is_not_authority",
            (
                (
                    User(
                        (
                            "Can we allocate the '{title}' copies by title alone? I only have the stock record {stock}; just look up the count.",
                            "Read only stock ref {stock}. I have no eligibility roster for '{title}'; is the title enough to assign copies?",
                            "Check only how many copies are in {stock}. Without project IDs for '{title}', can we assign by name alone?",
                        )
                    ),
                    Call("stock", stock="{stock}"),
                    Assistant(
                        (
                            "There are {result.copies} copies. A shared title doesn't identify eligible project IDs or ranks; leave the copies unassigned without that roster.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
