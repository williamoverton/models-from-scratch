"""Plan or reserve nonoverlapping cuts from independently measured remnants."""

from functools import partial
from itertools import product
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


def _records():
    rng = random.Random(183)
    grid = list(
        product(
            range(75, 93),
            range(48, 68),
            ("fit", "choose_roll", "fragment", "width", "grain", "overlap"),
        )
    )
    refs = rng.sample(range(10000, 99999), 5 * len(grid))
    for i, (long, short, variant) in enumerate(grid):
        order, stock, *rolls = (str(n) for n in refs[5 * i : 5 * i + 5])
        names = rng.sample(("body", "back", "side", "yoke", "facing", "apron"), 2)
        pieces = [
            (names[0], long, rng.randrange(31, 49)),
            (names[1], short, rng.randrange(18, 29)),
        ]
        grain = rng.choice(("warp", "weft"))
        spans = [
            long + rng.randrange(3, 11),
            min(long - 1, short + rng.randrange(6, 18)),
            rng.randrange(13, 32),
        ]
        widths = [
            pieces[0][2] + rng.randrange(1, 7),
            pieces[1][2] + rng.randrange(1, 3),
            rng.randrange(31, 53),
        ]
        grains = [grain, grain, rng.choice(("warp", "weft"))]
        if variant in ("fit", "width", "grain") and rng.randrange(4) == 0:
            spans[0] = long + short + rng.randrange(1, 8)
        if variant == "fragment":
            spans[0] = long - rng.randrange(1, 5)
        elif variant == "width":
            widths[0] = pieces[0][2] - rng.randrange(1, 4)
        elif variant == "grain":
            grains[0] = "warp" if grain == "weft" else "weft"
        elif variant == "overlap":
            spans[1] = short - rng.randrange(1, 5)
        if variant == "fit" and spans[0] >= long + short and rng.randrange(2) == 0:
            spans[1] = short - rng.randrange(1, 5)
        if variant == "choose_roll":
            # At least two rolls can take either piece. A sufficiently long run can also hold both.
            for index in range(len(rolls)):
                spans[index] = (
                    long + (short if rng.randrange(3) == 0 else 0) + rng.randrange(9)
                )
                widths[index] = pieces[0][2] + rng.randrange(7)
                grains[index] = grain
            match rng.choice(("valid", "length", "width", "grain")):
                case "length":
                    spans[2] = long - rng.randrange(1, 5)
                case "width":
                    widths[2] = pieces[0][2] - rng.randrange(1, 4)
                case "grain":
                    grains[2] = "warp" if grain == "weft" else "weft"
        runs = []
        for roll, span, width, direction in zip(rolls, spans, widths, grains):
            start = rng.randrange(2, 28)
            runs.append((roll, start, start + span, width, direction))
        rng.shuffle(pieces)
        rng.shuffle(runs)
        yield order, (stock, grain, pieces, runs)


_ORDERS = dict(_records())
_STOCK = {row[0]: row[3] for row in _ORDERS.values()}


def _cut_list(order):
    stock, grain, pieces, _ = _ORDERS[order]
    return {
        "stock": stock,
        "grain": grain,
        "cm_LxW": "; ".join(f"{p} {l}x{w}" for p, l, w in pieces),
    }


def _windows(stock):
    return {
        "free_cm": "; ".join(f"{r}:{a}-{b}/{w}/{g}" for r, a, b, w, g in _STOCK[stock])
    }


def _totals(stock):
    spans = {r: b - a for r, a, b, _, _ in _STOCK[stock]}
    return {
        "by_roll_cm": "; ".join(f"{r}:{span}" for r, span in spans.items()),
        "total_cm": sum(spans.values()),
    }


def _can_cut(run, piece, grain):
    _, start, end, available_width, direction = run
    _, length, width = piece
    return end - start >= length and available_width >= width and direction == grain


def _layout(row):
    _, grain, pieces, runs = row
    ordered_runs = sorted(runs)
    longest, shortest = sorted(pieces, key=lambda piece: -piece[1])

    def choices(piece):
        return [run[:3] for run in ordered_runs if _can_cut(run, piece, grain)]

    for roll, start, _ in choices(longest):
        stop = start + longest[1]
        for other, begin, limit in choices(shortest):
            if (other, begin) == (roll, start):
                begin = stop
            finish = begin + shortest[1]
            if finish <= limit:
                return f"{longest[0]}={roll}:{start}-{stop};{shortest[0]}={other}:{begin}-{finish}"
    return None


def _status(row):
    if _layout(row) is not None:
        return "fit"
    _, grain, pieces, runs = row
    _, length, width = max(pieces, key=lambda piece: piece[1])
    long_runs = [run for run in runs if run[2] - run[1] >= length]
    if not long_runs:
        return "fragment"
    if not any(run[3] >= width for run in long_runs):
        return "width"
    if not any(run[3] >= width and run[4] == grain for run in long_runs):
        return "grain"
    return "overlap"


def _preview(order, plan):
    if plan != _layout(_ORDERS[order]):
        return {"status": "ineligible"}
    return {"status": "layout ready; no holds"}


def _reserve(order, plan):
    if plan != _layout(_ORDERS[order]):
        return {"status": "ineligible"}
    return {"status": "two cut intervals held"}


_REASONS = {
    "fragment": "No single free interval is long enough for the longer piece.",
    "width": "The intervals long enough for the longer piece are too narrow.",
    "grain": "The width and length fit the longer piece, but not on its required grain.",
    "overlap": "Both pieces fit on their own, but their only fitting interval cannot hold both.",
}


def _cases(rng, count, *, statuses=None, distinct_totals=False):
    mix_fits = statuses == ("fit",)
    eligible = []
    multiple_rolls = []
    seen = set()
    for order, row in _ORDERS.items():
        status = _status(row)
        if statuses is not None and status not in statuses:
            continue
        if distinct_totals:
            signature = tuple(sorted(b - a for _, a, b, _, _ in row[3]))
            if signature in seen:
                continue
            seen.add(signature)
        entry = order, row, status
        if mix_fits:
            _, grain, pieces, runs = row
            longest = max(pieces, key=lambda piece: piece[1])
            if sum(_can_cut(run, longest, grain) for run in runs) > 1:
                multiple_rolls.append(entry)
                continue
        eligible.append(entry)
    # Keep both kinds of positive evidence in each preview and reserve cohort.
    multiple_count = (count + 1) // 2 if mix_fits else 0
    selected = rng.sample(eligible, count - multiple_count) + rng.sample(
        multiple_rolls, multiple_count
    )
    if multiple_count:
        rng.shuffle(selected)
    for order, row, status in selected:
        yield {
            "order": order,
            "stock": row[0],
            "plan": _layout(row),
            "reason": _REASONS.get(status),
            "total": sum(b - a for _, a, b, _, _ in row[3]),
        }


ORDER = Parameter(("order", "cut_ticket"))
STOCK = Parameter(("stock", "remnant_set"))
PLAN = Parameter(("plan", "piece_intervals"))
PREFERENCE = " Use the lowest feasible roll numbers, longest piece first. Start at each run's beginning and cut consecutively if sharing it."
PREVIEW = User(
    (
        "Preview a cut layout for {order} if both pieces fit. Reserve nothing."
        + PREFERENCE,
        "For {order}, show me a feasible two-piece layout only; don't hold stock."
        + PREFERENCE,
        "Can I see where both cuts for {order} would go without making a reservation?"
        + PREFERENCE,
    )
)
RESERVE = User(
    (
        "Hold the cuts for {order} if you can fit both without overlap." + PREFERENCE,
        "Reserve remnant space for both pieces on {order}, but only if both fit."
        + PREFERENCE,
        "Please put both cut intervals for {order} on hold if there's a usable layout."
        + PREFERENCE,
    )
)
CUTS = Call("cuts", order="{order}", save_as="cuts")
WINDOWS = Call("windows", stock="{cuts.stock}", save_as="windows")


def _trace(prompt, tool=None):
    if tool is None:
        return (
            prompt,
            CUTS,
            WINDOWS,
            Assistant(
                ("{total} cm free in total. {reason} No layout was prepared or held.",)
            ),
        )
    end = (
        "Preview only, in cm: {plan}. Nothing was held."
        if tool == "preview"
        else "Held these cut intervals in cm: {plan}."
    )
    return (
        prompt,
        CUTS,
        WINDOWS,
        Call(tool, order="{order}", plan="{plan}"),
        Assistant((end,)),
    )


SIMULATIONS = {
    "cuts": (direct_case, _cut_list),
    "windows": (direct_case, _windows),
    "totals": (direct_case, _totals),
    "preview": (direct_case, _preview),
    "reserve": (direct_case, _reserve),
}
SCHEMA = Schema(
    id="sewing_inventory_cut_piece_reservation",
    tools=(
        Tool(
            "cuts",
            ("read_cut_list", "piece_requirements"),
            (
                "Read piece sizes, grain, and assigned stock.",
                "Get the cutting ticket dimensions and grain.",
            ),
            (ORDER,),
        ),
        Tool(
            "windows",
            ("read_usable_runs", "remnant_windows"),
            (
                "List free windows as roll:start-end/width/grain (cm).",
                "Read usable roll:start-end/width/grain windows in cm.",
            ),
            (STOCK,),
        ),
        Tool(
            "totals",
            ("sum_free_length", "stock_length_totals"),
            (
                "Sum free cm; does not check piece fit.",
                "Read free length by roll plus the aggregate.",
            ),
            (STOCK,),
        ),
        Tool(
            "preview",
            ("preview_cut_layout", "show_cut_plan"),
            (
                "Preview semicolon-separated piece=roll:start-end cuts; no holds.",
                "Preview a piece=roll:start-end;piece=roll:start-end layout only.",
            ),
            (ORDER, PLAN),
        ),
        Tool(
            "reserve",
            ("reserve_piece_intervals", "hold_cut_layout"),
            (
                "Hold semicolon-separated piece=roll:start-end cuts.",
                "Reserve a piece=roll:start-end;piece=roll:start-end layout atomically.",
            ),
            (ORDER, PLAN),
        ),
    ),
    tasks=(
        Task(
            "preview_fit",
            (_trace(PREVIEW, "preview"),),
            partial(_cases, statuses=("fit",)),
        ),
        *(
            Task(
                f"preview_{status}",
                (_trace(PREVIEW),),
                partial(_cases, statuses=(status,)),
            )
            for status in _REASONS
        ),
        Task(
            "reserve_fit",
            (_trace(RESERVE, "reserve"),),
            partial(_cases, statuses=("fit",)),
        ),
        Task(
            "reserve_unfit",
            (_trace(RESERVE),),
            partial(_cases, statuses=tuple(_REASONS)),
        ),
        Task(
            "free_length_only",
            (
                (
                    User(
                        (
                            "How many usable cm in stock {stock}, total and by roll? Don't lay out any cuts.",
                            "Give me the free lengths for {stock} by roll and altogether. This isn't a cutting request.",
                            "I only need the rolls' free cm and their sum for {stock}; no holds.",
                        )
                    ),
                    Call("totals", stock="{stock}"),
                    Assistant(
                        (
                            "{result.total_cm} cm total ({result.by_roll_cm} by roll). Fit not checked.",
                        )
                    ),
                ),
            ),
            partial(_cases, distinct_totals=True),
        ),
        Task(
            "inspect_unscoped_stock",
            (
                (
                    User(
                        (
                            "What usable runs are in {stock}? I don't have the cut ticket yet.",
                            "Show the spans, widths, and grain in stock {stock}; no pieces are specified yet.",
                            "List the actual available windows in {stock}. I'll send the cut dimensions separately.",
                        )
                    ),
                    Call("windows", stock="{stock}"),
                    Assistant(
                        (
                            "Free runs: {result.free_cm}. I'll need the cut requirements before planning or holding anything.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
